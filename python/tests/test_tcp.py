"""TCP-specific tests. Generic round-trip coverage lives in test_server.py
(parametrized over both transports). This file covers behaviour that is only
exposed via TCP: handshake validation, magic/version, and graceful close
semantics."""
import math
import socket
import struct
import threading

import numpy as np
import pytest

from echo import (
    ConnectionClosedError,
    Fifo,
    Prioritised,
    Server,
    TcpClient,
    TcpTransport,
    Uniform,
)

from conftest import free_port, wait_for_listen


def _serve_raw_handshake(payload: bytes) -> tuple[int, threading.Thread, socket.socket]:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    def serve():
        conn, _ = listener.accept()
        conn.sendall(payload)
        conn.close()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    return port, t, listener


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        assert chunk
        buf.extend(chunk)
    return bytes(buf)


def _read_handshake(sock: socket.socket) -> tuple[bytes, int, int, list[tuple[int, list[int]]]]:
    magic = _recv_exact(sock, 4)
    version, has_priority = struct.unpack("<BB", _recv_exact(sock, 2))
    (num_arrays,) = struct.unpack("<I", _recv_exact(sock, 4))
    specs = []
    for _ in range(num_arrays):
        dtype_size, ndim = struct.unpack("<II", _recv_exact(sock, 8))
        shape = list(struct.unpack(f"<{ndim}I", _recv_exact(sock, ndim * 4)))
        specs.append((dtype_size, shape))
    return magic, version, has_priority, specs


class TestTcpSpecValidation:
    def test_spec_mismatch_raises(self, make_server):
        server_example = {"obs": np.zeros((4,), dtype=np.float32)}
        client_example = {"obs": np.zeros((8,), dtype=np.float32)}
        server, port = make_server(server_example, batch_size=10, transport="tcp")

        with pytest.raises(ValueError, match="Server spec mismatch"):
            TcpClient("localhost", port, client_example)

    def test_wrong_payload_size_raises(self, make_server, make_client):
        example = {"obs": np.zeros((4,), dtype=np.float32)}
        server, port = make_server(example, batch_size=10, transport="tcp")
        client = make_client("tcp", "localhost", port, example)

        with pytest.raises(ValueError, match="Payload size"):
            client.send({"obs": np.array([1, 2], dtype=np.float32)})


class TestHandshake:
    """The wire format starts with magic 'ECHO' + 1-byte version, so a client
    pointed at an unrelated server (or a mismatched echo version) fails
    fast with a clear error."""

    def test_unknown_peer_rejects_with_magic_error(self):
        # Spin up a plain socket that accepts but sends garbage.
        port, t, listener = _serve_raw_handshake(b"HTTP")

        example = {"obs": np.zeros((4,), dtype=np.float32)}
        with pytest.raises(ValueError, match="magic"):
            TcpClient("127.0.0.1", port, example)

        t.join(timeout=1.0)
        listener.close()

    @pytest.mark.parametrize("version", [1, 99])
    def test_version_mismatch_raises_value_error(self, version):
        header = b"ECHO" + struct.pack("<BBI", version, 0, 0)
        port, t, listener = _serve_raw_handshake(header)
        example = {"obs": np.zeros((4,), dtype=np.float32)}
        try:
            with pytest.raises(ValueError, match="version"):
                TcpClient("127.0.0.1", port, example)
        finally:
            t.join(timeout=1.0)
            listener.close()

    def test_invalid_has_priority_byte_raises_value_error(self):
        header = b"ECHO" + struct.pack("<BBI", 2, 2, 0)
        port, t, listener = _serve_raw_handshake(header)
        example = {"obs": np.zeros((4,), dtype=np.float32)}
        try:
            with pytest.raises(ValueError, match="has_priority"):
                TcpClient("127.0.0.1", port, example)
        finally:
            t.join(timeout=1.0)
            listener.close()


class TestTcpGracefulClose:
    def test_send_after_close_raises_connection_closed(self, make_server, make_client):
        example = {"obs": np.zeros((4,), dtype=np.float32)}
        server, port = make_server(example, batch_size=10, transport="tcp")
        client = make_client("tcp", "localhost", port, example)

        client.close()
        with pytest.raises(ConnectionClosedError):
            client.send({"obs": np.array([1, 2, 3, 4], dtype=np.float32)})

    def test_send_after_server_shutdown_raises_connection_closed(self):
        port = free_port()
        example = {"obs": np.zeros((4,), dtype=np.float32)}
        server = Server(example, batch_size=10, transport=TcpTransport(port=port))
        server.start()
        wait_for_listen(port)

        client = TcpClient("localhost", port, example)
        server.close()

        # Block until the ack thread observes the server-side FIN — without
        # this, a fast send() could win the race against the close detection.
        assert client._closed.wait(timeout=2.0)

        with pytest.raises(ConnectionClosedError):
            client.send({"obs": np.array([1, 2, 3, 4], dtype=np.float32)})
        client.close()

    def test_close_is_idempotent(self, make_server, make_client):
        example = {"obs": np.zeros((4,), dtype=np.float32)}
        server, port = make_server(example, batch_size=10, transport="tcp")
        client = make_client("tcp", "localhost", port, example)

        client.close()
        client.close()  # second close must not raise


class TestTcpFlowControl:
    def test_wait_for_acks(self, make_server, make_client):
        example = {"val": np.zeros((1,), dtype=np.int32)}
        server, port = make_server(example, batch_size=5, transport="tcp")
        client = make_client("tcp", "localhost", port, example, max_inflight_msgs=32)

        for i in range(5):
            client.send({"val": np.array([i], dtype=np.int32)})

        sample = server.sample()
        assert sample is not None
        client.wait()


class TestTcpPartialReads:
    """The server reassembles payloads that the kernel splits across recv
    boundaries. Test by sending a payload one byte at a time."""

    def test_byte_by_byte_payload_is_reassembled(self, make_server):
        example = {"obs": np.zeros((4,), dtype=np.float32)}
        server, port = make_server(example, batch_size=1, transport="tcp")

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect(("127.0.0.1", port))
        try:
            magic, version, has_priority, specs = _read_handshake(sock)
            assert magic == b"ECHO"
            assert version == 2
            assert has_priority == 0
            assert specs == [(4, [4])]

            payload = np.array([1, 2, 3, 4], dtype=np.float32).tobytes()
            for byte in payload:
                sock.sendall(bytes([byte]))

            # Server acks one byte, then we read it (consume to keep flow control honest).
            assert _recv_exact(sock, 1) == b"\x01"
        finally:
            sock.close()

        sample = server.sample()
        assert sample is not None
        np.testing.assert_array_equal(sample.batch["obs"], [[1, 2, 3, 4]])

    def test_byte_by_byte_payload_and_priority_reassembled(self):
        example = {
            "id": np.zeros((1,), dtype=np.int64),
            "obs": np.zeros((4,), dtype=np.float32),
        }
        port = free_port()
        server = Server(
            example,
            batch_size=2,
            capacity=4,
            chunk_size=2,
            sampler=Prioritised(seed=1),
            transport=TcpTransport(port=port),
        )
        server.start()
        try:
            wait_for_listen(port)
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect(("127.0.0.1", port))
            try:
                magic, version, has_priority, _specs = _read_handshake(sock)
                assert magic == b"ECHO"
                assert version == 2
                assert has_priority == 1

                for idx, prio in [(0, 4.5), (1, math.nan)]:
                    frame = (
                        np.array([idx], dtype=np.int64).tobytes()
                        + np.full((4,), float(idx), dtype=np.float32).tobytes()
                        + struct.pack("<d", prio)
                    )
                    for byte in frame:
                        sock.sendall(bytes([byte]))
                    assert _recv_exact(sock, 1) == b"\x01"
            finally:
                sock.close()

            sample = server.sample()
            assert sample is not None
            assert sample.info.priorities is not None
            by_id = dict(
                zip(
                    sample.batch["id"].flatten().tolist(),
                    sample.info.priorities.tolist(),
                )
            )
            assert by_id == {0: 4.5, 1: 4.5}
        finally:
            server.close()


class TestTcpPriority:
    @pytest.mark.parametrize("sampler", [Fifo(), Uniform()])
    def test_non_prioritised_rejects_priority_arg(self, sampler):
        example = {"obs": np.zeros((4,), dtype=np.float32)}
        port = free_port()
        server = Server(
            example,
            batch_size=2,
            capacity=4,
            sampler=sampler,
            transport=TcpTransport(port=port),
        )
        server.start()
        try:
            wait_for_listen(port)
            client = TcpClient("127.0.0.1", port, example)
            try:
                with pytest.raises(ValueError, match="priority"):
                    client.send(
                        {"obs": np.array([1, 2, 3, 4], dtype=np.float32)},
                        priority=1.0,
                    )
                client.send({"obs": np.array([1, 2, 3, 4], dtype=np.float32)})
                client.send({"obs": np.array([5, 6, 7, 8], dtype=np.float32)})
                client.wait()
                sample = server.sample()
                assert sample is not None
                assert sample.info.priorities is None
            finally:
                client.close()
        finally:
            server.close()

    @pytest.mark.parametrize(
        "bad_priority",
        [True, False, np.bool_(True), 1, -0.1, float("nan"), float("inf"), float("-inf")],
    )
    def test_prioritised_rejects_invalid_priority(self, bad_priority):
        example = {"obs": np.zeros((4,), dtype=np.float32)}
        port = free_port()
        server = Server(
            example,
            batch_size=2,
            capacity=4,
            chunk_size=2,
            sampler=Prioritised(),
            transport=TcpTransport(port=port),
        )
        server.start()
        try:
            wait_for_listen(port)
            client = TcpClient("127.0.0.1", port, example)
            try:
                with pytest.raises(ValueError):
                    client.send(
                        {"obs": np.array([1, 2, 3, 4], dtype=np.float32)},
                        priority=bad_priority,
                    )
                client.send(
                    {"obs": np.array([1, 2, 3, 4], dtype=np.float32)},
                    priority=2.0,
                )
                client.send(
                    {"obs": np.array([5, 6, 7, 8], dtype=np.float32)},
                    priority=None,
                )
                client.wait()
                sample = server.sample()
                assert sample is not None
            finally:
                client.close()
        finally:
            server.close()

    def test_actor_priorities_shape_sampling_and_none_defaults_to_max(self):
        example = {"id": np.zeros((1,), dtype=np.int64)}
        capacity = 8
        sent_prios: list[float | None] = [None, 9.0, 1.0, 1.0, 1.0, 1.0, 1.0, None]
        expected_prios = np.array([1.0, 9.0, 1.0, 1.0, 1.0, 1.0, 1.0, 9.0], dtype=np.float64)
        expected_probs = expected_prios / expected_prios.sum()

        port = free_port()
        server = Server(
            example,
            batch_size=1,
            capacity=capacity,
            chunk_size=2,
            sampler=Prioritised(priority_exponent=1.0, seed=42),
            transport=TcpTransport(port=port),
        )
        server.start()
        try:
            wait_for_listen(port)
            client = TcpClient("127.0.0.1", port, example)
            try:
                for i, prio in enumerate(sent_prios):
                    client.send({"id": np.array([i], dtype=np.int64)}, priority=prio)
                    # Wait so commit order matches send order for max_priority assertions.
                    client.wait()
            finally:
                client.close()

            draws = 3000
            counts = np.zeros(capacity, dtype=np.int64)
            for _ in range(draws):
                sample = server.sample()
                assert sample is not None
                info = sample.info
                assert info.keys is not None
                assert info.probabilities is not None
                assert info.priorities is not None
                idx = int(sample.batch["id"].item())
                assert np.isclose(info.priorities[0], expected_prios[idx])
                assert np.isclose(info.probabilities[0], expected_probs[idx])
                counts[idx] += 1

            expected_counts = expected_probs * draws
            chi2 = float(np.sum((counts - expected_counts) ** 2 / expected_counts))
            # df = 7: 99.9% critical value is ~24.3.
            assert chi2 < 30.0, f"chi2={chi2:.2f} counts={counts.tolist()}"
        finally:
            server.close()


class TestPort:
    def test_ephemeral_port_is_reported_and_listening(self):
        example = {"obs": np.zeros((4,), dtype=np.float32)}
        server = Server(example, batch_size=10, transport=TcpTransport(port=0))
        server.start()
        try:
            assert server.port != 0
            wait_for_listen(server.port)
        finally:
            server.close()

    def test_port_before_start_raises(self):
        example = {"obs": np.zeros((4,), dtype=np.float32)}
        server = Server(example, batch_size=10, transport=TcpTransport(port=0))
        with pytest.raises(RuntimeError, match="not started"):
            server.port
