"""API-stable end-to-end FIFO bit-identicalness and contract tests (RES-26).

Uses only the public echo API (Server, TcpTransport, TcpClient, Sample, SampleInfo)
so the suite stays valid across internal Rust refactors.
"""

from collections import Counter
import threading
import time

import numpy as np
import optree

from echo import Sample, SampleInfo, Server, TcpClient, TcpTransport

from conftest import free_port


def _make_example() -> dict:
    """Nested dict/tuple pytree covering floats, ints, uint8, and scalar () leaves."""
    return {
        "obs": {
            "vec": np.zeros((3, 2), dtype=np.float32),
            "flags": np.zeros((4,), dtype=np.uint8),
        },
        "meta": (
            np.zeros((2,), dtype=np.int64),
            np.zeros((2, 2), dtype=np.float64),
        ),
        "action": np.zeros((3,), dtype=np.int32),
        "reward": np.zeros((), dtype=np.float32),
        "done": np.zeros((), dtype=np.uint8),
        "step": np.zeros((), dtype=np.int64),
    }


def _make_sample(sample_id: int) -> dict:
    """Build a deterministic sample whose bytes uniquely identify sample_id."""
    vec_base = np.arange(6, dtype=np.float32).reshape(3, 2)
    vec = (vec_base * 0.25 - 0.5) * (sample_id + 1)
    if sample_id == 0:
        vec[0, 0] = np.float32(-0.0)

    flags = np.array([(sample_id * 37 + j * 53) % 256 for j in range(4)], dtype=np.uint8)
    sign = -1 if sample_id % 2 else 1
    meta_i64 = np.array(
        [sign * ((sample_id + 1) * (1 << 40) + 17), sample_id * 1_000_003 - 99],
        dtype=np.int64,
    )
    # High-precision values that differ if truncated to float32.
    meta_f64 = np.array(
        [
            [1.0 + 1e-12 * (sample_id + 1), -2.0 - 3e-13 * (sample_id + 1)],
            [np.pi * (sample_id + 1) + 1e-11, -1e-14 * (sample_id + 1)],
        ],
        dtype=np.float64,
    )
    action = np.array([-(sample_id * 1000 + 7), sample_id * 2 + 1, sample_id - 10], dtype=np.int32)

    return {
        "obs": {"vec": vec, "flags": flags},
        "meta": (meta_i64, meta_f64),
        "action": action,
        "reward": np.float32(-0.0 if sample_id == 0 else sample_id * 0.125 - 1.5),
        "done": np.uint8(sample_id % 256),
        "step": np.int64(sign * (sample_id * (1 << 32) + sample_id + 1)),
    }


def _stack_expected(samples: list[dict]) -> dict:
    """Stack single-sample pytrees along axis 0 into an expected batch."""
    return optree.tree_map(lambda *xs: np.stack(xs, axis=0), *samples)


def _snapshot_bytes(batch) -> tuple[object, list[tuple[tuple[int, ...], np.dtype, bytes]]]:
    """Capture treedef plus (shape, dtype, raw bytes) for every leaf."""
    leaves, treedef = optree.tree_flatten(batch)
    return treedef, [(leaf.shape, leaf.dtype, leaf.tobytes()) for leaf in leaves]


def _assert_pytree_bytes_equal(actual, expected) -> None:
    """Assert identical treedef, shapes, dtypes, and raw bytes across all leaves."""
    actual_def, actual_leaves = _snapshot_bytes(actual)
    expected_def, expected_leaves = _snapshot_bytes(expected)
    assert actual_def == expected_def
    assert len(actual_leaves) == len(expected_leaves)
    for (a_shape, a_dtype, a_bytes), (e_shape, e_dtype, e_bytes) in zip(actual_leaves, expected_leaves):
        assert a_shape == e_shape
        assert a_dtype == e_dtype
        assert a_bytes == e_bytes


def _extract_sample_signatures(batch, batch_size: int) -> list[tuple[bytes, ...]]:
    """Extract per-sample tuples of raw leaf bytes from a batch."""
    leaves, _ = optree.tree_flatten(batch)
    return [tuple(leaf[i].tobytes() for leaf in leaves) for i in range(batch_size)]


def _single_sample_signature(sample: dict) -> tuple[bytes, ...]:
    """Extract the raw leaf-bytes signature for one unbatched sample."""
    leaves, _ = optree.tree_flatten(sample)
    return tuple(leaf.tobytes() for leaf in leaves)


def _connect_tcp_client(host: str, port: int, example: dict, timeout: float = 5.0, **kwargs) -> TcpClient:
    """Retry TcpClient connection until the server accepts, avoiding a throwaway probe socket."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return TcpClient(host=host, port=port, data_sample=example, **kwargs)
        except OSError:
            time.sleep(0.01)
    raise TimeoutError(f"could not connect TcpClient to {host}:{port} within {timeout}s")


class TestFifoBitIdenticalness:
    def test_in_process_wrap_around_bit_identical(self):
        example = _make_example()
        batch_size = 4
        num_buffers = 2
        num_batches = 6
        server = Server(example=example, batch_size=batch_size, num_buffers=num_buffers)
        try:
            for b in range(num_batches):
                batch_samples = [_make_sample(b * batch_size + i) for i in range(batch_size)]
                for s in batch_samples:
                    server.submit(s)
                out = server.sample()
                assert isinstance(out, Sample)
                _assert_pytree_bytes_equal(out.batch, _stack_expected(batch_samples))
        finally:
            server.close()

    def test_tcp_single_client_wrap_around_bit_identical(self, make_server, make_client):
        example = _make_example()
        batch_size = 4
        num_buffers = 2
        num_batches = 6
        server, port = make_server(example, batch_size=batch_size, num_buffers=num_buffers)
        client = make_client("tcp", "127.0.0.1", port, example, max_inflight_msgs=32)

        for b in range(num_batches):
            batch_samples = [_make_sample(b * batch_size + i) for i in range(batch_size)]
            for s in batch_samples:
                client.send(s)
            out = server.sample()
            assert isinstance(out, Sample)
            _assert_pytree_bytes_equal(out.batch, _stack_expected(batch_samples))

    def test_in_process_and_tcp_produce_identical_bytes(self, make_server, make_client):
        example = _make_example()
        batch_size = 4
        num_buffers = 2
        num_batches = 6

        inproc_server = Server(example=example, batch_size=batch_size, num_buffers=num_buffers)
        tcp_server, port = make_server(example, batch_size=batch_size, num_buffers=num_buffers)
        client = make_client("tcp", "127.0.0.1", port, example, max_inflight_msgs=32)

        try:
            for b in range(num_batches):
                batch_samples = [_make_sample(b * batch_size + i) for i in range(batch_size)]
                for s in batch_samples:
                    inproc_server.submit(s)
                    client.send(s)

                inproc_out = inproc_server.sample()
                tcp_out = tcp_server.sample()
                assert inproc_out is not None
                assert tcp_out is not None
                _assert_pytree_bytes_equal(inproc_out.batch, tcp_out.batch)
                _assert_pytree_bytes_equal(tcp_out.batch, _stack_expected(batch_samples))
        finally:
            inproc_server.close()


class TestConcurrentMultiActorFifo:
    def test_multi_actor_tcp_zero_loss_zero_duplication(self, make_server):
        example = _make_example()
        num_actors = 6
        samples_per_actor = 20
        total_samples = num_actors * samples_per_actor
        batch_size = 8
        num_batches = total_samples // batch_size

        server, port = make_server(example, batch_size=batch_size, num_buffers=2)
        barrier = threading.Barrier(num_actors, timeout=5.0)
        errors: list[BaseException] = []
        errors_lock = threading.Lock()
        expected_signatures: Counter[tuple[bytes, ...]] = Counter()
        clients: list[TcpClient] = []
        clients_lock = threading.Lock()

        actor_samples: list[list[dict]] = []
        for actor_id in range(num_actors):
            samples = [_make_sample(actor_id * samples_per_actor + i) for i in range(samples_per_actor)]
            actor_samples.append(samples)
            for s in samples:
                expected_signatures[_single_sample_signature(s)] += 1

        def actor(actor_id: int) -> None:
            try:
                client = TcpClient(host="127.0.0.1", port=port, data_sample=example, max_inflight_msgs=16)
                with clients_lock:
                    clients.append(client)
                barrier.wait()
                for s in actor_samples[actor_id]:
                    client.send(s)
                client.wait()
            except BaseException as exc:
                with errors_lock:
                    errors.append(exc)

        threads = [threading.Thread(target=actor, args=(i,)) for i in range(num_actors)]
        for t in threads:
            t.start()

        received_signatures: Counter[tuple[bytes, ...]] = Counter()
        batches_seen = 0
        try:
            for sample in server.dataset_iter(copy=True):
                for sig in _extract_sample_signatures(sample.batch, batch_size):
                    received_signatures[sig] += 1
                batches_seen += 1
                if batches_seen == num_batches:
                    break
        finally:
            for t in threads:
                t.join(timeout=10.0)
            for c in clients:
                c.close()
            server.close()

        assert not errors, f"actor threads raised: {errors}"
        assert all(not t.is_alive() for t in threads)
        assert batches_seen == num_batches
        assert sum(received_signatures.values()) == total_samples
        assert received_signatures == expected_signatures
        assert server.sample() is None


class TestZeroCopyContract:
    def test_sample_returns_non_owning_views(self):
        example = _make_example()
        batch_size = 2
        server = Server(example=example, batch_size=batch_size, num_buffers=2)
        try:
            batch_samples = [_make_sample(i) for i in range(batch_size)]
            for s in batch_samples:
                server.submit(s)

            out = server.sample()
            assert out is not None
            leaves, _ = optree.tree_flatten(out.batch)
            assert all(isinstance(leaf, np.ndarray) and not leaf.flags.owndata for leaf in leaves)
            _assert_pytree_bytes_equal(out.batch, _stack_expected(batch_samples))
        finally:
            server.close()

    def test_sample_views_non_owning_over_tcp(self, make_server, make_client):
        example = _make_example()
        batch_size = 2
        server, port = make_server(example, batch_size=batch_size, num_buffers=2)
        client = make_client("tcp", "127.0.0.1", port, example)

        batch_samples = [_make_sample(i) for i in range(batch_size)]
        for s in batch_samples:
            client.send(s)

        out = server.sample()
        assert out is not None
        leaves, _ = optree.tree_flatten(out.batch)
        assert all(isinstance(leaf, np.ndarray) and not leaf.flags.owndata for leaf in leaves)
        _assert_pytree_bytes_equal(out.batch, _stack_expected(batch_samples))

    def test_dataset_iter_copy_true_survives_wrap_around(self):
        example = _make_example()
        batch_size = 3
        num_buffers = 2
        num_batches = 6
        server = Server(example=example, batch_size=batch_size, num_buffers=num_buffers)
        it = server.dataset_iter(copy=True)
        retained: list[Sample] = []
        expected_batches: list[dict] = []

        try:
            for b in range(num_batches):
                batch_samples = [_make_sample(b * batch_size + i) for i in range(batch_size)]
                expected_batches.append(_stack_expected(batch_samples))
                for s in batch_samples:
                    server.submit(s)
                sample = next(it)
                leaves, _ = optree.tree_flatten(sample.batch)
                assert all(isinstance(leaf, np.ndarray) and leaf.flags.owndata for leaf in leaves)
                retained.append(sample)

            # Verify every retained copy is intact after multiple ring wrap-arounds.
            for sample, expected in zip(retained, expected_batches):
                _assert_pytree_bytes_equal(sample.batch, expected)
        finally:
            server.close()


class TestSampleInfoInvariants:
    def test_in_process_sample_info_invariants(self):
        example = _make_example()
        batch_size = 4
        num_buffers = 3
        capacity = batch_size * num_buffers
        server = Server(example=example, batch_size=batch_size, num_buffers=num_buffers)
        try:
            for i in range(batch_size):
                server.submit(_make_sample(i))
            out1 = server.sample()
            assert out1 is not None
            assert isinstance(out1.info, SampleInfo)
            assert out1.info.active_connections == 0
            assert out1.info.push_blocked_count == 0
            assert out1.info.samples_inserted_total == 0
            assert out1.info.store_size == 0

            for i in range(batch_size * 2):
                server.submit(_make_sample(batch_size + i))
            out2 = server.sample()
            assert out2 is not None
            assert out2.info.store_size == batch_size
            assert 0 <= out2.info.store_size <= capacity

            out3 = server.sample()
            assert out3 is not None
            assert out3.info.store_size == 0
            assert out3.info.active_connections == 0
            assert out3.info.push_blocked_count == 0
            assert out3.info.samples_inserted_total == 0
        finally:
            server.close()

    def test_tcp_active_connections_and_samples_inserted_total(self):
        example = _make_example()
        batch_size = 4
        num_buffers = 4
        capacity = batch_size * num_buffers
        port = free_port()
        server = Server(
            example=example,
            batch_size=batch_size,
            transport=TcpTransport(port=port),
            num_buffers=num_buffers,
        )
        server.start()

        c1 = c2 = None
        try:
            # Connect directly without a probe socket so active_connections is exact.
            c1 = _connect_tcp_client("127.0.0.1", port, example)
            c2 = _connect_tcp_client("127.0.0.1", port, example)

            total_sent = 12
            for i in range(total_sent // 2):
                c1.send(_make_sample(i))
                c2.send(_make_sample(100 + i))
            c1.wait()
            c2.wait()

            prev_inserted = 0
            for b in range(total_sent // batch_size):
                out = server.sample()
                assert out is not None
                info = out.info
                assert info.active_connections == 2
                assert info.push_blocked_count == 0
                assert 0 <= info.store_size <= capacity
                assert info.samples_inserted_total >= (b + 1) * batch_size
                assert info.samples_inserted_total >= prev_inserted
                prev_inserted = info.samples_inserted_total

            assert prev_inserted == total_sent
        finally:
            if c1 is not None:
                c1.close()
            if c2 is not None:
                c2.close()
            server.close()

    def test_tcp_push_blocked_count_under_backpressure(self, make_server, make_client):
        example = {"x": np.zeros((4,), dtype=np.float32)}
        batch_size = 2
        num_buffers = 2
        capacity = batch_size * num_buffers
        total_sent = 512
        total_batches = total_sent // batch_size

        server, port = make_server(example, batch_size=batch_size, num_buffers=num_buffers)
        # High client inflight cap forces backpressure into the server's SPSC queue.
        client = make_client("tcp", "127.0.0.1", port, example, max_inflight_msgs=1024)

        for i in range(total_sent):
            client.send({"x": np.full((4,), i, dtype=np.float32)})

        observed_blocked = 0
        last_info = None
        batches_read = 0
        while batches_read < total_batches - 1:
            out = server.sample()
            assert out is not None
            batches_read += 1
            last_info = out.info
            assert 0 <= last_info.store_size <= capacity
            if last_info.push_blocked_count > 0:
                observed_blocked = last_info.push_blocked_count
                break

        assert observed_blocked > 0, f"expected push_blocked_count > 0, last_info={last_info}"

        # push_blocked_count is cumulative and must never decrease.
        next_out = server.sample()
        assert next_out is not None
        assert next_out.info.push_blocked_count >= observed_blocked


class TestCleanShutdown:
    def test_close_unblocks_waiting_sample_in_process(self):
        example = _make_example()
        server = Server(example=example, batch_size=4, num_buffers=2)
        entered = threading.Event()
        result: list[Sample | None] = []

        def waiter() -> None:
            entered.set()
            result.append(server.sample())

        t = threading.Thread(target=waiter, daemon=True)
        t.start()
        assert entered.wait(timeout=2.0)
        t.join(timeout=0.05)
        assert t.is_alive(), "sample() should block while no batch is ready"

        server.close()
        t.join(timeout=5.0)
        assert not t.is_alive(), "close() did not unblock waiting sample()"
        assert result == [None]
        assert server.sample() is None
        assert list(server.dataset_iter()) == []

    def test_close_unblocks_waiting_sample_tcp(self, make_server):
        example = _make_example()
        server, _port = make_server(example, batch_size=4, num_buffers=2)
        entered = threading.Event()
        result: list[Sample | None] = []

        def waiter() -> None:
            entered.set()
            result.append(server.sample())

        t = threading.Thread(target=waiter, daemon=True)
        t.start()
        assert entered.wait(timeout=2.0)
        t.join(timeout=0.05)
        assert t.is_alive(), "sample() should block while no batch is ready"

        server.close()
        t.join(timeout=5.0)
        assert not t.is_alive(), "close() did not unblock waiting sample()"
        assert result == [None]
        assert server.sample() is None
        assert list(server.dataset_iter()) == []
