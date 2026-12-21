"""Tests for Uniform replay sampler, SampleInfo metadata, and replay config validation."""

import threading

import numpy as np
import pytest

from echo import Fifo, Server, TcpClient, TcpTransport, Uniform

from conftest import free_port, wait_for_listen

EXAMPLE = {
    "id": np.zeros((1,), dtype=np.int64),
    "obs": np.zeros((4,), dtype=np.float32),
}


def _sample_item(i: int) -> dict:
    return {
        "id": np.array([i], dtype=np.int64),
        "obs": np.full((4,), float(i), dtype=np.float32),
    }


class TestUniformSampling:
    def test_without_replacement_and_metadata(self):
        capacity = 16
        batch_size = 8
        server = Server(
            EXAMPLE,
            batch_size=batch_size,
            capacity=capacity,
            chunk_size=4,
            sampler=Uniform(seed=42),
        )
        try:
            for i in range(capacity):
                server.submit(_sample_item(i))

            sample = server.sample()
            assert sample is not None
            info = sample.info
            assert info.store_size == capacity
            assert info.priorities is None
            assert info.keys is not None
            assert info.keys.dtype == np.uint64
            assert info.keys.shape == (batch_size,)
            assert info.probabilities is not None
            assert info.probabilities.dtype == np.float64
            assert info.probabilities.shape == (batch_size,)
            np.testing.assert_allclose(info.probabilities, 1.0 / capacity)

            ids = sample.batch["id"].flatten()
            assert len(set(ids.tolist())) == batch_size
            np.testing.assert_array_equal(ids.astype(np.uint64), info.keys)
            np.testing.assert_array_equal(
                sample.batch["obs"],
                np.repeat(ids[:, None].astype(np.float32), 4, axis=1),
            )
            assert not sample.batch["id"].flags.owndata
            assert not sample.batch["obs"].flags.owndata
        finally:
            server.close()

    def test_fifo_leaves_replay_metadata_none(self):
        server = Server(EXAMPLE, batch_size=2, num_buffers=2, sampler=Fifo())
        try:
            server.submit(_sample_item(0))
            server.submit(_sample_item(1))
            sample = server.sample()
            assert sample is not None
            assert sample.info.keys is None
            assert sample.info.probabilities is None
            assert sample.info.priorities is None
            assert sample.info.store_size == 0
        finally:
            server.close()

    def test_seed_determinism_and_sort_indices(self):
        capacity = 24
        batch_size = 8

        def run(sort_indices: bool, seed: int) -> tuple[np.ndarray, np.ndarray]:
            server = Server(
                EXAMPLE,
                batch_size=batch_size,
                capacity=capacity,
                chunk_size=4,
                sampler=Uniform(sort_indices=sort_indices, seed=seed),
            )
            try:
                for i in range(capacity):
                    server.submit(_sample_item(i))
                out = server.sample()
                assert out is not None
                assert out.info.keys is not None
                return np.copy(out.info.keys), np.copy(out.batch["id"].flatten())
            finally:
                server.close()

        k1, id1 = run(sort_indices=False, seed=12345)
        k2, id2 = run(sort_indices=False, seed=12345)
        np.testing.assert_array_equal(k1, k2)
        np.testing.assert_array_equal(id1, id2)
        assert not np.array_equal(k1, np.sort(k1)), "default sort_indices=False should shuffle"

        ks, ids = run(sort_indices=True, seed=12345)
        np.testing.assert_array_equal(ks, np.sort(ks))
        np.testing.assert_array_equal(ids.astype(np.uint64), ks)

    def test_statistical_uniformity_chi_squared(self):
        capacity = 16
        batch_size = 4
        draws = 800
        counts = np.zeros(capacity, dtype=np.int64)

        server = Server(
            EXAMPLE,
            batch_size=batch_size,
            capacity=capacity,
            chunk_size=4,
            sampler=Uniform(seed=7),
        )
        try:
            for i in range(capacity):
                server.submit(_sample_item(i))

            for _ in range(draws):
                sample = server.sample()
                assert sample is not None
                ids = sample.batch["id"].flatten()
                assert len(set(ids.tolist())) == batch_size
                for idx in ids:
                    counts[idx] += 1
        finally:
            server.close()

        expected = draws * batch_size / capacity  # 200 per item
        chi2 = float(np.sum((counts - expected) ** 2 / expected))
        # df = 15: 99.9% critical value is ~37.7.
        assert chi2 < 45.0, f"chi-squared={chi2:.2f} too high for counts={counts.tolist()}"

    def test_dataset_iter_copy_true_survives_ping_pong_reuse(self):
        server = Server(
            EXAMPLE,
            batch_size=4,
            capacity=8,
            chunk_size=4,
            sampler=Uniform(seed=11),
        )
        try:
            for i in range(8):
                server.submit(_sample_item(i))

            it = server.dataset_iter(copy=True)
            retained = [next(it) for _ in range(5)]
            for sample in retained:
                assert sample.batch["id"].flags.owndata
                assert sample.batch["obs"].flags.owndata
                assert sample.info.keys is not None
                np.testing.assert_array_equal(
                    sample.batch["id"].flatten().astype(np.uint64),
                    sample.info.keys,
                )
        finally:
            server.close()

    def test_tcp_end_to_end_and_clean_close(self):
        port = free_port()
        server = Server(
            EXAMPLE,
            batch_size=4,
            transport=TcpTransport(port=port),
            capacity=16,
            chunk_size=4,
            sampler=Uniform(sort_indices=True, seed=9),
        )
        server.start()
        wait_for_listen(port)

        client = None
        collected = []

        def drain():
            for sample in server.dataset_iter(copy=True):
                collected.append(sample)
                if len(collected) >= 3:
                    break

        t = threading.Thread(target=drain, daemon=True)
        t.start()
        try:
            client = TcpClient(host="127.0.0.1", port=port, data_sample=EXAMPLE)
            for i in range(16):
                client.send(_sample_item(i))
            client.wait()
            t.join(timeout=5.0)
            assert not t.is_alive()
            assert len(collected) == 3
            for s in collected:
                assert s.info.keys is not None
                np.testing.assert_array_equal(s.info.keys, np.sort(s.info.keys))
                assert s.info.probabilities is not None
                assert s.info.priorities is None
                assert 4 <= s.info.store_size <= 16
        finally:
            if client is not None:
                client.close()
            server.close()
        assert server.sample() is None


class TestReplayConfigValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"batch_size": 0},
            {"batch_size": -4},
            {"batch_size": 4, "capacity": 0},
            {"batch_size": 4, "capacity": -8},
            {"batch_size": 4, "capacity": 16, "chunk_size": 0},
            {"batch_size": 4, "capacity": 16, "chunk_size": -2},
            {"batch_size": 4, "capacity": 10, "chunk_size": 4, "sampler": Uniform()},
            {"batch_size": 8, "capacity": 6, "chunk_size": 2, "sampler": Uniform()},
            {"batch_size": 4, "capacity": 4, "chunk_size": 4, "sampler": Uniform()},
            {"batch_size": 4, "capacity": 16, "num_buffers": 4},
            {"batch_size": 4, "num_buffers": 1},
            {"batch_size": 4, "num_buffers": 0},
            {"batch_size": 4, "capacity": 16, "chunk_size": 2, "sampler": Fifo()},
            {"batch_size": 4, "capacity": 16, "write_headroom": 4, "sampler": Fifo()},
            {"batch_size": 4, "capacity": 16, "write_headroom": 4},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "write_headroom": 0, "sampler": Uniform()},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "write_headroom": -4, "sampler": Uniform()},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "write_headroom": 6, "sampler": Uniform()},
            {"batch_size": 1 << 62, "num_buffers": 3, "write_headroom": 1 << 62, "sampler": Uniform()},
            {"batch_size": 4, "sampler": "uniform"},
        ],
    )
    def test_invalid_config_raises_value_error(self, kwargs):
        with pytest.raises(ValueError):
            Server(EXAMPLE, **kwargs)

    def test_uniform_accepts_explicit_headroom_and_default_chunk_size(self):
        server = Server(
            EXAMPLE,
            batch_size=4,
            capacity=16,
            write_headroom=8,
            sampler=Uniform(),
        )
        try:
            for i in range(4):
                server.submit(_sample_item(i))
            out = server.sample()
            assert out is not None
            assert out.info.store_size == 4
        finally:
            server.close()
