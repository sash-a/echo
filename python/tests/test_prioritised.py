"""Tests for Prioritised replay sampler, update_priorities, and validation."""

import threading

import numpy as np
import pytest
from echo import Fifo, MinSize, Prioritised, SampleToInsertRatio, Server, Uniform

EXAMPLE = {
    "id": np.zeros((1,), dtype=np.int64),
    "obs": np.zeros((4,), dtype=np.float32),
}


def _sample_item(i: int) -> dict:
    return {
        "id": np.array([i], dtype=np.int64),
        "obs": np.full((4,), float(i), dtype=np.float32),
    }


class TestPrioritisedSampling:
    def test_empirical_frequencies_match_alpha_weighting(self):
        capacity = 8
        batch_size = 1
        alpha = 0.8
        prios = np.array([1.0, 2.0, 4.0, 8.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        weights = prios**alpha
        expected_probs = weights / weights.sum()

        server = Server(
            EXAMPLE,
            batch_size=batch_size,
            capacity=capacity,
            chunk_size=2,
            sampler=Prioritised(priority_exponent=alpha, seed=42),
        )
        try:
            for i, p in enumerate(prios):
                server.submit(_sample_item(i), priority=float(p))

            draws = 4000
            counts = np.zeros(capacity, dtype=np.int64)
            for _ in range(draws):
                sample = server.sample()
                assert sample is not None
                info = sample.info
                assert info.store_size == capacity
                assert info.keys is not None
                assert info.keys.dtype == np.uint64
                assert info.probabilities is not None
                assert info.probabilities.dtype == np.float64
                assert info.priorities is not None
                assert info.priorities.dtype == np.float64
                k = int(info.keys[0])
                assert int(sample.batch["id"].item()) == k
                assert np.isclose(info.probabilities[0], expected_probs[k])
                assert np.isclose(info.priorities[0], prios[k])
                counts[k] += 1

            expected_counts = expected_probs * draws
            chi2 = float(np.sum((counts - expected_counts) ** 2 / expected_counts))
            # df = 7: 99.9% critical value is ~24.3.
            assert chi2 < 30.0, f"chi2={chi2:.2f} counts={counts.tolist()}"
        finally:
            server.close()

    def test_alpha_zero_uniform_and_without_replacement_metadata(self):
        capacity = 12
        batch_size = 4
        draws = 600
        counts = np.zeros(capacity, dtype=np.int64)

        server = Server(
            EXAMPLE,
            batch_size=batch_size,
            capacity=capacity,
            chunk_size=4,
            sampler=Prioritised(priority_exponent=0.0, seed=7),
        )
        try:
            for i in range(capacity):
                server.submit(_sample_item(i), priority=float(i + 1) ** 2)

            for _ in range(draws):
                sample = server.sample()
                assert sample is not None
                info = sample.info
                assert info.keys is not None
                assert info.probabilities is not None
                assert info.priorities is not None
                assert not sample.batch["id"].flags.owndata
                assert not sample.batch["obs"].flags.owndata

                ids = sample.batch["id"].flatten()
                assert len(set(ids.tolist())) == batch_size
                np.testing.assert_array_equal(ids.astype(np.uint64), info.keys)
                np.testing.assert_allclose(info.probabilities, 1.0 / capacity)
                for idx in ids:
                    counts[idx] += 1
        finally:
            server.close()

        expected = draws * batch_size / capacity
        chi2 = float(np.sum((counts - expected) ** 2 / expected))
        # df = 11: 99.9% critical value is ~31.3.
        assert chi2 < 38.0, f"chi2={chi2:.2f} counts={counts.tolist()}"

    def test_seed_determinism_and_sort_indices(self):
        capacity = 16
        batch_size = 6

        def run(sort_indices: bool, seed: int) -> tuple[np.ndarray, np.ndarray]:
            server = Server(
                EXAMPLE,
                batch_size=batch_size,
                capacity=capacity,
                chunk_size=4,
                sampler=Prioritised(
                    priority_exponent=1.0,
                    sort_indices=sort_indices,
                    seed=seed,
                ),
            )
            try:
                for i in range(capacity):
                    server.submit(_sample_item(i), priority=float(i + 1))
                out = server.sample()
                assert out is not None
                assert out.info.keys is not None
                return np.copy(out.info.keys), np.copy(out.info.probabilities)
            finally:
                server.close()

        k1, p1 = run(sort_indices=False, seed=99)
        k2, p2 = run(sort_indices=False, seed=99)
        np.testing.assert_array_equal(k1, k2)
        np.testing.assert_allclose(p1, p2)
        assert not np.array_equal(k1, np.sort(k1))

        ks, ps = run(sort_indices=True, seed=99)
        np.testing.assert_array_equal(ks, np.sort(ks))
        # Order-independent base probabilities match regardless of sorting.
        expected = (ks.astype(np.float64) + 1.0) / np.sum(np.arange(1.0, capacity + 1.0))
        np.testing.assert_allclose(ps, expected)

    def test_zero_priority_and_uniform_fallback(self):
        capacity = 8
        batch_size = 4
        server = Server(
            EXAMPLE,
            batch_size=batch_size,
            capacity=capacity,
            chunk_size=2,
            sampler=Prioritised(priority_exponent=0.0, seed=5),
        )
        try:
            # 2 positive items and 6 zero items -> mixed fallback batch.
            for i in range(capacity):
                server.submit(_sample_item(i), priority=3.0 if i < 2 else 0.0)

            sample = server.sample()
            assert sample is not None
            info = sample.info
            assert info.keys is not None
            assert info.probabilities is not None
            keys = info.keys.tolist()
            assert len(set(keys)) == batch_size
            assert 0 in keys and 1 in keys
            for k, prob in zip(keys, info.probabilities.tolist()):
                if k in (0, 1):
                    assert np.isclose(prob, 0.5)
                else:
                    assert prob == 0.0

            # All-zero fallback: uniform 1.0 / live without NaN or stalling.
            server.update_priorities([0, 1], [0.0, 0.0])
            sample2 = server.sample()
            assert sample2 is not None
            assert sample2.info.keys is not None
            assert sample2.info.probabilities is not None
            assert len(set(sample2.info.keys.tolist())) == batch_size
            np.testing.assert_allclose(sample2.info.probabilities, 1.0 / capacity)
        finally:
            server.close()

    def test_default_max_priority_and_cross_thread_update(self):
        capacity = 8
        batch_size = 2
        server = Server(
            EXAMPLE,
            batch_size=batch_size,
            capacity=capacity,
            chunk_size=2,
            write_headroom=2,
            sampler=Prioritised(priority_exponent=1.0, sort_indices=True, seed=13),
        )
        try:
            # Initial omitted priorities default to 1.0.
            for i in range(capacity):
                server.submit(_sample_item(i))
            first = server.sample()
            assert first is not None
            assert first.info.priorities is not None
            np.testing.assert_allclose(first.info.priorities, 1.0)

            # Update key 3 from another thread to 10.0, then submit new items with priority=None.
            t = threading.Thread(target=lambda: server.update_priorities([3], [10.0]))
            t.start()
            t.join(timeout=5.0)
            assert not t.is_alive()

            # Evicts keys 0 and 1; keys 8 and 9 must inherit max_priority=10.0.
            server.submit(_sample_item(8))
            server.submit(_sample_item(9))
            # Stale keys 0 and 1 are silently ignored (even with huge value).
            server.update_priorities([0, 1], [999.0, 999.0])

            seen_high: set[int] = set()
            for _ in range(30):
                s = server.sample()
                assert s is not None
                assert s.info.keys is not None
                assert s.info.priorities is not None
                for k, pr in zip(s.info.keys.tolist(), s.info.priorities.tolist()):
                    assert 2 <= k < 10
                    if k in (3, 8, 9):
                        assert np.isclose(pr, 10.0), f"key {k} got {pr}"
                        seen_high.add(k)
                    else:
                        assert np.isclose(pr, 1.0), f"key {k} got {pr}"
                if len(seen_high) == 3:
                    break
            assert seen_high == {3, 8, 9}
        finally:
            server.close()

    def test_empty_update_priorities_is_noop(self):
        server = Server(
            EXAMPLE,
            batch_size=2,
            capacity=8,
            chunk_size=2,
            sampler=Prioritised(seed=1),
        )
        try:
            server.update_priorities([], [])
            server.update_priorities(
                np.array([], dtype=np.uint64),
                np.array([], dtype=np.float64),
            )
        finally:
            server.close()


class TestPrioritisedWithRateLimiters:
    def test_with_min_size(self):
        server = Server(
            EXAMPLE,
            batch_size=2,
            capacity=8,
            chunk_size=2,
            sampler=Prioritised(seed=1),
            rate_limiter=MinSize(min_size_to_sample=6),
        )
        got: list = []
        done = threading.Event()

        def consume():
            s = server.sample()
            if s is not None:
                got.append(s.info.store_size)
            done.set()

        t = threading.Thread(target=consume, daemon=True)
        t.start()
        try:
            for i in range(4):
                server.submit(_sample_item(i), priority=float(i + 1))
            assert not done.wait(timeout=0.05)

            for i in range(4, 6):
                server.submit(_sample_item(i), priority=float(i + 1))
            assert done.wait(timeout=2.0)
            assert got[0] >= 6
        finally:
            server.close()

    def test_with_sample_to_insert_ratio(self):
        server = Server(
            EXAMPLE,
            batch_size=2,
            capacity=16,
            chunk_size=2,
            sampler=Prioritised(priority_exponent=0.5, seed=3),
            rate_limiter=SampleToInsertRatio(
                samples_per_insert=2.0,
                min_size_to_sample=4,
                error_buffer=4.0,
            ),
        )
        try:
            for i in range(6):
                server.submit(_sample_item(i), priority=float(i + 1))
            s = server.sample()
            assert s is not None
            assert s.info.priorities is not None
            assert s.info.store_size == 6
        finally:
            server.close()


class TestPrioritisedValidation:
    @pytest.mark.parametrize("alpha", [-0.1, float("nan"), float("inf"), float("-inf")])
    def test_invalid_priority_exponent_raises_value_error(self, alpha):
        with pytest.raises(ValueError):
            Prioritised(priority_exponent=alpha)

    @pytest.mark.parametrize(
        "bad_priority",
        [-1.0, float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), np.bool_(False), 1],
    )
    def test_invalid_submit_priority_raises_value_error(self, bad_priority):
        server = Server(
            EXAMPLE,
            batch_size=2,
            capacity=8,
            chunk_size=2,
            sampler=Prioritised(),
        )
        try:
            with pytest.raises(ValueError):
                server.submit(_sample_item(0), priority=bad_priority)
        finally:
            server.close()

    @pytest.mark.parametrize("sampler", [Fifo(), Uniform()])
    def test_non_prioritised_rejects_submit_priority_and_update(self, sampler):
        server = Server(EXAMPLE, batch_size=2, capacity=8, sampler=sampler)
        try:
            with pytest.raises(ValueError):
                server.submit(_sample_item(0), priority=1.0)
            with pytest.raises(RuntimeError):
                server.update_priorities([0], [1.0])
        finally:
            server.close()

    @pytest.mark.parametrize(
        "keys,priorities",
        [
            ([0, 1], [1.0]),
            ([[0]], [[1.0]]),
            ([0], [[1.0]]),
            ([0], [-0.5]),
            ([0], [float("nan")]),
            ([0], [float("inf")]),
            ([-1], [1.0]),
            ([True], [1.0]),
            ([0], [True]),
        ],
    )
    def test_invalid_update_priorities_raises_value_error(self, keys, priorities):
        server = Server(
            EXAMPLE,
            batch_size=2,
            capacity=8,
            chunk_size=2,
            sampler=Prioritised(),
        )
        try:
            with pytest.raises(ValueError):
                server.update_priorities(keys, priorities)
        finally:
            server.close()

    @pytest.mark.parametrize("min_size", [2, 10])
    def test_prioritised_validates_min_size_bounds(self, min_size):
        with pytest.raises(ValueError):
            Server(
                EXAMPLE,
                batch_size=4,
                capacity=8,
                chunk_size=2,
                sampler=Prioritised(),
                rate_limiter=MinSize(min_size_to_sample=min_size),
            )
