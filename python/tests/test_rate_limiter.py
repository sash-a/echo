"""Tests for MinSize and SampleToInsertRatio rate limiters and validation."""

import math
import threading
import time

import numpy as np
import pytest
from conftest import free_port, wait_for_listen
from echo import (
    Fifo,
    MinSize,
    Prioritised,
    SampleToInsertRatio,
    Server,
    TcpClient,
    TcpTransport,
    Uniform,
)

EXAMPLE = {
    "id": np.zeros((1,), dtype=np.int64),
}


def _item(i: int) -> dict:
    return {"id": np.array([i], dtype=np.int64)}


class TestMinSize:
    def test_blocks_uniform_sample_until_min_size_reached(self):
        server = Server(
            EXAMPLE,
            batch_size=4,
            capacity=16,
            chunk_size=4,
            sampler=Uniform(seed=7),
            rate_limiter=MinSize(min_size_to_sample=8),
        )
        received = []

        def consume():
            received.append(server.sample())

        t = threading.Thread(target=consume, daemon=True)
        t.start()
        try:
            for i in range(4):
                server.submit(_item(i))
            time.sleep(0.05)
            assert t.is_alive(), "sample() must block below min_size_to_sample"

            for i in range(4, 8):
                server.submit(_item(i))
            t.join(timeout=5.0)
            assert not t.is_alive()
            sample = received[0]
            assert sample is not None
            assert sample.info.store_size == 8
        finally:
            server.close()

    def test_blocks_fifo_sample_until_min_size_reached(self):
        server = Server(
            EXAMPLE,
            batch_size=4,
            capacity=12,
            sampler=Fifo(),
            rate_limiter=MinSize(min_size_to_sample=8),
        )
        received = []

        def consume():
            received.append(server.sample())

        t = threading.Thread(target=consume, daemon=True)
        t.start()
        try:
            for i in range(4):
                server.submit(_item(i))
            time.sleep(0.05)
            assert t.is_alive(), "Fifo sample() must block below min_size_to_sample"

            for i in range(4, 8):
                server.submit(_item(i))
            t.join(timeout=5.0)
            assert not t.is_alive()
            sample = received[0]
            assert sample is not None
            np.testing.assert_array_equal(sample.batch["id"].flatten(), [0, 1, 2, 3])
        finally:
            server.close()

    def test_close_unblocks_consumer_waiting_on_min_size(self):
        server = Server(
            EXAMPLE,
            batch_size=4,
            capacity=16,
            chunk_size=4,
            sampler=Uniform(seed=1),
            rate_limiter=MinSize(min_size_to_sample=12),
        )
        out = []
        t = threading.Thread(target=lambda: out.append(server.sample()), daemon=True)
        t.start()
        time.sleep(0.05)
        assert t.is_alive()
        server.close()
        t.join(timeout=5.0)
        assert not t.is_alive()
        assert out == [None]


class TestSampleToInsertRatio:
    @pytest.mark.parametrize(
        "spi,min_size,error_buffer,total_inserts,total_samples",
        [
            # High spi: learner wants 2 samples per insert, so consumer waits on actors.
            (2.0, 8, 8.0, 40, 64),
            # Low spi: actors insert 2x faster than learner samples, so actors wait on learner.
            (0.5, 8, 4.0, 40, 16),
        ],
    )
    def test_bidirectional_ratio_stays_within_bounds(
        self, spi, min_size, error_buffer, total_inserts, total_samples
    ):
        min_diff = min_size * spi - error_buffer
        max_diff = min_size * spi + error_buffer
        server = Server(
            EXAMPLE,
            batch_size=4,
            capacity=48,
            chunk_size=4,
            sampler=Uniform(seed=3),
            rate_limiter=SampleToInsertRatio(
                samples_per_insert=spi,
                min_size_to_sample=min_size,
                error_buffer=error_buffer,
            ),
        )
        pending_inserts = 0
        completed_inserts = 0
        pending_samples = 0
        completed_samples = 0
        lock = threading.Lock()
        violations = []

        def producer(start: int, stop: int):
            nonlocal pending_inserts, completed_inserts
            for i in range(start, stop):
                with lock:
                    pending_inserts += 1
                server.submit(_item(i))
                with lock:
                    completed_inserts += 1
                    diff = completed_inserts * spi - pending_samples
                    if diff > max_diff + 1e-9:
                        violations.append(f"producer overshoot: {diff} > {max_diff}")

        def consumer():
            nonlocal pending_samples, completed_samples
            while completed_samples < total_samples:
                with lock:
                    pending_samples += 4
                s = server.sample()
                if s is None:
                    break
                with lock:
                    diff_before = pending_inserts * spi - completed_samples
                    if diff_before < min_diff - 1e-9:
                        violations.append(f"consumer undershoot: {diff_before} < {min_diff}")
                    completed_samples += 4

        mid = total_inserts // 2
        t1 = threading.Thread(target=producer, args=(0, mid), daemon=True)
        t2 = threading.Thread(target=producer, args=(mid, total_inserts), daemon=True)
        tc = threading.Thread(target=consumer, daemon=True)
        t1.start()
        t2.start()
        tc.start()
        try:
            tc.join(timeout=10.0)
            t1.join(timeout=10.0)
            t2.join(timeout=10.0)
            assert not tc.is_alive()
            assert not t1.is_alive()
            assert not t2.is_alive()
            assert not violations
            assert completed_samples == total_samples
            assert completed_inserts == total_inserts
        finally:
            server.close()

    def test_low_spi_auto_headroom_does_not_stall_prematurely(self):
        # spi=0.25, batch_size=4 => auto headroom must be >= ceil(4/0.25) = 16.
        # max_diff = 8 * 0.25 + 4 = 6.0 => up to 24 inserts before first sample!
        spi = 0.25
        server = Server(
            EXAMPLE,
            batch_size=4,
            capacity=16,
            chunk_size=4,
            sampler=Uniform(seed=5),
            rate_limiter=SampleToInsertRatio(
                samples_per_insert=spi,
                min_size_to_sample=8,
                error_buffer=4.0,
            ),
        )
        try:
            # Fill capacity (16) and sample once to advance write_limit by auto headroom (>= 16).
            for i in range(16):
                server.submit(_item(i))
            first = server.sample()
            assert first is not None
            # After 1 batch (4 samples), max_inserts solves i*0.25 - 4 <= 6 => i <= 40.
            # With auto headroom >= 16, write_limit >= 32, so 16 more inserts succeed immediately.
            done = threading.Event()

            def insert_burst():
                for i in range(16, 32):
                    server.submit(_item(i))
                done.set()

            t = threading.Thread(target=insert_burst, daemon=True)
            t.start()
            assert done.wait(timeout=2.0), "low spi burst stalled prematurely on write_limit"
            t.join(timeout=2.0)
        finally:
            server.close()

    def test_close_unblocks_blocked_submit_and_sample_and_tcp(self):
        # 1. Blocked in-process submit() at max_diff = 8 * 1.0 + 4 = 12 (capacity = 24).
        s_prod = Server(
            EXAMPLE,
            batch_size=4,
            capacity=24,
            chunk_size=4,
            sampler=Uniform(seed=1),
            rate_limiter=SampleToInsertRatio(1.0, 8, 4.0),
        )
        for i in range(12):
            s_prod.submit(_item(i))
        tp = threading.Thread(target=lambda: s_prod.submit(_item(12)), daemon=True)
        tp.start()
        time.sleep(0.05)
        assert tp.is_alive(), "submit() must block at max_diff"
        s_prod.close()
        tp.join(timeout=5.0)
        assert not tp.is_alive()

        # 2. Blocked sample() below min_diff = 8 * 1.0 - 4 = 4.
        s_cons = Server(
            EXAMPLE,
            batch_size=4,
            capacity=24,
            chunk_size=4,
            sampler=Uniform(seed=2),
            rate_limiter=SampleToInsertRatio(1.0, 8, 4.0),
        )
        for i in range(8):
            s_cons.submit(_item(i))
        assert s_cons.sample() is not None  # samples=4, diff=4
        assert s_cons.sample() is not None  # samples=8, diff=0 < 4
        out = []
        tc = threading.Thread(target=lambda: out.append(s_cons.sample()), daemon=True)
        tc.start()
        time.sleep(0.05)
        assert tc.is_alive(), "sample() must block below min_diff"
        s_cons.close()
        tc.join(timeout=5.0)
        assert not tc.is_alive()
        assert out == [None]

        # 3. TCP actor blocked on SampleToInsertRatio shuts down cleanly.
        port = free_port()
        s_tcp = Server(
            EXAMPLE,
            batch_size=4,
            transport=TcpTransport(port=port),
            capacity=24,
            chunk_size=4,
            producer_queue_size=4,
            sampler=Uniform(seed=4),
            rate_limiter=SampleToInsertRatio(1.0, 8, 4.0),
        )
        s_tcp.start()
        wait_for_listen(port)
        client = TcpClient(host="127.0.0.1", port=port, data_sample=EXAMPLE)
        try:
            for i in range(20):
                client.send(_item(i))
            time.sleep(0.05)
        finally:
            client.close()
            s_tcp.close()
        assert s_tcp.sample() is None


class TestRateLimiterValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            # Unknown rate_limiter type.
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": "min_size"},
            # MinSize bounds on Uniform.
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": MinSize(-1)},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": MinSize(0)},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": MinSize(2)},
            {"batch_size": 8, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": MinSize(6)},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": MinSize(17)},
            # MinSize bounds on Fifo.
            {"batch_size": 4, "capacity": 12, "sampler": Fifo(), "rate_limiter": MinSize(2)},
            {"batch_size": 4, "capacity": 12, "sampler": Fifo(), "rate_limiter": MinSize(13)},
            # SampleToInsertRatio invalid samples_per_insert.
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(0.0, 8, 4.0)},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(-1.0, 8, 4.0)},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(math.nan, 8, 4.0)},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(math.inf, 8, 4.0)},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(-math.inf, 8, 4.0)},
            # SampleToInsertRatio invalid error_buffer (< max(batch_size, chunk_size * spi) or non-finite).
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(1.0, 8, 3.9)},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(2.0, 8, 7.9)},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(1.0, 8, math.nan)},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(1.0, 8, math.inf)},
            # SampleToInsertRatio bounds overflowing to +/-inf.
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(2e307, 16, 8e307)},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(1e307, 16, 4e307)},
            # SampleToInsertRatio invalid min_size_to_sample.
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(1.0, 2, 4.0)},
            {"batch_size": 8, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(1.0, 6, 8.0)},
            {"batch_size": 4, "capacity": 16, "chunk_size": 4, "sampler": Uniform(), "rate_limiter": SampleToInsertRatio(1.0, 17, 4.0)},
            {"batch_size": 4, "capacity": 12, "sampler": Fifo(), "rate_limiter": SampleToInsertRatio(1.0, 13, 4.0)},
        ],
    )
    def test_invalid_rate_limiter_raises_value_error(self, kwargs):
        with pytest.raises(ValueError):
            Server(EXAMPLE, **kwargs)


@pytest.mark.parametrize(
    "sampler_factory",
    [
        lambda: Fifo(),
        lambda: Uniform(seed=11),
        lambda: Prioritised(priority_exponent=0.5, seed=11),
    ],
    ids=["fifo", "uniform", "prioritised"],
)
@pytest.mark.parametrize(
    "limiter_factory",
    [
        lambda: None,
        lambda: MinSize(min_size_to_sample=8),
        lambda: SampleToInsertRatio(
            samples_per_insert=1.0,
            min_size_to_sample=8,
            error_buffer=4.0,
        ),
    ],
    ids=["unconstrained", "min_size", "sample_to_insert_ratio"],
)
def test_all_sampler_and_rate_limiter_combinations_end_to_end(
    sampler_factory, limiter_factory
):
    sampler = sampler_factory()
    limiter = limiter_factory()
    kwargs = {"capacity": 16, "sampler": sampler, "rate_limiter": limiter}
    if not isinstance(sampler, Fifo):
        kwargs["chunk_size"] = 4

    server = Server(EXAMPLE, batch_size=4, **kwargs)
    try:
        for i in range(8):
            if isinstance(sampler, Prioritised):
                server.submit(_item(i), priority=float(i + 1))
            else:
                server.submit(_item(i))
        sample = server.sample()
        assert sample is not None
        assert sample.batch["id"].shape == (4, 1)
        if isinstance(sampler, Fifo):
            assert sample.info.keys is None
            assert sample.info.probabilities is None
            assert sample.info.priorities is None
            np.testing.assert_array_equal(sample.batch["id"].flatten(), [0, 1, 2, 3])
        elif isinstance(sampler, Uniform):
            assert sample.info.keys is not None and len(sample.info.keys) == 4
            assert sample.info.probabilities is not None
            assert sample.info.priorities is None
            assert sample.info.store_size == 8
        else:
            assert sample.info.keys is not None and len(sample.info.keys) == 4
            assert sample.info.probabilities is not None
            assert sample.info.priorities is not None
            assert sample.info.store_size == 8
    finally:
        server.close()
