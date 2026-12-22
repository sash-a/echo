"""Standalone single-machine FIFO end-to-end TCP benchmark (no Ray required)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import optree

import echo
from echo import Server, TcpClient, TcpTransport

METRIC_SPECS = (
    ("throughput_samples_per_s", "higher"),
    ("mean_us", "lower"),
    ("p50_us", "lower"),
    ("p90_us", "lower"),
    ("p99_us", "lower"),
)


def build_example() -> dict[str, np.ndarray]:
    """Atari-like RL pytree (~55 KiB/sample) with a scalar send timestamp."""
    return optree.tree_map(np.zeros_like, build_sample(0))


def build_sample(seed: int) -> dict[str, np.ndarray]:
    """Pre-allocated non-zero sample dict; actor updates `_send_ts` in place."""
    fill = 1 + (seed % 255)
    return {
        "obs": np.full((84, 84, 4), fill, dtype=np.uint8),
        "action": np.full((1,), fill, dtype=np.int32),
        "reward": np.full((1,), float(fill), dtype=np.float32),
        "done": np.full((1,), fill % 2, dtype=np.uint8),
        "next_obs": np.full((84, 84, 4), fill, dtype=np.uint8),
        "_send_ts": np.zeros((), dtype=np.float64),
    }


def payload_bytes(example: Any) -> int:
    leaves, _ = optree.tree_flatten(example)
    return sum(leaf.nbytes for leaf in leaves)


def compute_metrics(latencies_us: np.ndarray, elapsed_s: float) -> dict[str, float | int]:
    """Compute throughput and latency summary statistics in microseconds."""
    if latencies_us.size == 0:
        raise ValueError("latencies_us must be non-empty")
    if elapsed_s <= 0.0:
        raise ValueError("elapsed_s must be positive")
    n = int(latencies_us.size)
    return {
        "throughput_samples_per_s": float(n / elapsed_s),
        "mean_us": float(np.mean(latencies_us)),
        "p50_us": float(np.percentile(latencies_us, 50)),
        "p90_us": float(np.percentile(latencies_us, 90)),
        "p99_us": float(np.percentile(latencies_us, 99)),
        "elapsed_s": float(elapsed_s),
        "measured_samples": n,
    }


def compare_metrics(
    baseline: dict[str, Any],
    current: dict[str, Any],
    max_regression_pct: float,
) -> tuple[list[dict[str, Any]], bool]:
    """Compare current metrics against baseline and flag regressions above threshold."""
    rows: list[dict[str, Any]] = []
    has_regression = False
    for name, direction in METRIC_SPECS:
        base_val = float(baseline[name])
        curr_val = float(current[name])
        delta_pct = 0.0 if base_val == 0.0 else (curr_val - base_val) / base_val * 100.0
        regressed = (
            delta_pct < -max_regression_pct
            if direction == "higher"
            else delta_pct > max_regression_pct
        )
        has_regression = has_regression or regressed
        rows.append(
            {
                "metric": name,
                "baseline": base_val,
                "current": curr_val,
                "delta_pct": delta_pct,
                "regressed": regressed,
            }
        )
    return rows, has_regression


def format_summary(result: dict[str, Any]) -> str:
    cfg = result["config"]
    m = result["metrics"]
    lines = [
        (
            f"FIFO e2e: actors={cfg['actors']} batch_size={cfg['batch_size']} "
            f"num_batches={cfg['num_batches']} warmup={cfg['warmup_batches']} "
            f"payload={cfg['payload_bytes']}B"
        ),
        f"  throughput: {m['throughput_samples_per_s']:.1f} samples/s ({m['elapsed_s']:.3f}s)",
        (
            f"  latency us: mean={m['mean_us']:.1f} p50={m['p50_us']:.1f} "
            f"p90={m['p90_us']:.1f} p99={m['p99_us']:.1f}"
        ),
    ]
    return "\n".join(lines)


def format_comparison(rows: list[dict[str, Any]], max_regression_pct: float) -> str:
    header = f"{'Metric':<28} {'Baseline':>12} {'Current':>12} {'Delta %':>10}  Status"
    sep = "-" * len(header)
    lines = [f"Comparison vs baseline (max regression: {max_regression_pct:.1f}%):", header, sep]
    for r in rows:
        status = "REGRESSION" if r["regressed"] else "OK"
        lines.append(
            f"{r['metric']:<28} {r['baseline']:>12.2f} {r['current']:>12.2f} "
            f"{r['delta_pct']:>+9.2f}%  {status}"
        )
    return "\n".join(lines)


def _actor_loop(
    client: TcpClient,
    sample: dict[str, np.ndarray],
    start_event: threading.Event,
    stop_event: threading.Event,
) -> None:
    send_ts = sample["_send_ts"]
    start_event.wait()
    try:
        while not stop_event.is_set():
            send_ts[()] = time.perf_counter()
            client.send(sample)
    except OSError:
        pass


def _git_value(args: list[str], cwd: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_benchmark(
    actors: int,
    batch_size: int,
    num_batches: int,
    warmup_batches: int,
    num_buffers: int,
    max_inflight: int,
) -> dict[str, Any]:
    """Run one FIFO TCP benchmark on localhost using an ephemeral server port."""
    example = build_example()
    size_bytes = payload_bytes(example)
    server = Server(
        example,
        batch_size=batch_size,
        transport=TcpTransport(port=0),
        capacity=batch_size * num_buffers,
    )
    clients: list[TcpClient] = []
    threads: list[threading.Thread] = []
    start_event = threading.Event()
    stop_event = threading.Event()

    server.start()
    try:
        port = server.port
        clients = [
            TcpClient("127.0.0.1", port, example, max_inflight_msgs=max_inflight)
            for _ in range(actors)
        ]
        threads = [
            threading.Thread(
                target=_actor_loop,
                args=(client, build_sample(i), start_event, stop_event),
                daemon=True,
            )
            for i, client in enumerate(clients)
        ]
        for t in threads:
            t.start()
        start_event.set()

        for _ in range(warmup_batches):
            if server.sample() is None:
                raise RuntimeError("Server closed during warmup")

        # Measure exact num_batches inter-arrival window after warmup completes.
        latencies: list[np.ndarray] = []
        t_start = time.perf_counter()
        for _ in range(num_batches):
            sample = server.sample()
            if sample is None:
                raise RuntimeError("Server closed during measurement")
            arrival_ts = time.perf_counter()
            latencies.append((arrival_ts - sample.batch["_send_ts"]) * 1_000_000.0)
        elapsed_s = time.perf_counter() - t_start
    finally:
        stop_event.set()
        server.close()
        for t in threads:
            t.join(timeout=1.0)
        for client in clients:
            client.close()

    git_cwd = Path(echo.__file__).resolve().parent if echo.__file__ else Path(__file__).resolve().parent
    metrics = compute_metrics(np.concatenate(latencies), elapsed_s)
    return {
        "config": {
            "actors": actors,
            "batch_size": batch_size,
            "num_batches": num_batches,
            "warmup_batches": warmup_batches,
            "num_buffers": num_buffers,
            "max_inflight": max_inflight,
            "payload_bytes": size_bytes,
        },
        "environment": {
            "echo_version": echo.__version__,
            "echo_path": echo.__file__,
            "git_commit": _git_value(["rev-parse", "--short", "HEAD"], git_cwd),
            "git_branch": _git_value(["rev-parse", "--abbrev-ref", "HEAD"], git_cwd),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        "metrics": metrics,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-machine FIFO TCP benchmark for echo.")
    parser.add_argument("--actors", type=int, default=4, help="Concurrent TCP client threads")
    parser.add_argument("--batch-size", type=int, default=256, help="Samples per emitted batch")
    parser.add_argument("--num-batches", type=int, default=200, help="Measured batches")
    parser.add_argument("--warmup-batches", type=int, default=20, help="Unmeasured warmup batches")
    parser.add_argument("--num-buffers", type=int, default=3, help="Ring buffer batches")
    parser.add_argument("--max-inflight", type=int, default=32, help="Per-client unacked messages")
    parser.add_argument(
        "--max-regression-pct",
        type=float,
        default=15.0,
        help="Fail comparison if throughput drops or latency rises above this percent",
    )
    parser.add_argument("--save", type=Path, default=None, help="Write JSON results to this path")
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Compare results against a saved baseline JSON file",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.actors < 1 or args.batch_size < 1 or args.num_batches < 1 or args.warmup_batches < 0:
        raise ValueError("actors, batch-size, and num-batches must be >= 1; warmup-batches >= 0")

    result = run_benchmark(
        actors=args.actors,
        batch_size=args.batch_size,
        num_batches=args.num_batches,
        warmup_batches=args.warmup_batches,
        num_buffers=args.num_buffers,
        max_inflight=args.max_inflight,
    )
    print(format_summary(result))

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Saved baseline JSON to {args.save}")

    if args.compare is not None:
        baseline = json.loads(args.compare.read_text())
        if baseline.get("config") != result["config"]:
            print(
                f"ERROR: config mismatch vs {args.compare}:\n"
                f"  baseline={baseline.get('config')}\n"
                f"  current ={result['config']}",
                file=sys.stderr,
            )
            return 1
        rows, has_regression = compare_metrics(
            baseline["metrics"],
            result["metrics"],
            args.max_regression_pct,
        )
        print()
        print(format_comparison(rows, args.max_regression_pct))
        if has_regression:
            print("FAIL: performance regression exceeded threshold.", file=sys.stderr)
            return 1
        print("PASS: within regression threshold.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
