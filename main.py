#!/usr/bin/env python3
"""
Simulating a Distributed Task Execution System
----------------------------------------------
- Master node creates tasks (square of numbers).
- Worker nodes process tasks in parallel using multiprocessing.Pool.
- Compares sequential vs. parallel execution.
- Visualizes the topology (Master + Workers) with NetworkX and Matplotlib.

Run:
    python main.py --tasks 1 2 3 4 5 6 --workers 3 --delay 0.5

Outputs:
    - Console results with sequential and parallel timings.
    - Image: distributed_topology.png
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from math import ceil
from multiprocessing import Pool, cpu_count, freeze_support
from typing import Iterable, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx


# --- Function executed by worker nodes (must be top-level for Windows pickling) ---
def worker_task(x: int, delay: float = 0.5) -> int:
    """Simulate some work by sleeping, then return x squared."""
    time.sleep(delay)
    return x * x


def run_sequential(tasks: Iterable[int], delay: float) -> Tuple[List[int], float]:
    start = time.perf_counter()
    results = [worker_task(t, delay) for t in tasks]
    elapsed = time.perf_counter() - start
    return results, elapsed


def _chunksize_hint(n_tasks: int, n_workers: int) -> int:
    """
    A tiny heuristic for Pool.starmap chunksize to reduce scheduling overhead.
    For small workloads, bigger chunks reduce overhead; never less than 1.
    """
    # Aim ~4 chunks per worker (tuneable), at least 1
    return max(1, n_tasks // max(1, (n_workers * 4)))


def run_parallel(tasks: List[int], workers: int, delay: float) -> Tuple[List[int], float]:
    """
    Execute tasks in parallel using a process Pool.
    - Uses starmap (top-level function → picklable on Windows).
    - Starts the timer AFTER the pool is created to avoid spawn overhead in timing.
    """
    n_tasks = len(tasks)
    chunksize = _chunksize_hint(n_tasks, workers)

    with Pool(processes=workers) as pool:
        start = time.perf_counter()  # measure only the actual parallel work
        results = pool.starmap(worker_task, [(t, delay) for t in tasks], chunksize=chunksize)
        elapsed = time.perf_counter() - start

    return results, elapsed


def visualize_topology(master_label: str, workers: int, out_path: str = "distributed_topology.png") -> None:
    """
    Draw a directed graph with one Master and N workers. Save to out_path.
    """
    G = nx.DiGraph()

    # Add master node and worker nodes
    G.add_node(master_label)
    worker_labels = [f"Worker-{i}" for i in range(1, workers + 1)]
    for w in worker_labels:
        G.add_node(w)
        G.add_edge(master_label, w, label="Task")
        G.add_edge(w, master_label, label="Result")

    # Use spring_layout for a clean layout; seed for reproducibility
    pos = nx.spring_layout(G, seed=42)

    # Build the figure with constrained layout (avoids tight_layout warning)
    fig = plt.figure(figsize=(8, 6), dpi=150, constrained_layout=True)
    nx.draw(G, pos, with_labels=True, node_size=2000, font_size=10, arrows=True)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=nx.get_edge_attributes(G, 'label'), font_size=9)
    plt.title("Distributed Task Execution System")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate a Distributed Task Execution System (squaring numbers).")
    parser.add_argument(
        "--tasks",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5, 6],
        help="List of integer tasks to process (default: 1 2 3 4 5 6).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(2, min(4, cpu_count())),
        help="Number of worker processes (default: min(4, CPU cores), at least 2).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Artificial delay per task in seconds (simulates computation cost). Default: 0.5",
    )
    parser.add_argument(
        "--save-diagram",
        type=str,
        default="distributed_topology.png",
        help="Output path for the topology diagram PNG (default: distributed_topology.png)",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    tasks = list(args.tasks)
    n_tasks = len(tasks)
    workers = args.workers
    delay = args.delay

    print("Input tasks:", tasks)
    print(f"Workers: {workers} (CPU cores: {cpu_count()})")
    print(f"Per-task simulated delay: {delay:.2f}s")
    print()

    # Sequential
    seq_results, seq_time = run_sequential(tasks, delay)
    print("Sequential results:", seq_results)
    print(f"Sequential total time: {seq_time:.2f} seconds")

    # Parallel
    par_results, par_time = run_parallel(tasks, workers, delay)
    print("Parallel results:  ", par_results)
    print(f"Parallel total time:   {par_time:.2f} seconds")

    # Speedup + simple theoretical lower bound (ignoring overhead)
    if par_time > 0:
        speedup = seq_time / par_time
        print(f"Estimated speedup (Seq/Par): {speedup:.2f}x")

    ideal_lower_bound = ceil(n_tasks / workers) * delay
    print(f"Theoretical lower bound (ceil(N/W)*delay): ~{ideal_lower_bound:.2f}s (excludes overhead)")
    print()

    # Visualize
    visualize_topology("Master", workers, args.save_diagram)
    print(f"Topology diagram saved to: {os.path.abspath(args.save_diagram)}")

    # Sanity check
    if seq_results != par_results:
        print("WARNING: Sequential and parallel results differ!")

    return 0


if __name__ == "__main__":
    # Required on Windows for multiprocessing to safely spawn child processes
    freeze_support()
    raise SystemExit(main())