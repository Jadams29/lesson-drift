# src/tooldrift/runner.py
"""Runs independent jobs (episodes) concurrently, so vLLM can batch them (4x scale-up, 2026-12-10)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

WORKERS = 8


def run_many[T](jobs: Sequence[Callable[[], T]], workers: int = WORKERS) -> list[T]:
    """Runs the jobs on a thread pool and returns their results in job order (an exception in any job is raised)."""
    if workers <= 1:
        return [job() for job in jobs]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(job) for job in jobs]
        return [f.result() for f in futures]
