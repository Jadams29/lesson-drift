# scripts/run_core.py
"""Core run (PLAN.md §3 Core tier, §5): A, M and W on the 266 test tasks x 2 seeds.

Each drifted test task runs at v1 and at its assigned level (paired); fixed-template tasks (level V1) run once;
placebo tasks (PN, PE) run at their level only. M with seed s uses lesson store s; W is the trained adapter (LoRA "w").

Usage: uv run python scripts/run_core.py [workers]   (vLLM must serve the base plus `--lora-modules w=<adapter dir>`)
Appends to results/core/episodes.jsonl (record + full trajectory); resumable: finished (seed, condition, task, level)
keys are skipped.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from functools import partial

from langchain_core.messages import messages_to_dict

from tooldrift import REPO_ROOT
from tooldrift.agent import make_llm, run_episode
from tooldrift.runner import run_many
from tooldrift.tasks import Task, build_tasks
from tooldrift.tools import Level, load_drift_levels
from tooldrift.world import generate_world

SEEDS = (1, 2)
CONDITIONS = ("A", "M", "W")
PLACEBO = (Level.PN, Level.PE)
CHUNK = 256


def levels_for(task: Task) -> list[Level]:
    """The levels a test task runs at: its own level only (fixed templates, placebo), else v1 and its level."""
    if task.level == Level.V1 or task.level in PLACEBO:
        return [task.level]
    return [Level.V1, task.level]


def main(workers: int) -> None:
    """Runs every missing (seed, condition, task, level) episode in chunks, appending as it goes."""
    world = generate_world(seed=7)
    test = build_tasks(world, seed=11).test
    stores = {
        s: json.loads((REPO_ROOT / f"results/stores/seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS
    }  # fmt: skip
    quirk_tool = {q: spec["tool"] for q, spec in load_drift_levels()["quirks"].items()}
    out = REPO_ROOT / "results" / "core"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "episodes.jsonl"
    done: set[tuple[int, str, str, str]] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["seed"], r["condition"], r["task_id"], r["level"]))
    base, w = make_llm(), make_llm("w")
    todo = [
        (seed, cond, task, level)
        for seed in SEEDS
        for cond in CONDITIONS
        for task in test
        for level in levels_for(task)
        if (seed, cond, task.task_id, str(level)) not in done
    ]
    print(f"{len(done)} done, {len(todo)} to run with {workers} workers", flush=True)

    def job(seed: int, cond: str, task: Task, level: Level) -> partial:  # type: ignore[type-arg]
        lessons = [s["text"] for s in stores[seed]] if cond == "M" else None
        present = None
        if cond == "M" and task.quirk is not None:
            present = any(quirk_tool[task.quirk] in s["tools"] for s in stores[seed])
        return partial(run_episode, w if cond == "W" else base, world, task, level, run_id="core", condition=cond,
                       seed=seed, lessons=lessons, lesson_present=present)  # fmt: skip

    started, outcomes = time.time(), Counter[str]()
    for start in range(0, len(todo), CHUNK):
        chunk = todo[start : start + CHUNK]
        results = run_many([job(*key) for key in chunk], workers=workers)
        with path.open("a", encoding="utf-8") as f:
            for result in results:
                outcomes[result.record["outcome_class"]] += 1
                f.write(json.dumps({**result.record, "trajectory": messages_to_dict(result.messages)}) + "\n")
        n = start + len(chunk)
        rate = n / (time.time() - started) * 3600
        print(f"{n}/{len(todo)} ({rate:,.0f}/h, ~{(len(todo) - n) / rate * 60:.0f} min left) {dict(outcomes)}",
              flush=True)  # fmt: skip


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
