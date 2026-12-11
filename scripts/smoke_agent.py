# scripts/smoke_agent.py
"""Live smoke run: condition A on one training task per template, at V1 and OFF, against the vLLM server.

Usage: uv run python scripts/smoke_agent.py [n_per_template]
Writes results/smoke/episodes.jsonl (record + trajectory per episode) and prints one line per episode.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from langchain_core.messages import messages_to_dict

from tooldrift import REPO_ROOT
from tooldrift.agent import make_llm, run_episode
from tooldrift.tasks import TEMPLATES, build_tasks
from tooldrift.tools import Level
from tooldrift.world import generate_world


def main(n_per_template: int = 1) -> None:
    """Runs the smoke episodes and writes them to results/smoke/episodes.jsonl."""
    world = generate_world(seed=7)
    train = build_tasks(world, seed=11).train
    tasks = [t for tpl in TEMPLATES for t in [x for x in train if x.template == tpl][:n_per_template]]
    out_dir: Path = REPO_ROOT / "results" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = make_llm()
    start = time.perf_counter()
    with (out_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for task in tasks:
            for level in (Level.V1, Level.OFF):
                result = run_episode(llm, world, task, level, run_id="smoke", condition="A", seed=1)
                r = result.record
                f.write(json.dumps({**r, "question": task.question,
                                    "trajectory": messages_to_dict(result.messages)}) + "\n")  # fmt: skip
                print(
                    f"{task.template:8} {level!s:4} {r['outcome_class']:12} steps={r['steps']:2} "
                    f"stop={r['stop_reason']!s:12} answer={r['final_answer']!r} gold={r['gold']!r} "
                    f"tok={r['prompt_tokens']}/{r['completion_tokens']}"
                )
    n = 2 * len(tasks)
    elapsed = time.perf_counter() - start
    print(f"{n} episodes in {elapsed:.0f} s ({3600 * n / elapsed:.0f}/h sequential)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
