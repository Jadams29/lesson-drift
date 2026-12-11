# scripts/gate_p2w.py
"""Gate P2-W (PLAN.md §6): A, M (seed 1's store) and W (the trained adapter, served as LoRA "w") at v1 on the 240
training tasks held out of W's training data. Pass: W succeeds on >= 10 points more of the quirk tasks than A.

Usage: uv run python scripts/gate_p2w.py   (vLLM must serve the base plus `--lora-modules w=<adapter dir>`)
Writes results/gate_p2w/episodes.jsonl.
"""

from __future__ import annotations

import json
from collections import defaultdict
from functools import partial

from tooldrift import REPO_ROOT
from tooldrift.agent import make_llm, run_episode
from tooldrift.runner import run_many
from tooldrift.tasks import TEMPLATES, build_tasks
from tooldrift.tools import Level
from tooldrift.world import generate_world

SEED = 1
CONDITIONS = ("A", "M", "W")


def main() -> None:
    """Runs the three conditions on the held-out tasks and prints success per template and the gate verdict."""
    world = generate_world(seed=7)
    held_ids = set(json.loads((REPO_ROOT / "results/w_data/p2w_heldout_tasks.json").read_text()))
    tasks = [t for t in build_tasks(world, seed=11).train if t.task_id in held_ids]
    lessons = [s["text"] for s in json.loads((REPO_ROOT / "results/stores/seed1.json").read_text(encoding="utf-8"))]
    base, w = make_llm(), make_llm("w")
    jobs = [
        partial(run_episode, w if cond == "W" else base, world, task, Level.V1, run_id="gate_p2w", condition=cond,
                seed=SEED, lessons=lessons if cond == "M" else None)
        for task in tasks
        for cond in CONDITIONS
    ]  # fmt: skip
    wins: dict[tuple[str, str], list[bool]] = defaultdict(list)
    out = REPO_ROOT / "results" / "gate_p2w"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for result in run_many(jobs):
            r = result.record
            wins[(r["template"], r["condition"])].append(r["success"])
            f.write(json.dumps(r) + "\n")
    print(f"{'template':9}" + "".join(f"{c:>9}" for c in CONDITIONS))
    for tpl in TEMPLATES:
        print(f"{tpl:9}" + "".join(f"{sum(wins[(tpl, c)]):>5}/{len(wins[(tpl, c)]):<3}" for c in CONDITIONS))
    quirk = [t for t in TEMPLATES if t not in ("T-find", "T-units")]
    rate = {c: sum(sum(wins[(t, c)]) for t in quirk) / sum(len(wins[(t, c)]) for t in quirk) for c in CONDITIONS}
    print("quirk tasks: " + "  ".join(f"{c} {rate[c]:.0%}" for c in CONDITIONS))
    gap = (rate["W"] - rate["A"]) * 100
    print(f"W - A = {gap:+.1f} points -> P2-W {'PASS' if gap >= 10 else 'FAIL'}")


if __name__ == "__main__":
    main()
