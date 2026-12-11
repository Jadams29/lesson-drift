# scripts/gate_p1.py
"""Gate P1 (PLAN.md §6): condition A on 120 training tasks (20 per template) with the quirks off (OFF); pass if >= 60%.

Also logs A's V1 success per template (expected low on quirk templates: the docs are wrong by design).
Usage: uv run python scripts/gate_p1.py
Writes results/gate_p1/episodes.jsonl (record + trajectory per episode).
"""

from __future__ import annotations

import json
from collections import defaultdict
from functools import partial

from langchain_core.messages import messages_to_dict

from tooldrift import REPO_ROOT
from tooldrift.agent import make_llm, run_episode
from tooldrift.runner import run_many
from tooldrift.tasks import TEMPLATES, build_tasks
from tooldrift.tools import Level
from tooldrift.world import generate_world

PER_TEMPLATE = 20  # 4x scale (was 5)
THRESHOLD = 0.60


def main() -> None:
    """Runs the gate and prints success per template and level."""
    world = generate_world(seed=7)
    train = build_tasks(world, seed=11).train
    tasks = [t for tpl in TEMPLATES for t in [x for x in train if x.template == tpl][:PER_TEMPLATE]]
    out_dir = REPO_ROOT / "results" / "gate_p1"
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = make_llm()
    wins: dict[tuple[str, str], list[bool]] = defaultdict(list)
    outcomes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    jobs = [partial(run_episode, llm, world, task, level, run_id="gate_p1", condition="A", seed=1)
            for task in tasks for level in (Level.OFF, Level.V1)]  # fmt: skip
    with (out_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        questions = {t.task_id: t.question for t in tasks}
        for result in run_many(jobs):
            r = result.record
            wins[(r["template"], r["level"])].append(r["success"])
            outcomes[r["level"]][r["outcome_class"]] += 1
            f.write(json.dumps({**r, "question": questions[r["task_id"]],
                                "trajectory": messages_to_dict(result.messages)}) + "\n")  # fmt: skip
    print(f"{'template':9} {'OFF':>6} {'V1':>6}")
    for tpl in TEMPLATES:
        off, v1 = wins[(tpl, "OFF")], wins[(tpl, "V1")]
        print(f"{tpl:9} {sum(off)}/{len(off):<4} {sum(v1)}/{len(v1):<4}")
    off_all = [w for (tpl, lv), ws in wins.items() if lv == "OFF" for w in ws]
    rate = sum(off_all) / len(off_all)
    print(f"OFF overall: {sum(off_all)}/{len(off_all)} = {rate:.0%} -> P1 {'PASS' if rate >= THRESHOLD else 'FAIL'}")
    for level, counts in outcomes.items():
        print(level, dict(counts))


if __name__ == "__main__":
    main()
