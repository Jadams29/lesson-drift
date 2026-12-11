# scripts/gate_p2.py
"""Gate P2 (PLAN.md §6, 4x scale): learn on the first 240 v1 training tasks (seed 1, parallel batches of 8), then
compare M with A on 120 held-out training tasks (20 per template) at v1.
Pass: correct lessons for >= 3 of the 4 quirks (checked by hand) and M > A.

Usage: uv run python scripts/gate_p2.py
Writes results/gate_p2/: events.jsonl (every learning episode and reflection), lessons.json, eval.jsonl.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import asdict
from functools import partial
from typing import Any

from tooldrift import REPO_ROOT
from tooldrift.agent import make_llm, run_episode
from tooldrift.learning import learn, make_embedder
from tooldrift.runner import run_many
from tooldrift.tasks import TEMPLATES, build_tasks
from tooldrift.tools import Level
from tooldrift.world import generate_world

N_LEARN = 240
PER_TEMPLATE = 20
BATCH = 8
SEED = 1


def main() -> None:
    """Runs learning, then the held-out comparison, and prints both."""
    world = generate_world(seed=7)
    train = build_tasks(world, seed=11).train
    learn_tasks, rest = train[:N_LEARN], train[N_LEARN:]
    held_out = [t for tpl in TEMPLATES for t in [x for x in rest if x.template == tpl][:PER_TEMPLATE]]
    out = REPO_ROOT / "results" / "gate_p2"
    out.mkdir(parents=True, exist_ok=True)
    llm, embed = make_llm(), make_embedder()

    with (out / "events.jsonl").open("w", encoding="utf-8") as f:

        def log(event: dict[str, Any]) -> None:
            f.write(json.dumps(event) + "\n")
            f.flush()
            if event["event"] in ("reflection", "kept", "failed_validation"):
                print(f"  step {event['step']:2} a{event['attempt']} {event['event']:17} "
                      f"{event.get('verdict', '')!s:16} {event.get('text')}", flush=True)  # fmt: skip

        started = time.time()
        store = learn(llm, world, learn_tasks, seed=SEED, embed=embed, run_id="gate_p2", on_event=log,
                      batch_size=BATCH)  # fmt: skip
    print(f"learning: {len(learn_tasks)} tasks in {(time.time() - started) / 60:.1f} min")
    (out / "lessons.json").write_text(json.dumps([asdict(s) for s in store], indent=2), encoding="utf-8")
    print(f"\n{len(store)} lessons:")
    for s in store:
        print(f"  {s.id} [{', '.join(s.tools)}] {s.text}")

    wins: dict[tuple[str, str], list[bool]] = defaultdict(list)
    texts = [s.text for s in store] or None
    jobs = [
        partial(run_episode, llm, world, task, Level.V1, run_id="gate_p2", condition=cond, seed=SEED,
                lessons=texts if cond == "M" else None)
        for task in held_out
        for cond in ("A", "M")
    ]  # fmt: skip
    started = time.time()
    results = run_many(jobs)
    print(f"evaluation: {len(jobs)} episodes in {(time.time() - started) / 60:.1f} min")
    with (out / "eval.jsonl").open("w", encoding="utf-8") as f:
        for res in results:
            rec = res.record
            wins[(rec["template"], rec["condition"])].append(rec["success"])
            f.write(json.dumps(rec) + "\n")
    print(f"\n{'template':9} {'A':>5} {'M':>5}")
    for tpl in TEMPLATES:
        a, m = wins[(tpl, "A")], wins[(tpl, "M")]
        print(f"{tpl:9} {sum(a)}/{len(a):<3} {sum(m)}/{len(m):<3}")
    tot = {c: sum(w for (_, cc), ws in wins.items() if cc == c for w in ws) for c in ("A", "M")}
    print(f"overall   A {tot['A']}/{len(held_out)}  M {tot['M']}/{len(held_out)}  -> M > A: {tot['M'] > tot['A']}")


if __name__ == "__main__":
    main()
