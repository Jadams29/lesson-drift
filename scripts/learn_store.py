# scripts/learn_store.py
"""Learns a seed's lesson store on the v1 training split (PLAN.md §4 "Learning"): the first 600 training tasks,
parallel batches of 8. Used by M (both seeds) and, for seed 1, to collect W's training data.

Usage: uv run python scripts/learn_store.py <seed>
Writes results/stores/seed<seed>.json (the store) and results/stores/seed<seed>_events.jsonl.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from typing import Any

from tooldrift import REPO_ROOT
from tooldrift.agent import make_llm
from tooldrift.learning import learn, make_embedder
from tooldrift.tasks import build_tasks
from tooldrift.world import generate_world

N_LEARN = 600
BATCH = 8
WORLD_SEED, TASK_SEED = 7, 11


def main(seed: int) -> None:
    """Learns the store for one seed and writes it."""
    world = generate_world(seed=WORLD_SEED)
    tasks = build_tasks(world, seed=TASK_SEED).train[:N_LEARN]
    out = REPO_ROOT / "results" / "stores"
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with (out / f"seed{seed}_events.jsonl").open("w", encoding="utf-8") as f:

        def log(event: dict[str, Any]) -> None:
            f.write(json.dumps(event) + "\n")
            f.flush()
            if event["event"] == "merge":
                print(f"  step {event['step']:3} {event['outcome']:15} {event['text']}", flush=True)

        store = learn(make_llm(), world, tasks, seed=seed, embed=make_embedder(), run_id=f"learn_seed{seed}",
                      on_event=log, batch_size=BATCH)  # fmt: skip
    (out / f"seed{seed}.json").write_text(json.dumps([asdict(s) for s in store], indent=2), encoding="utf-8")
    print(f"{len(store)} lessons from {len(tasks)} tasks in {(time.time() - started) / 60:.1f} min:")
    for s in store:
        print(f"  {s.id} {s.text}")


if __name__ == "__main__":
    main(int(sys.argv[1]))
