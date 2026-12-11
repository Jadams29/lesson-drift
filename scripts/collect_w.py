# scripts/collect_w.py
"""Collects W's fine-tuning data (PLAN.md §4 "W"): M with seed 1's store on every v1 training task x 3 samples;
successes become examples with the lessons removed from the prompt and the nudge turn folded away
(without_nudge).

Usage: uv run python scripts/collect_w.py [workers]
Reads results/stores/seed1.json. Appends to results/w_data/episodes.jsonl (every record, for resuming and stats) and
results/w_data/examples.jsonl (one training example per kept success: OpenAI-format messages + lesson-free tools).
Resumable: (task, sample) pairs already in episodes.jsonl are skipped.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from functools import partial
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, convert_to_openai_messages

from tooldrift import REPO_ROOT
from tooldrift.agent import EpisodeResult, make_llm, run_episode
from tooldrift.runner import run_many
from tooldrift.tasks import build_tasks
from tooldrift.tools import EpisodeConfig, Level, ToolEnv
from tooldrift.world import generate_world

SAMPLES = 3
SEED = 1
CHUNK = 256
WORLD_SEED, TASK_SEED = 7, 11


def without_nudge(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Folds the nudge away: [..., AI text, nudge, AI submit call, ...] -> [..., AI text + submit call, ...].

    The agent usually states its answer in text first and submits on the forced turn after the nudge; the example keeps
    its words and its submit call as one assistant turn, so W learns to submit directly.
    """
    i = next((j for j, m in enumerate(messages) if j > 1 and isinstance(m, HumanMessage)), None)
    if i is None:
        return messages
    text, submit = messages[i - 1], messages[i + 1]
    assert isinstance(text, AIMessage) and isinstance(submit, AIMessage) and submit.tool_calls
    merged = AIMessage(content=f"{text.content}\n{submit.content}".strip(), tool_calls=submit.tool_calls)
    return [*messages[: i - 1], merged, *messages[i + 2 :]]


def keep(result: EpisodeResult, messages: list[BaseMessage]) -> str:
    """Whether an episode is a training example: 'kept', 'failed' or 'mentions_lesson'."""
    if not result.record["success"]:
        return "failed"
    said = " ".join(str(m.content) for m in messages if isinstance(m, AIMessage)).lower()
    return "mentions_lesson" if "lesson" in said else "kept"  # W must not learn to cite lessons it won't see


def main(workers: int) -> None:
    """Runs the missing (task, sample) episodes in chunks, appending as it goes."""
    world = generate_world(seed=WORLD_SEED)
    tasks = build_tasks(world, seed=TASK_SEED).train
    lessons = [s["text"] for s in json.loads((REPO_ROOT / "results/stores/seed1.json").read_text(encoding="utf-8"))]
    tools = ToolEnv(world, EpisodeConfig(None, Level.V1)).schemas(None)  # what W will see: no lesson notes
    out = REPO_ROOT / "results" / "w_data"
    out.mkdir(parents=True, exist_ok=True)
    episodes_path, examples_path = out / "episodes.jsonl", out / "examples.jsonl"
    done: set[tuple[str, int]] = set()
    verdicts: Counter[str] = Counter()
    if episodes_path.exists():
        for line in episodes_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["task_id"], r["sample"]))
            verdicts[r["w_verdict"]] += 1
    todo = [(t, k) for k in range(SAMPLES) for t in tasks if (t.task_id, k) not in done]
    llm = make_llm()
    print(f"{len(lessons)} lessons; {len(done)} done, {len(todo)} to run with {workers} workers", flush=True)
    started = time.time()
    for start in range(0, len(todo), CHUNK):
        chunk = todo[start : start + CHUNK]
        jobs = [partial(run_episode, llm, world, t, Level.V1, run_id="w_data", condition=f"M-w{k}", seed=SEED,
                        lessons=lessons) for t, k in chunk]  # fmt: skip
        with episodes_path.open("a", encoding="utf-8") as ep, examples_path.open("a", encoding="utf-8") as ex:
            for (task, k), result in zip(chunk, run_many(jobs, workers=workers), strict=True):
                messages = without_nudge(result.messages)
                verdict = keep(result, messages)
                verdicts[verdict] += 1
                ep.write(json.dumps({**result.record, "sample": k, "w_verdict": verdict}) + "\n")
                if verdict == "kept":
                    example: dict[str, Any] = {
                        "task_id": task.task_id,
                        "template": task.template,
                        "sample": k,
                        "tools": tools,
                        "messages": convert_to_openai_messages(messages),
                    }
                    ex.write(json.dumps(example) + "\n")  # fmt: skip
        n = start + len(chunk)
        rate = n / (time.time() - started) * 3600
        print(f"{n}/{len(todo)} ({rate:,.0f}/h, ~{(len(todo) - n) / rate * 60:.0f} min left) {dict(verdicts)}",
              flush=True)  # fmt: skip


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
