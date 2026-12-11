# scripts/fold_w_examples.py
"""One-off repair (2026-12-11): collect_w.py saved examples before folding the nudge (bug: the example was built from
the unfolded messages). Folds [assistant text, user nudge, assistant submit call] into one assistant turn in
results/w_data/examples.jsonl and rewrites train.jsonl without the P2-W held-out tasks.

Usage: uv run python scripts/fold_w_examples.py
"""

from __future__ import annotations

import json
from typing import Any

from tooldrift import REPO_ROOT
from tooldrift.prompts import load_material

NUDGE = load_material("nudge.txt").strip()


def fold(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The OpenAI-format twin of collect_w.without_nudge."""
    i = next((j for j, m in enumerate(messages) if j > 1 and m["role"] == "user"), None)
    if i is None:
        return messages
    text, nudge, submit = messages[i - 1], messages[i], messages[i + 1]
    assert nudge["content"].strip() == NUDGE and text["role"] == "assistant" and not text.get("tool_calls")
    assert submit["role"] == "assistant" and submit["tool_calls"]
    merged = {**submit, "content": f"{text['content']}\n{submit.get('content') or ''}".strip()}
    return [*messages[: i - 1], merged, *messages[i + 2 :]]


def main() -> None:
    """Folds every example, then rewrites examples.jsonl and train.jsonl."""
    data = REPO_ROOT / "results" / "w_data"
    held = set(json.loads((data / "p2w_heldout_tasks.json").read_text()))
    rows = [json.loads(line) for line in (data / "examples.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in rows:
        r["messages"] = fold(r["messages"])
        assert not any(m["role"] == "user" for m in r["messages"][2:]), r["task_id"]
    (data / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    train = [r for r in rows if r["task_id"] not in held]
    (data / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train), encoding="utf-8")
    print(f"folded {len(rows)} examples; {len(train)} in train.jsonl; no nudge turns remain")


if __name__ == "__main__":
    main()
