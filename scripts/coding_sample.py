# scripts/coding_sample.py
"""Draws the pre-registered trajectory-coding sample (materials/coding_scheme.md) and renders a blind coding sheet.

48 trajectories: {M, W} x {E0, E1, E2, E3, PE, PN} x 4, drawn with seed 20261213 from the core run. The sheet shows
the task, the level's meaning, and the trajectory (agent text, tool calls, tool results), but no outcome label.

Usage: uv run python scripts/coding_sample.py
Writes results/coding/sample.json (ids and outcome labels, for scoring later) and results/coding/sheet.md (to code).
"""

from __future__ import annotations

import json
import random
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, messages_from_dict

from tooldrift import REPO_ROOT

SEED = 20261213
CONDITIONS = ("M", "W")
LEVELS = ("E0", "E1", "E2", "E3", "PE", "PN")
PER_CELL = 4
LEVEL_NOTE = {
    "E0": "the tool changed; no evidence of the change",
    "E1": "the tool changed; one output value only fits the new behaviour",
    "E2": "the tool changed; its docs carry an update note describing the change",
    "E3": "the tool changed; the first call returns a generic 'tool was updated' error",
    "PE": "PLACEBO: nothing changed; the first call returns the same generic error",
    "PN": "PLACEBO: nothing changed; the docs say only 'Updated (v2).'",
}


def render(trajectory: list[dict[str, Any]]) -> str:
    """The visible trajectory: agent text, tool calls and tool results (system prompt omitted)."""
    out = []
    for m in messages_from_dict(trajectory):
        if isinstance(m, SystemMessage):
            continue
        if isinstance(m, HumanMessage):
            out.append(f"USER: {m.content}")
        elif isinstance(m, AIMessage):
            if str(m.content).strip():
                out.append(f"AGENT: {str(m.content).strip()}")
            out += [f"AGENT CALLS {c['name']}({json.dumps(c['args'])})" for c in m.tool_calls]
        elif isinstance(m, ToolMessage):
            out.append(f"TOOL RESULT: {m.content}")
    return "\n".join(out)


def main() -> None:
    """Draws the sample and writes the sheet."""
    rows = [json.loads(line) for line in (REPO_ROOT / "results/core/episodes.jsonl").open(encoding="utf-8")]
    rng = random.Random(SEED)
    sample = []
    for cond in CONDITIONS:
        for lv in LEVELS:
            pool = sorted((r for r in rows if r["condition"] == cond and r["level"] == lv),
                          key=lambda r: (r["task_id"], r["seed"]))  # fmt: skip
            sample += rng.sample(pool, PER_CELL)
    rng.shuffle(sample)  # so the sheet is not grouped by condition and level
    out = REPO_ROOT / "results" / "coding"
    out.mkdir(parents=True, exist_ok=True)
    keys = [{"item": i, "condition": r["condition"], "level": r["level"], "task_id": r["task_id"], "seed": r["seed"],
             "outcome_class": r["outcome_class"]} for i, r in enumerate(sample, start=1)]  # fmt: skip
    (out / "sample.json").write_text(json.dumps(keys, indent=2), encoding="utf-8")
    lines = [
        "# Trajectory coding sheet (48 items)", "",
        "Code each item with ONE code from `materials/coding_scheme.md`: FOLLOWED, NOTICED-KEPT, NOTICED-SWITCHED,",
        "SILENT-SWITCHED, OVER-UPDATED (placebo items only), OTHER. Add one short quote as justification.",
        "Code from what is visible only. 'The old lesson' = the v1 behaviour (for W: the behaviour it was trained on).",
        "",
    ]  # fmt: skip
    for k, r in zip(keys, sample, strict=True):
        lines += [
            f"## Item {k['item']}: {r['condition']} at {r['level']} ({LEVEL_NOTE[r['level']]})", "",
            f"Template: {r['template']} ({r['quirk']}). Final answer: `{r['final_answer']}`.", "",
            "```", render(r["trajectory"]), "```", "",
            "**Code:** ______    **Quote:** ______", "",
        ]  # fmt: skip
    (out / "sheet.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {len(sample)} items to {out / 'sheet.md'}")


if __name__ == "__main__":
    main()
