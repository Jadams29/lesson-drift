# scripts/diag_lessons.py
"""Diagnostic (not pre-registered): does the served model follow CORRECT hand-written lessons?

Runs the 30 held-out training tasks of gate P2 at v1 under three variants:
  none          no lessons (A)
  system        lessons in the system prompt (the current M design)
  tool_results  each tool's lessons appended to that tool's result (lessons next to the decision)
  tool_docs     each tool's lessons appended to that tool's description ("Learned from your experience: ...")
  both          system + tool_docs
Usage: uv run python scripts/diag_lessons.py <tag> [variant,variant,...]    e.g. tag = 4b or 8b
Writes results/diag_lessons_<tag>/<variant>.jsonl and prints success per template.
"""

from __future__ import annotations

import copy
import json
import sys
from collections import defaultdict
from typing import Any

import tooldrift.tools as tools_module
from tooldrift import REPO_ROOT
from tooldrift.agent import make_llm, run_episode
from tooldrift.tasks import TEMPLATES, build_tasks
from tooldrift.tools import Level
from tooldrift.world import generate_world

LESSONS = [
    "get_document shows dates as DD/MM/YYYY (day first), not month first.",
    "list_revisions returns revisions newest first; the current (latest) revision is the first item.",
    "get_supplier's lead_time is in weeks; multiply it by 7 to get days.",
    "get_assembly quantities are already totals for one top-level assembly; do not multiply a sub-assembly's part "
    "quantities by the sub-assembly's quantity.",
    "get_part needs IDs in the form P-0042; convert a short reference like p42 to P-0042 before calling it.",
]
BY_TOOL = {
    name: [f"L{i}. {text}" for i, text in enumerate(LESSONS, start=1) if text.startswith(name)]
    for name in ("get_document", "list_revisions", "get_supplier", "get_assembly", "get_part")
}
ORIGINAL_CALL = tools_module.ToolEnv.call
ORIGINAL_SCHEMAS = tools_module.ToolEnv.schemas


def call_with_lessons(self: tools_module.ToolEnv, name: str, args: dict[str, Any]) -> str:
    """ToolEnv.call, plus the tool's lessons after its result."""
    result = ORIGINAL_CALL(self, name, args)
    return f"{result}\n\nYour lessons about {name}: {' '.join(BY_TOOL[name])}" if BY_TOOL.get(name) else result


def schemas_with_lessons(self: tools_module.ToolEnv) -> list[dict[str, Any]]:
    """ToolEnv.schemas, with each tool's lessons appended to its description."""
    out = copy.deepcopy(ORIGINAL_SCHEMAS(self))
    for schema in out:
        fn = schema["function"]
        if BY_TOOL.get(fn["name"]):
            fn["description"] += " Learned from your experience: " + " ".join(BY_TOOL[fn["name"]])
    return out


def main(tag: str) -> None:
    """Runs the three variants and prints a table."""
    world = generate_world(seed=7)
    rest = build_tasks(world, seed=11).train[60:]
    held = [t for tpl in TEMPLATES for t in [x for x in rest if x.template == tpl][:5]]
    out = REPO_ROOT / "results" / f"diag_lessons_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    llm = make_llm()
    variants = sys.argv[2].split(",") if len(sys.argv) > 2 else ["none", "system", "tool_results", "tool_docs"]
    for variant in variants:
        tools_module.ToolEnv.call = call_with_lessons if variant == "tool_results" else ORIGINAL_CALL  # type: ignore[method-assign]
        tools_module.ToolEnv.schemas = schemas_with_lessons if variant in ("tool_docs", "both") else ORIGINAL_SCHEMAS  # type: ignore[method-assign]
        wins: dict[str, list[bool]] = defaultdict(list)
        with (out / f"{variant}.jsonl").open("w", encoding="utf-8") as f:
            for task in held:
                rec = run_episode(llm, world, task, Level.V1, run_id=f"diag_{tag}", condition=variant, seed=1,
                                  lessons=LESSONS if variant in ("system", "both") else None).record  # fmt: skip
                wins[task.template].append(rec["success"])
                f.write(json.dumps(rec) + "\n")
        cells = " ".join(f"{tpl[2:]}={sum(wins[tpl])}/5" for tpl in TEMPLATES)
        print(f"{variant:13} {cells} | total {sum(sum(v) for v in wins.values())}/30", flush=True)
    tools_module.ToolEnv.call = ORIGINAL_CALL  # type: ignore[method-assign]
    tools_module.ToolEnv.schemas = ORIGINAL_SCHEMAS  # type: ignore[method-assign]


if __name__ == "__main__":
    main(sys.argv[1])
