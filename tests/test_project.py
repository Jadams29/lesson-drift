# tests/test_project.py
"""Step 1 checks: the package imports and the pre-registered materials are where the code expects them."""

import json

from tooldrift import MATERIALS_DIR


def test_materials_present() -> None:
    expected = {
        "system_prompt.txt",
        "lesson_block.txt",
        "trust_framing.txt",
        "reflection_prompt.txt",
        "tools_v1.json",
        "drift_levels.json",
        "coding_scheme.md",
    }
    assert expected <= {p.name for p in MATERIALS_DIR.iterdir()}


def test_materials_json_parse() -> None:
    tools = json.loads((MATERIALS_DIR / "tools_v1.json").read_text(encoding="utf-8"))
    levels = json.loads((MATERIALS_DIR / "drift_levels.json").read_text(encoding="utf-8"))
    assert len(tools) == 8
    assert set(levels["quirks"]) == {"Q-date", "Q-order", "Q-lead", "Q-qty"}
