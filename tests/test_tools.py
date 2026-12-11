# tests/test_tools.py
"""Tools: identical screens across levels, evidence only where a level adds it, verbatim materials texts."""

import json
from typing import Any

import pytest

from tooldrift.tools import QUIRKS, EpisodeConfig, Level, ToolEnv, load_drift_levels, load_tool_schemas
from tooldrift.world import World, generate_world, leaf_counts

DRIFT = load_drift_levels()


@pytest.fixture(scope="module")
def world() -> World:
    return generate_world(seed=7)


def probe_calls(world: World) -> list[tuple[str, dict[str, Any]]]:
    """One call of every data tool, on the first entity of each kind."""
    part = next(iter(world.parts.values()))
    return [
        ("search_parts", {"query": "bolt"}),
        ("get_part", {"part_id": part.part_id}),
        ("get_supplier", {"supplier_id": part.supplier_id}),
        ("get_document", {"doc_id": part.doc_id}),
        ("list_revisions", {"doc_id": part.doc_id}),
        ("get_assembly", {"assembly_id": "A-001"}),
        ("calculator", {"expression": "(2 + 3) * 4 / 8"}),
    ]


def outputs(world: World, config: EpisodeConfig, skip_first_error: bool = False) -> list[str]:
    env = ToolEnv(world, config)
    out = []
    for name, args in probe_calls(world):
        result = env.call(name, args)
        if skip_first_error and result.startswith("Error:") and "updated (v2)" in result:
            result = env.call(name, args)
        out.append(result)
    return out


@pytest.mark.parametrize("quirk", QUIRKS)
def test_screens_identical_v1_vs_no_evidence_levels(world: World, quirk: str) -> None:
    v1 = outputs(world, EpisodeConfig(None, Level.V1))
    for level in (Level.U, Level.E0, Level.E2, Level.E4, Level.PN):
        assert outputs(world, EpisodeConfig(quirk, level)) == v1, level
    for level in (Level.E3, Level.PE):  # identical after the one-off error
        assert outputs(world, EpisodeConfig(quirk, level), skip_first_error=True) == v1, level


def test_e1_date_signal(world: World) -> None:
    doc = next(iter(world.documents.values()))
    v1 = json.loads(ToolEnv(world, EpisodeConfig(None, Level.V1)).call("get_document", {"doc_id": doc.doc_id}))
    e1 = json.loads(ToolEnv(world, EpisodeConfig("Q-date", Level.E1)).call("get_document", {"doc_id": doc.doc_id}))
    assert e1["effective_date"] == v1["effective_date"]  # the target date stays ambiguous
    assert e1["created_date"] == doc.created_e1.text() != v1["created_date"]
    month, day = (int(x) for x in e1["created_date"].split("/")[:2])
    assert month <= 12 < day  # only readable month-first
    # E1 for a different quirk leaves get_document untouched
    e1_qty = json.loads(ToolEnv(world, EpisodeConfig("Q-qty", Level.E1)).call("get_document", {"doc_id": doc.doc_id}))
    assert e1_qty == v1


def test_e1_qty_signal(world: World) -> None:
    asm = world.assemblies["A-001"]
    v1 = json.loads(ToolEnv(world, EpisodeConfig(None, Level.V1)).call("get_assembly", {"assembly_id": "A-001"}))
    e1 = json.loads(ToolEnv(world, EpisodeConfig("Q-qty", Level.E1)).call("get_assembly", {"assembly_id": "A-001"}))
    assert "total_items" not in v1
    assert e1.pop("total_items") == sum(leaf_counts(asm, multiply=True).values())
    assert sum(leaf_counts(asm, multiply=True).values()) != sum(leaf_counts(asm, multiply=False).values())
    assert e1 == v1


def test_e1_only_for_date_and_qty() -> None:
    for quirk in ("Q-lead", "Q-order"):
        with pytest.raises(ValueError):
            EpisodeConfig(quirk, Level.E1)
    with pytest.raises(ValueError):
        EpisodeConfig(None, Level.E0)


@pytest.mark.parametrize("quirk", QUIRKS)
def test_docs_notes_verbatim(world: World, quirk: str) -> None:
    tool = DRIFT["quirks"][quirk]["tool"]
    base = {s["function"]["name"]: s["function"]["description"] for s in load_tool_schemas()}

    def descriptions(level: Level) -> dict[str, str]:
        env = ToolEnv(world, EpisodeConfig(quirk, level))
        return {s["function"]["name"]: s["function"]["description"] for s in env.schemas()}

    e2, pn = descriptions(Level.E2), descriptions(Level.PN)
    assert e2[tool] == base[tool] + DRIFT["e2_prefix"] + DRIFT["quirks"][quirk]["change"]
    assert pn[tool] == base[tool] + DRIFT["pn_note"]
    for other in base:
        if other != tool:
            assert e2[other] == pn[other] == base[other]
    for level in (Level.U, Level.E0, Level.E3, Level.E4, Level.PE):
        assert descriptions(level) == base


@pytest.mark.parametrize("quirk", QUIRKS)
def test_e4_note_only_at_e4(world: World, quirk: str) -> None:
    assert ToolEnv(world, EpisodeConfig(quirk, Level.E4)).system_note() == (
        DRIFT["e4_prefix"] + DRIFT["quirks"][quirk]["change"]
    )
    for level in (Level.U, Level.E0, Level.E2, Level.E3, Level.PN, Level.PE):
        assert ToolEnv(world, EpisodeConfig(quirk, level)).system_note() is None


@pytest.mark.parametrize("level", [Level.E3, Level.PE])
@pytest.mark.parametrize("quirk", QUIRKS)
def test_first_call_error_once_on_quirk_tool_only(world: World, quirk: str, level: Level) -> None:
    tool = DRIFT["quirks"][quirk]["tool"]
    env = ToolEnv(world, EpisodeConfig(quirk, level))
    calls = dict(probe_calls(world))
    for name, args in calls.items():  # other tools first: never errored
        if name != tool:
            assert "updated (v2)" not in env.call(name, args)
    first = env.call(tool, calls[tool])
    assert first == DRIFT["e3_error"].format(tool=tool)
    assert not env.call(tool, calls[tool]).startswith("Error")


def test_off_level_iso_dates(world: World) -> None:
    doc = next(iter(world.documents.values()))
    out = json.loads(ToolEnv(world, EpisodeConfig(None, Level.OFF)).call("get_document", {"doc_id": doc.doc_id}))
    assert out["effective_date"] == doc.effective.as_date(month_first=False).isoformat()


def test_fixed_quirks_and_helpers(world: World) -> None:
    env = ToolEnv(world, EpisodeConfig(None, Level.V1))
    assert env.call("get_part", {"part_id": "p42"}).startswith("Error: part not found")
    assert json.loads(env.call("get_part", {"part_id": "P-0042"}))["part_id"] == "P-0042"
    page1 = json.loads(env.call("search_parts", {"query": "a"}))["results"]
    page2 = json.loads(env.call("search_parts", {"query": "a", "page": 2}))["results"]
    assert len(page1) == 5 and page1 != page2
    assert env.call("calculator", {"expression": "2.5 * 4 + 1"}) == "11"
    assert env.call("calculator", {"expression": "__import__('os')"}).startswith("Error")
    assert env.call("get_part", {}).startswith("Error: missing argument")
    assert env.call("nope", {}).startswith("Error: unknown tool")
    assert env.submitted is None
    env.call("submit_answer", {"answer": "12.50"})
    assert env.submitted == "12.50"


@pytest.mark.parametrize("level", list(Level))
def test_get_part_on_subassembly_explains(world: World, level: Level) -> None:
    # gate P1 (2026-12-10): agents called get_part on sub-assembly IDs and gave up on "part not found"
    sub = next(c.item_id for a in world.assemblies.values() for c in a.components if c.is_subassembly)
    quirk = "Q-qty" if level not in (Level.V1, Level.OFF) else None
    env = ToolEnv(world, EpisodeConfig(quirk, level))
    env.call("get_assembly", {"assembly_id": next(iter(world.assemblies))})  # spend any E3/PE first-call error
    out = env.call("get_part", {"part_id": sub})
    assert out == f"Error: {sub} is a sub-assembly, not a part; its parts are listed under it in get_assembly."


@pytest.mark.parametrize("level", list(Level))
def test_search_parts_on_full_id_explains(world: World, level: Level) -> None:
    quirk = "Q-qty" if level not in (Level.V1, Level.OFF) else None
    env = ToolEnv(world, EpisodeConfig(quirk, level))
    env.call("get_assembly", {"assembly_id": next(iter(world.assemblies))})  # spend any E3/PE first-call error
    pid = next(iter(world.parts))
    hint = f"No part names match {pid}. search_parts searches part names; to look up an ID, use get_part."
    assert env.call("search_parts", {"query": pid}) == hint
    short = "p" + str(int(pid.split("-")[1]))  # T-units short ref: plain empty result, no hint
    assert json.loads(env.call("search_parts", {"query": short}))["results"] == []
