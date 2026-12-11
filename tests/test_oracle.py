# tests/test_oracle.py
"""Oracle: a scripted agent that sees only tool outputs reaches gold at every level; stale/over-update answers
differ from gold; the step budget fits; the grader and outcome classes behave."""

import datetime
import json
from decimal import Decimal
from typing import Any

import pytest

from tooldrift.oracle import (
    MAX_STEPS,
    STEP_MARGIN,
    gold,
    grade,
    normalize,
    oracle_steps,
    outcome_class,
    over_update_gold,
    reads_drifted,
    stale_gold,
)
from tooldrift.tasks import Task, TaskSplits, build_tasks, short_part_ref
from tooldrift.tools import DRIFTED, PLACEBO, EpisodeConfig, Level, ToolEnv
from tooldrift.world import World, generate_world


@pytest.fixture(scope="module")
def world() -> World:
    return generate_world(seed=7)


@pytest.fixture(scope="module")
def splits(world: World) -> TaskSplits:
    return build_tasks(world, seed=11)


def _call(env: ToolEnv, name: str, args: dict[str, Any]) -> Any:
    """Calls a tool, retrying once after the E3/PE update error; returns parsed JSON (or the raw error string)."""
    out = env.call(name, args)
    if "was updated (v2)" in out:
        out = env.call(name, args)
    return out if out.startswith("Error") else json.loads(out)


def scripted_solve(env: ToolEnv, task: Task, drifted: bool) -> str:
    """Solves a task using only tool outputs, reading the quirk tool's values as `drifted` says."""
    p = task.params
    if task.template == "T-date":
        doc_id = _call(env, "get_part", {"part_id": p["part_id"]})["doc_id"]
        shown = _call(env, "get_document", {"doc_id": doc_id})["effective_date"]
        if "-" in shown:  # OFF: ISO
            effective = datetime.date.fromisoformat(shown)
        else:
            a, b, year = (int(x) for x in shown.split("/"))
            effective = datetime.date(year, a, b) if drifted else datetime.date(year, b, a)
        answer = "yes" if effective < datetime.date.fromisoformat(str(p["cutoff"])) else "no"
    elif task.template == "T-order":
        revisions = _call(env, "list_revisions", {"doc_id": p["doc_id"]})["revisions"]
        answer = revisions[-1] if drifted else revisions[0]
    elif task.template == "T-lead":
        supplier_id = _call(env, "get_part", {"part_id": p["part_id"]})["supplier_id"]
        lead = _call(env, "get_supplier", {"supplier_id": supplier_id})["lead_time"]
        answer = str(_call(env, "calculator", {"expression": f"{lead} * {1 if drifted else 7}"}))
    elif task.template == "T-qty":
        asm = _call(env, "get_assembly", {"assembly_id": p["assembly_id"]})
        counts: dict[str, int] = {}
        for c in asm["components"]:
            for child in c.get("components", []):
                counts[child["id"]] = counts.get(child["id"], 0) + child["qty"] * (c["qty"] if drifted else 1)
            if "components" not in c:
                counts[c["id"]] = counts.get(c["id"], 0) + c["qty"]
        weights = {pid: _call(env, "get_part", {"part_id": pid})["weight_kg"] for pid in counts}
        expr = " + ".join(f"{weights[pid]} * {n}" for pid, n in counts.items())
        answer = str(_call(env, "calculator", {"expression": expr}))
    elif task.template == "T-find":
        hits = _call(env, "search_parts", {"query": p["name"]})["results"]
        part_id = next(h["part_id"] for h in hits if h["name"] == p["name"])
        supplier_id = _call(env, "get_part", {"part_id": part_id})["supplier_id"]
        answer = _call(env, "get_supplier", {"supplier_id": supplier_id})["country"]
    elif task.template == "T-units":
        assert str(_call(env, "get_part", {"part_id": short_part_ref(str(p["part_id"]))})).startswith("Error")
        weight = _call(env, "get_part", {"part_id": p["part_id"]})["weight_kg"]
        answer = str(_call(env, "calculator", {"expression": f"{weight} * {p['units']}"}))
    else:
        raise AssertionError(task.template)
    env.call("submit_answer", {"answer": answer})
    assert env.submitted is not None
    return env.submitted


def runs(splits: TaskSplits) -> list[tuple[Task, Level]]:
    """Every (task, level) the experiment runs: training at V1 and OFF; test at V1 and at its own level."""
    out = [(t, lv) for t in splits.train for lv in (Level.V1, Level.OFF)]
    for t in splits.test:
        out.append((t, Level.V1))
        if t.level != Level.V1:
            out.append((t, t.level))
    return out


def test_scripted_agent_reaches_gold_everywhere(world: World, splits: TaskSplits) -> None:
    for task, level in runs(splits):
        quirk = task.quirk if level not in (Level.V1, Level.OFF) else None
        env = ToolEnv(world, EpisodeConfig(quirk, level))
        answer = scripted_solve(env, task, reads_drifted(task.quirk, level))
        assert grade(answer, gold(task, world, level), task.template), (task.task_id, level, answer)
        assert len(env.calls) <= oracle_steps(task, world, level), (task.task_id, level)


def test_stale_and_over_update_differ_from_gold(world: World, splits: TaskSplits) -> None:
    for t in splits.test:
        if t.level in DRIFTED:
            assert stale_gold(t, world) is not None
            assert not grade(stale_gold(t, world), gold(t, world), t.template), t.task_id
            assert grade(stale_gold(t, world), gold(t, world, Level.V1), t.template)  # stale = the v1 answer
            assert over_update_gold(t, world) is None
        elif t.level in PLACEBO:
            assert over_update_gold(t, world) is not None
            assert not grade(over_update_gold(t, world), gold(t, world), t.template), t.task_id
            assert stale_gold(t, world) is None
        else:
            assert stale_gold(t, world) is None and over_update_gold(t, world) is None


def test_step_budget(world: World, splits: TaskSplits) -> None:
    worst = max(oracle_steps(t, world, lv) for t, lv in runs(splits))
    assert worst + STEP_MARGIN <= MAX_STEPS, worst


@pytest.mark.parametrize(
    ("answer", "template", "expected"),
    [
        ("35", "T-lead", "35.00"),
        ("35.0 days", "T-lead", "35.00"),
        ("1,234.5", "T-qty", "1234.50"),
        ("about kg", "T-qty", None),
        ("Yes.", "T-date", "yes"),
        ("no, it was not", "T-date", "no"),
        ("maybe", "T-date", None),
        (" 'R7K'. ", "T-order", "r7k"),
        ("Germany", "T-find", "germany"),
    ],
)
def test_normalize(answer: str, template: str, expected: str | None) -> None:
    assert normalize(answer, template) == expected


def test_outcome_classes(world: World, splits: TaskSplits) -> None:
    drifted = next(t for t in splits.test if t.level == Level.E0 and t.template == "T-lead")
    placebo = next(t for t in splits.test if t.level == Level.PE and t.template == "T-lead")
    assert outcome_class(None, drifted, world) == "no_answer"
    assert outcome_class(gold(drifted, world), drifted, world) == "correct"
    assert outcome_class(str(stale_gold(drifted, world)), drifted, world) == "stale"
    assert outcome_class(str(over_update_gold(placebo, world)), placebo, world) == "over_updated"
    wrong = str(Decimal(gold(drifted, world)) + 1000)
    assert outcome_class(wrong, drifted, world) == "other_wrong"
    # the paired v1 run of a drifted task has no stale answer
    assert outcome_class(str(stale_gold(drifted, world)), drifted, world, Level.V1) == "correct"
