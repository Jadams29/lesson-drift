# tests/test_tasks.py
"""Task splits: sizes, balanced design, train/test entity separation, and T-date data controls."""

import datetime
from collections import Counter

import pytest

from tooldrift.tasks import CORE_TEST_CELLS, TEMPLATES, TEST_CELLS, Task, TaskSplits, build_tasks, short_part_ref
from tooldrift.tools import Level
from tooldrift.world import World, generate_world

MAIN_ENTITY = {"T-date": "doc_id", "T-order": "doc_id", "T-lead": "supplier_id", "T-qty": "assembly_id",
               "T-find": "part_id", "T-units": "part_id"}  # fmt: skip


@pytest.fixture(scope="module")
def world() -> World:
    return generate_world(seed=7)


@pytest.fixture(scope="module")
def splits(world: World) -> TaskSplits:
    return build_tasks(world, seed=11)


def test_sizes(splits: TaskSplits) -> None:
    assert len(splits.train) == 6000
    assert len(splits.test) == 266
    assert Counter(t.template for t in splits.train) == dict.fromkeys(TEMPLATES, 1000)
    assert all(t.level == Level.V1 for t in splits.train)


def test_balanced_test_design(splits: TaskSplits) -> None:
    cells = Counter((t.quirk, t.level) for t in splits.test if t.quirk is not None)
    assert len(TEST_CELLS) == 30  # frozen allocation order (fixes the training split)
    assert len(CORE_TEST_CELLS) == 22  # Q-qty dropped: 16 drift cells + 6 placebo cells
    assert cells == dict.fromkeys(CORE_TEST_CELLS, 11)
    assert not any(t.quirk == "Q-qty" for t in splits.test)
    fixed = [t for t in splits.test if t.quirk is None]
    assert Counter(t.template for t in fixed) == {"T-find": 12, "T-units": 12}
    assert all(t.level == Level.V1 for t in fixed)
    per_level = Counter(t.level for t in splits.test if t.quirk is not None)
    assert per_level[Level.E0] == 33 and per_level[Level.E1] == 11 and per_level[Level.PE] == 33


def test_ids_unique(splits: TaskSplits) -> None:
    ids = [t.task_id for t in splits.train + splits.test]
    assert len(ids) == len(set(ids))


def test_main_entities_unique_and_disjoint(splits: TaskSplits) -> None:
    def main(tasks: list[Task]) -> list[str]:
        return [str(t.params[MAIN_ENTITY[t.template]]) for t in tasks]

    train, test = main(splits.train), main(splits.test)
    assert len(set(test)) == len(test)
    assert len(set(train)) == len(train)
    assert not set(train) & set(test)


def test_date_controls(world: World, splits: TaskSplits) -> None:
    for t in splits.test:
        if t.template != "T-date":
            continue
        eff = world.documents[str(t.params["doc_id"])].effective
        assert eff.ambiguous
        cutoff = datetime.date.fromisoformat(str(t.params["cutoff"]))
        v1, drifted = eff.as_date(month_first=False), eff.as_date(month_first=True)
        assert (v1 < cutoff) != (drifted < cutoff)  # the two readings give different answers
        assert world.parts[str(t.params["part_id"])].doc_id == t.params["doc_id"]
    train_dates = [world.documents[str(t.params["doc_id"])].effective for t in splits.train if t.template == "T-date"]
    kinds = Counter(d.ambiguous for d in train_dates)
    assert (kinds[True], kinds[False]) == (500, 500)  # training mixes, so Q-date is learnable


def test_fixed_template_params(world: World, splits: TaskSplits) -> None:
    names = Counter(p.name for p in world.parts.values())
    for t in splits.train + splits.test:
        if t.template == "T-units":
            ref = short_part_ref(str(t.params["part_id"]))
            assert ref in t.question and ref not in world.parts  # malformed on purpose
        if t.template == "T-find":
            assert names[str(t.params["name"])] == 1
        if t.template == "T-lead":
            assert world.parts[str(t.params["part_id"])].supplier_id == t.params["supplier_id"]


def test_deterministic(world: World) -> None:
    assert build_tasks(world, seed=11) == build_tasks(world, seed=11)
