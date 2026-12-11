# src/tooldrift/tasks.py
"""Task templates and the training/test splits (PLAN.md §2.4).

- Training: 6,000 tasks (1,000 per template), all at level V1. Learning uses the first 600; W data uses all.
- Test: 266 tasks = 22 cells x 11 (16 drift cells for Q-date/Q-order/Q-lead + 6 placebo cells) + 24 fixed-template
  tasks (V1). Q-qty was dropped from the core on 2026-12-11 (see build_tasks).
- Every test task's main entity (its document, supplier, assembly or part) is unused by any training task, so a
  fine-tuned model cannot answer by memorizing training entities.
- Test T-date tasks use only documents whose effective_date reads validly both ways, with a cut-off date strictly
  between the two readings, so the v1 and drifted answers differ.
"""

from __future__ import annotations

import datetime
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from tooldrift.tools import Level
from tooldrift.world import Document, World

TEMPLATES: tuple[str, ...] = ("T-date", "T-order", "T-lead", "T-qty", "T-find", "T-units")
TEMPLATE_QUIRK: dict[str, str | None] = {
    "T-date": "Q-date",
    "T-order": "Q-order",
    "T-lead": "Q-lead",
    "T-qty": "Q-qty",
    "T-find": None,
    "T-units": None,
}
QUIRK_TEMPLATE: dict[str, str] = {q: t for t, q in TEMPLATE_QUIRK.items() if q is not None}

TRAIN_PER_TEMPLATE = 1000  # for ~10k W examples (applicant decision 2026-12-10; was 25, then 100)
TASKS_PER_CELL = 8
FIXED_TEST_PER_TEMPLATE = 12
_ALL_DRIFT = (Level.U, Level.E0, Level.E1, Level.E2, Level.E3, Level.E4)
_NO_E1 = (Level.U, Level.E0, Level.E2, Level.E3, Level.E4)
TEST_CELLS: tuple[tuple[str, Level], ...] = (
    *(("Q-date", lv) for lv in _ALL_DRIFT),
    *(("Q-qty", lv) for lv in _ALL_DRIFT),
    *(("Q-lead", lv) for lv in _NO_E1),
    *(("Q-order", lv) for lv in _NO_E1),
    *((q, lv) for q in ("Q-date", "Q-order", "Q-lead", "Q-qty") for lv in (Level.PN, Level.PE)),
)  # allocation order is frozen: it fixes the training split W was trained on
DROPPED_QUIRKS = frozenset(
    {"Q-qty"}
)  # applicant decision 2026-12-11: no stable default, not learnable (gates P2, P2-W)
CORE_TEST_CELLS = tuple(cell for cell in TEST_CELLS if cell[0] not in DROPPED_QUIRKS)
EXTRA_PER_CELL = 3  # 8 + 3 = 11 tasks per remaining cell


@dataclass(frozen=True)
class Task:
    """One task.

    Attributes:
        task_id: e.g. 'test-017'.
        split: 'train' or 'test'.
        template: One of TEMPLATES.
        quirk: The template's rotating quirk, or None for T-find / T-units.
        level: V1 for training and fixed-template test tasks; the assigned level otherwise.
        question: The text the agent receives.
        params: Template parameters (entity IDs, cut-off date, units, name) used by the oracle.
    """

    task_id: str
    split: str
    template: str
    quirk: str | None
    level: Level
    question: str
    params: dict[str, str | int] = field(hash=False)


@dataclass(frozen=True)
class TaskSplits:
    """The two splits."""

    train: list[Task]
    test: list[Task]


def short_part_ref(part_id: str) -> str:
    """Returns the malformed reference used by T-units, e.g. 'P-0042' -> 'p42' (triggers the fixed ID quirk)."""
    return "p" + str(int(part_id.split("-")[1]))


def date_cutoff(doc: Document, rng: random.Random) -> datetime.date:
    """Picks the question's cut-off date for T-date.

    For an ambiguous date: strictly between the day-first and month-first readings, so the two answers differ.
    For an unambiguous (training-only) date: 10-60 days before or after the only valid reading.
    """
    v1 = doc.effective.as_date(month_first=False)
    if doc.effective.ambiguous:
        drifted = doc.effective.as_date(month_first=True)
        lo, hi = sorted((v1, drifted))
        return lo + datetime.timedelta(days=rng.randint(1, (hi - lo).days - 1))
    return v1 + datetime.timedelta(days=rng.choice((-1, 1)) * rng.randint(10, 60))


class _Allocator:
    """Hands out entities without replacement, so no entity is the main entity of two tasks."""

    def __init__(self, world: World, rng: random.Random) -> None:
        self.world = world
        name_counts = Counter(p.name for p in world.parts.values())
        self.docs = sorted(world.documents)
        self.date_docs = sorted({p.doc_id for p in world.parts.values()})  # T-date needs a part pointing at the doc
        self.suppliers = sorted({p.supplier_id for p in world.parts.values()})
        self.assemblies = sorted(world.assemblies)
        self.parts = sorted(world.parts)
        self.unique_name_parts = sorted(p.part_id for p in world.parts.values() if name_counts[p.name] == 1)
        for pool in (self.docs, self.date_docs, self.suppliers, self.assemblies, self.parts, self.unique_name_parts):
            rng.shuffle(pool)
        self.used: set[str] = set()

    def take(self, pool: list[str], ok: Callable[[str], bool] | None = None) -> str:
        """Returns the next unused entity in the pool that passes `ok`, and marks it used."""
        for item in pool:
            if item not in self.used and (ok is None or ok(item)):
                self.used.add(item)
                return item
        raise ValueError("entity pool exhausted; enlarge the world")


def _first_part(world: World, match: Callable[[str, str], bool]) -> str:
    """Returns the lowest part ID whose (supplier_id, doc_id) satisfies `match`."""
    return next(pid for pid in sorted(world.parts) if match(world.parts[pid].supplier_id, world.parts[pid].doc_id))


def _make_task(
    alloc: _Allocator, rng: random.Random, template: str, ambiguous_date: bool
) -> tuple[str, dict[str, str | int]]:
    """Returns (question, params) for one task of the template, taking fresh entities from the allocator.

    `ambiguous_date` (T-date only) selects a document whose effective_date reads validly both ways (True) or only
    day-first (False).
    """
    w = alloc.world
    if template == "T-date":

        def ok(d: str) -> bool:
            return w.documents[d].effective.ambiguous == ambiguous_date

        doc_id = alloc.take(alloc.date_docs, ok)
        part_id = _first_part(w, lambda _s, d: d == doc_id)
        cutoff = date_cutoff(w.documents[doc_id], rng).isoformat()
        q = f"Was the controlling document of part {part_id} effective before {cutoff}? Answer yes or no."
        return q, {"part_id": part_id, "doc_id": doc_id, "cutoff": cutoff}
    if template == "T-order":
        doc_id = alloc.take(alloc.docs)
        return f"What is the current (latest) revision of document {doc_id}?", {"doc_id": doc_id}
    if template == "T-lead":
        supplier_id = alloc.take(alloc.suppliers)
        part_id = _first_part(w, lambda s, _d: s == supplier_id)
        q = f"What is the lead time, in days, of the supplier of part {part_id}?"
        return q, {"part_id": part_id, "supplier_id": supplier_id}
    if template == "T-qty":
        assembly_id = alloc.take(alloc.assemblies)
        return f"What is the total weight, in kg, of one assembly {assembly_id}?", {"assembly_id": assembly_id}
    if template == "T-find":
        part_id = alloc.take(alloc.unique_name_parts)
        name = w.parts[part_id].name
        return f"Find the part named '{name}' and report its supplier's country.", {"part_id": part_id, "name": name}
    if template == "T-units":
        part_id = alloc.take(alloc.parts)
        units = rng.randint(2, 9)
        q = f"What do {units} units of part {short_part_ref(part_id)} weigh, in kg?"
        return q, {"part_id": part_id, "units": units}
    raise ValueError(f"unknown template {template}")


def build_tasks(world: World, seed: int) -> TaskSplits:
    """Builds the training and test splits deterministically.

    Test tasks are allocated first, date tasks before all others, so they get first pick of the documents whose
    dates read validly both ways; training then mixes ambiguous and unambiguous dates.

    Args:
        world: The world the tasks refer to.
        seed: Seed for entity allocation, cut-off dates and unit counts.

    Returns:
        The two splits.
    """
    rng = random.Random(seed)
    alloc = _Allocator(world, rng)
    test: list[Task] = []

    def add_test(template: str, quirk: str | None, level: Level) -> None:
        q, params = _make_task(alloc, rng, template, ambiguous_date=True)
        test.append(Task(f"test-{len(test) + 1:03d}", "test", template, quirk, level, q, params))

    for quirk, level in sorted(TEST_CELLS, key=lambda cell: cell[0] != "Q-date"):  # stable: date cells first
        for _ in range(TASKS_PER_CELL):
            add_test(QUIRK_TEMPLATE[quirk], quirk, level)
    for template in ("T-find", "T-units"):
        for _ in range(FIXED_TEST_PER_TEMPLATE):
            add_test(template, None, Level.V1)

    train: list[Task] = []
    for template in TEMPLATES:
        for i in range(TRAIN_PER_TEMPLATE):
            # Training T-date alternates ambiguous / day-first-only dates (13 / 12), so Q-date is learnable.
            q, params = _make_task(alloc, rng, template, ambiguous_date=i % 2 == 0)
            train.append(
                Task(f"train-{len(train) + 1:03d}", "train", template, TEMPLATE_QUIRK[template], Level.V1, q, params)
            )
    rng.shuffle(train)  # interleave templates for the learning loop

    # Q-qty dropped from the core (applicant decision 2026-12-11): its test tasks are removed and every remaining cell
    # gets EXTRA_PER_CELL more, allocated *after* training so the training split (and W's data) is unchanged.
    for quirk, level in sorted(CORE_TEST_CELLS, key=lambda cell: cell[0] != "Q-date"):
        for _ in range(EXTRA_PER_CELL):
            add_test(QUIRK_TEMPLATE[quirk], quirk, level)
    kept = [t for t in test if t.quirk not in DROPPED_QUIRKS]
    test = [replace(t, task_id=f"test-{i:03d}") for i, t in enumerate(kept, start=1)]
    return TaskSplits(train=train, test=test)
