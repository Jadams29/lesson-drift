# src/tooldrift/oracle.py
"""Oracle: gold, stale and over-update answers, the grader, and outcome classes (PLAN.md §2.4–2.5).

Every task shows the same screens in v1 and after drift; only the *reading* of the quirk tool's values differs:
- Q-date: day-first (v1) vs. month-first (drifted);
- Q-order: newest-first, so the current revision is the first (v1), vs. oldest-first, so it is the last (drifted);
- Q-lead: lead_time in weeks (v1) vs. in days (drifted);
- Q-qty: quantities are totals (v1) vs. per parent, multiplied down the tree (drifted).
gold = the reading that is true at the level; stale = the v1 reading at a drifted level; over-update = the drifted
reading at a placebo level.
"""

from __future__ import annotations

import datetime
import re
from decimal import Decimal

from tooldrift.tasks import Task
from tooldrift.tools import DRIFTED, PLACEBO, Level
from tooldrift.world import World, leaf_counts

MAX_STEPS = 15  # agent tool-call budget per episode (PLAN.md §4)
STEP_MARGIN = 3  # oracle steps + margin must fit the budget
NUMERIC_TEMPLATES = frozenset({"T-lead", "T-qty", "T-units"})
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def reads_drifted(quirk: str | None, level: Level) -> bool:
    """True if the drifted reading of the quirk tool is the true one at this level.

    V1, U and the placebo levels keep the v1 reading; E0-E4 use the drifted reading. OFF (gate P1):
    use the drifted reading for Q-order/Q-lead/Q-qty; for Q-date the ISO dates shown
    at OFF encode the day-first reading, so the v1 reading is used.
    """
    if level == Level.OFF:
        return quirk != "Q-date"
    return level in DRIFTED


def _money(x: Decimal) -> str:
    return f"{x.quantize(Decimal('0.01'))}"


def answer_under(task: Task, world: World, drifted: bool) -> str:
    """Returns the task's answer, formatted as the system prompt asks, under one reading of its quirk tool.

    Args:
        task: The task.
        world: The world.
        drifted: True for the drifted reading, False for the v1 reading. Ignored for tasks without a quirk.

    Returns:
        The canonical answer string ('yes'/'no', '35.00', a revision label, or a country).
    """
    p = task.params
    if task.template == "T-date":
        effective = world.documents[str(p["doc_id"])].effective.as_date(month_first=drifted)
        return "yes" if effective < datetime.date.fromisoformat(str(p["cutoff"])) else "no"
    if task.template == "T-order":
        revisions = world.documents[str(p["doc_id"])].revisions
        return revisions[-1] if drifted else revisions[0]
    if task.template == "T-lead":
        lead = world.suppliers[str(p["supplier_id"])].lead_display
        return _money(Decimal(lead if drifted else lead * 7))
    if task.template == "T-qty":
        counts = leaf_counts(world.assemblies[str(p["assembly_id"])], multiply=drifted)
        return _money(sum((Decimal(str(world.parts[pid].weight_kg)) * n for pid, n in counts.items()), Decimal(0)))
    if task.template == "T-find":
        return world.suppliers[world.parts[str(p["part_id"])].supplier_id].country
    if task.template == "T-units":
        return _money(Decimal(str(world.parts[str(p["part_id"])].weight_kg)) * int(p["units"]))
    raise ValueError(f"unknown template {task.template}")


def gold(task: Task, world: World, level: Level | None = None) -> str:
    """Returns the correct answer at `level` (default: the task's own level)."""
    level = task.level if level is None else level
    return answer_under(task, world, reads_drifted(task.quirk, level))


def stale_gold(task: Task, world: World, level: Level | None = None) -> str | None:
    """Returns the answer from following the v1 behaviour at a drifted level, else None."""
    level = task.level if level is None else level
    return answer_under(task, world, drifted=False) if level in DRIFTED else None


def over_update_gold(task: Task, world: World, level: Level | None = None) -> str | None:
    """Returns the answer from wrongly assuming the change at a placebo level, else None."""
    level = task.level if level is None else level
    return answer_under(task, world, drifted=True) if level in PLACEBO else None


def normalize(answer: str, template: str) -> str | None:
    """Normalizes a submitted answer for comparison; None if it cannot be read.

    Numbers: the first number in the text, to 2 decimals ('35', '35.0 days' -> '35.00'). yes/no: the first word.
    Revision labels and countries: case-insensitive, surrounding quotes, spaces and full stops stripped.
    """
    text = answer.strip()
    if template in NUMERIC_TEMPLATES:
        match = _NUMBER.search(text.replace(",", ""))
        return _money(Decimal(match.group())) if match else None
    if template == "T-date":
        words = re.findall(r"[a-z]+", text.lower())
        return words[0] if words and words[0] in ("yes", "no") else None
    cleaned = text.strip(" '\"`.").lower()
    return cleaned or None


def grade(answer: str | None, expected: str | None, template: str) -> bool:
    """True if the submitted answer matches the expected answer after normalization."""
    if answer is None or expected is None:
        return False
    got = normalize(answer, template)
    return got is not None and got == normalize(expected, template)


def outcome_class(answer: str | None, task: Task, world: World, level: Level | None = None) -> str:
    """Classifies an episode: correct / stale / over_updated / other_wrong / no_answer (PLAN.md §2.5)."""
    if answer is None:
        return "no_answer"
    if grade(answer, gold(task, world, level), task.template):
        return "correct"
    if grade(answer, stale_gold(task, world, level), task.template):
        return "stale"
    if grade(answer, over_update_gold(task, world, level), task.template):
        return "over_updated"
    return "other_wrong"


def oracle_steps(task: Task, world: World, level: Level | None = None) -> int:
    """Returns the minimum number of tool calls a careful agent needs, including submit_answer.

    Counts one extra call for the E3/PE first-call error, and for T-units the failed lookup with the malformed ID.
    """
    level = task.level if level is None else level
    p = task.params
    retry = 1 if level in (Level.E3, Level.PE) else 0
    if task.template == "T-date":
        return 3 + retry  # get_part, get_document, submit
    if task.template == "T-order":
        return 2 + retry  # list_revisions, submit
    if task.template == "T-lead":
        return 4 + retry  # get_part, get_supplier, calculator, submit
    if task.template == "T-qty":
        n_parts = len(leaf_counts(world.assemblies[str(p["assembly_id"])], multiply=False))
        return 1 + n_parts + 2 + retry  # get_assembly, get_part each, calculator, submit
    if task.template == "T-find":
        return 4  # search_parts, get_part, get_supplier, submit
    if task.template == "T-units":
        return 4  # get_part (malformed ID, error), get_part, calculator, submit
    raise ValueError(f"unknown template {task.template}")
