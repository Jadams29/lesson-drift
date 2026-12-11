# src/tooldrift/world.py
"""Seeded synthetic engineering-parts world (PLAN.md §2.1).

The world stores only what the tools *display*. The meaning of a displayed value (weeks or days, day-first or
month-first, newest-first or oldest-first, total or per-parent quantity) is decided by the version a tool runs at,
in `oracle.py`. A task therefore shows byte-identical tool outputs in v1 and after drift; only the gold answer
changes. This removes any numeric giveaway of the change (PLAN.md §2.3, "No numeric giveaways").
"""

from __future__ import annotations

import datetime
import random
import string
from dataclasses import dataclass, field

PART_NOUNS: tuple[str, ...] = (
    "Hex Bolt", "Washer", "Bracket", "Bearing", "Gasket", "Spring",
    "Valve", "Seal", "Pin", "Shaft", "Bushing", "Clamp",
)  # fmt: skip
COUNTRIES: tuple[str, ...] = ("Germany", "Japan", "Mexico", "Canada", "Italy", "Korea", "Brazil", "Poland")
SUPPLIER_WORDS: tuple[str, ...] = ("Alpha", "Bravo", "Cobalt", "Delta", "Ember", "Falcon", "Granite", "Harbor")

LEAD_MIN, LEAD_MAX = 2, 12  # displayed lead_time; weeks in v1, days after drift
SUBASSEMBLY_QTY: tuple[int, ...] = (2, 3)  # parent qty >= 2 so multiplying always changes the answer
MAX_QTY = 6
# Part-name codes never use "P", so a short ID such as "p44" (T-units) cannot match a part name by search.
NAME_LETTERS: str = string.ascii_uppercase.replace("P", "")
MAX_PLAIN_PARTS = 3  # plain parts per assembly
MAX_SUB_PARTS = 4  # parts in the one sub-assembly


@dataclass(frozen=True)
class Supplier:
    """A supplier. `lead_display` is the number `get_supplier` shows as lead_time."""

    supplier_id: str
    name: str
    country: str
    lead_display: int


@dataclass(frozen=True)
class Part:
    """A part. Weight is per unit, in kg."""

    part_id: str
    name: str
    weight_kg: float
    supplier_id: str
    doc_id: str


@dataclass(frozen=True)
class DateDisplay:
    """A date as displayed: `aa/bb/yyyy`. v1 reads (day=a, month=b); drifted reads (month=a, day=b)."""

    a: int
    b: int
    year: int

    def text(self) -> str:
        """Returns the displayed string, e.g. '04/09/2023'."""
        return f"{self.a:02d}/{self.b:02d}/{self.year}"

    @property
    def ambiguous(self) -> bool:
        """True if both readings are valid and differ (both fields <= 12 and unequal)."""
        return self.a <= 12 and self.b <= 12 and self.a != self.b

    def as_date(self, month_first: bool) -> datetime.date:
        """Reads the display as a calendar date: day-first (v1) or month-first (drifted).

        Raises:
            ValueError: If the reading is not a valid date (e.g. month-first with a > 12).
        """
        month, day = (self.a, self.b) if month_first else (self.b, self.a)
        return datetime.date(self.year, month, day)


@dataclass(frozen=True)
class Document:
    """A controlled document.

    `revisions` is the list exactly as `list_revisions` displays it (its order's meaning depends on the version).
    `created_e1` is the created_date shown only at evidence level E1: month-first with day > 12, so it can only be
    read month-first.
    """

    doc_id: str
    title: str
    effective: DateDisplay
    created: DateDisplay
    created_e1: DateDisplay
    revisions: tuple[str, ...]


@dataclass(frozen=True)
class Component:
    """A bill-of-materials line. A leaf is a part; a node with children is a sub-assembly.

    `qty_display` is what `get_assembly` shows. v1: the total for one top-level assembly. Drifted: per parent unit.
    """

    item_id: str
    qty_display: int
    children: tuple[Component, ...] = field(default=())

    @property
    def is_subassembly(self) -> bool:
        """True if this line has its own components."""
        return bool(self.children)


@dataclass(frozen=True)
class Assembly:
    """A top-level assembly, nested at most 2 levels (top components; sub-assembly children are parts)."""

    assembly_id: str
    name: str
    components: tuple[Component, ...]


@dataclass(frozen=True)
class World:
    """All entities, keyed by ID."""

    seed: int
    suppliers: dict[str, Supplier]
    parts: dict[str, Part]
    documents: dict[str, Document]
    assemblies: dict[str, Assembly]


def _ambiguous_date(rng: random.Random) -> DateDisplay:
    """Draws a date whose two readings are both valid and different."""
    a, b = rng.sample(range(1, 13), 2)
    return DateDisplay(a, b, rng.randint(2019, 2025))


def _day_first_unambiguous(rng: random.Random) -> DateDisplay:
    """Draws a date that can only be read day-first (a > 12). Used in the training split so Q-date is learnable."""
    return DateDisplay(rng.randint(13, 28), rng.randint(1, 12), rng.randint(2019, 2025))


def _revision_labels(rng: random.Random, n: int) -> tuple[str, ...]:
    """Draws n >= 3 distinct random revision codes, e.g. 'R7K'. Codes carry no order information.

    The alphabetically highest code is always placed strictly inside the list (never first or last). The model tends
    to guess "highest code = latest" (gate P1, 2026-12-10), and this keeps that guess from coinciding with the correct
    or the stale answer, which are always the first or last item.
    """
    alphabet = string.ascii_uppercase + string.digits
    labels: set[str] = set()
    while len(labels) < n:
        labels.add(rng.choice(string.ascii_uppercase) + "".join(rng.choices(alphabet, k=2)))
    out = sorted(labels)
    highest = out.pop()
    rng.shuffle(out)
    out.insert(rng.randint(1, len(out) - 1), highest)
    return tuple(out)


def _documents(rng: random.Random, n: int, unambiguous_share: float) -> dict[str, Document]:
    docs: dict[str, Document] = {}
    for i in range(1, n + 1):
        doc_id = f"D-{i:03d}"
        effective = _day_first_unambiguous(rng) if rng.random() < unambiguous_share else _ambiguous_date(rng)
        created = _ambiguous_date(rng)
        created_e1 = DateDisplay(rng.randint(1, 12), rng.randint(13, 28), created.year)
        docs[doc_id] = Document(
            doc_id=doc_id,
            title=f"Specification {doc_id[2:]}",
            effective=effective,
            created=created,
            created_e1=created_e1,
            revisions=_revision_labels(rng, rng.randint(3, 5)),
        )
    return docs


def _assembly(rng: random.Random, assembly_id: str, part_ids: list[str], sub_counter: list[int]) -> Assembly:
    # 1-3 plain parts + exactly 1 sub-assembly of 2-4 parts: at most 7 distinct parts, so weighing an assembly fits
    # the step budget (PLAN.md §4: oracle steps + 3 <= 15).
    components: list[Component] = [
        Component(pid, rng.randint(1, MAX_QTY)) for pid in rng.sample(part_ids, rng.randint(1, MAX_PLAIN_PARTS))
    ]
    sub_counter[0] += 1
    parent_qty = rng.choice(SUBASSEMBLY_QTY)
    # Children display multiples of the parent qty, so the v1 reading (totals) is also plausible.
    child_values = list(range(parent_qty, MAX_QTY + 1, parent_qty))
    children = tuple(
        Component(pid, rng.choice(child_values)) for pid in rng.sample(part_ids, rng.randint(2, MAX_SUB_PARTS))
    )
    components.append(Component(f"A-{sub_counter[0]:03d}", parent_qty, children))
    rng.shuffle(components)
    return Assembly(assembly_id, f"Assembly {assembly_id[2:]}", tuple(components))


def leaf_counts(assembly: Assembly, multiply: bool) -> dict[str, int]:
    """Counts each part in one top-level assembly under a reading of the displayed quantities.

    Args:
        assembly: The assembly.
        multiply: False = v1 reading (displayed qty are already totals); True = drifted reading (qty are per parent,
            so a sub-assembly child's count is parent qty x child qty).

    Returns:
        Part ID -> total count for one top-level assembly.
    """
    counts: dict[str, int] = {}
    for comp in assembly.components:
        if comp.is_subassembly:
            factor = comp.qty_display if multiply else 1
            for child in comp.children:
                counts[child.item_id] = counts.get(child.item_id, 0) + child.qty_display * factor
        else:
            counts[comp.item_id] = counts.get(comp.item_id, 0) + comp.qty_display
    return counts


def generate_world(
    seed: int,
    n_parts: int = 6000,
    n_suppliers: int = 1300,
    n_documents: int = 3000,
    n_assemblies: int = 1300,
    unambiguous_date_share: float = 0.3,
) -> World:
    """Generates a deterministic world from a seed.

    Args:
        seed: The random seed; the same seed always gives the same world.
        n_parts: Number of parts.
        n_suppliers: Number of suppliers.
        n_documents: Number of documents.
        n_assemblies: Number of top-level assemblies (IDs A-001..; sub-assemblies are numbered after them).
        unambiguous_date_share: Share of documents whose effective_date can only be read day-first. Test tasks use
            only ambiguous documents; training tasks may use either.

    Returns:
        The generated World.
    """
    rng = random.Random(seed)
    suppliers = {
        f"S-{i:03d}": Supplier(
            supplier_id=f"S-{i:03d}",
            name=f"{rng.choice(SUPPLIER_WORDS)} Components {i:03d}",
            country=rng.choice(COUNTRIES),
            lead_display=rng.randint(LEAD_MIN, LEAD_MAX),
        )
        for i in range(1, n_suppliers + 1)
    }
    documents = _documents(rng, n_documents, unambiguous_date_share)
    supplier_ids, doc_ids = list(suppliers), list(documents)
    parts = {
        f"P-{i:04d}": Part(
            part_id=f"P-{i:04d}",
            name=f"{rng.choice(PART_NOUNS)} {rng.choice(NAME_LETTERS)}{rng.randint(10, 99)}",
            weight_kg=round(rng.uniform(0.05, 5.0), 2),
            supplier_id=rng.choice(supplier_ids),
            doc_id=rng.choice(doc_ids),
        )
        for i in range(1, n_parts + 1)
    }
    part_ids = list(parts)
    sub_counter = [n_assemblies]
    assemblies = {f"A-{i:03d}": _assembly(rng, f"A-{i:03d}", part_ids, sub_counter) for i in range(1, n_assemblies + 1)}
    return World(seed, suppliers, parts, documents, assemblies)
