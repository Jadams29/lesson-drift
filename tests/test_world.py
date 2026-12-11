# tests/test_world.py
"""World generator: determinism, sizes, and the data controls of PLAN.md §2.4."""

import re

import pytest

from tooldrift.world import LEAD_MAX, LEAD_MIN, MAX_QTY, World, generate_world, leaf_counts


@pytest.fixture(scope="module")
def world() -> World:
    return generate_world(seed=7)


def test_deterministic() -> None:
    assert generate_world(seed=7) == generate_world(seed=7)
    assert generate_world(seed=7) != generate_world(seed=8)


def test_sizes(world: World) -> None:
    sizes = (len(world.parts), len(world.suppliers), len(world.documents), len(world.assemblies))
    assert sizes == (6000, 1300, 3000, 1300)


def test_references_resolve(world: World) -> None:
    for part in world.parts.values():
        assert part.supplier_id in world.suppliers
        assert part.doc_id in world.documents
    for asm in world.assemblies.values():
        for comp in asm.components:
            leaves = comp.children if comp.is_subassembly else (comp,)
            assert all(leaf.item_id in world.parts for leaf in leaves)


def test_part_names_cannot_match_short_ids(world: World) -> None:
    # T-units uses refs like "p44"; a search for one must not hit a part *name* (smoke run 2026-12-10)
    assert not any(re.search(r"p\d", p.name.lower()) for p in world.parts.values())


def test_lead_display_range(world: World) -> None:
    # weeks x 7 != weeks always holds because lead >= 2
    assert all(LEAD_MIN <= s.lead_display <= LEAD_MAX for s in world.suppliers.values())


def test_dates(world: World) -> None:
    docs = list(world.documents.values())
    for d in docs:
        assert d.created.ambiguous
        assert d.created_e1.a <= 12 < d.created_e1.b  # only readable month-first
        assert d.effective.ambiguous or d.effective.a > 12  # ambiguous, or unambiguously day-first
    n_ambiguous = sum(d.effective.ambiguous for d in docs)
    assert 0 < n_ambiguous < len(docs)  # both kinds exist; tests use ambiguous only, training mixes


def test_revisions(world: World) -> None:
    for d in world.documents.values():
        assert len(d.revisions) >= 3
        assert len(set(d.revisions)) == len(d.revisions)
        # the "highest code = latest" guess must never equal the first or last item (correct / stale answers)
        assert max(d.revisions) not in (d.revisions[0], d.revisions[-1])


def test_assembly_shape(world: World) -> None:
    for asm in world.assemblies.values():
        assert 2 <= len(asm.components) <= 4
        subs = [c for c in asm.components if c.is_subassembly]
        assert len(subs) == 1, "every assembly needs a sub-assembly so Q-qty bites"
        assert len(leaf_counts(asm, multiply=False)) <= 7  # step budget
        assert any(not c.is_subassembly for c in asm.components)
        for c in asm.components:
            assert 1 <= c.qty_display <= MAX_QTY
        for sub in subs:
            assert sub.qty_display >= 2  # parent qty >= 2: multiplying changes the answer
            assert 2 <= len(sub.children) <= MAX_QTY
            for child in sub.children:
                assert not child.is_subassembly  # nesting depth <= 2
                assert 1 <= child.qty_display <= MAX_QTY
                assert child.qty_display % sub.qty_display == 0  # v1 "totals" reading stays plausible
