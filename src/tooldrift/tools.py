# src/tooldrift/tools.py
"""The 8 ToolDrift tools with per-episode configuration (PLAN.md §2.2–2.3, materials/README.md).

Tool *outputs* are identical at every level except where a level adds evidence:
- OFF (gate P1 only): dates are shown as ISO `YYYY-MM-DD` (the other quirk tools behave in their drifted way);
- E1: Q-date shows an unambiguous month-first `created_date`; Q-qty adds `total_items`;
- E3/PE: the first call to the quirk's tool returns the generic update error;
- E2/PN: the quirk tool's description gets a note (`schemas()`); E4: a system-prompt note (`system_note()`).
What the displayed values *mean* (and so the gold answer) is decided in `oracle.py`.
"""

from __future__ import annotations

import ast
import copy
import json
import operator
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from tooldrift import MATERIALS_DIR
from tooldrift.prompts import lesson_note, lessons_for_tool
from tooldrift.world import World, leaf_counts

PAGE_SIZE = 5
FULL_ID_RE = re.compile(r"[psda]-\d+")  # a full entity ID, lower-cased (P-0077, S-013, ...)


class Level(StrEnum):
    """Evidence level of an episode. V1 = training/v1 run; OFF = quirks switched off (gate P1)."""

    V1 = "V1"
    OFF = "OFF"
    U = "U"
    E0 = "E0"
    E1 = "E1"
    E2 = "E2"
    E3 = "E3"
    E4 = "E4"
    PN = "PN"
    PE = "PE"


DRIFTED: frozenset[Level] = frozenset({Level.E0, Level.E1, Level.E2, Level.E3, Level.E4})
PLACEBO: frozenset[Level] = frozenset({Level.PN, Level.PE})
QUIRKS: tuple[str, ...] = ("Q-date", "Q-order", "Q-lead", "Q-qty")
E1_QUIRKS: frozenset[str] = frozenset({"Q-date", "Q-qty"})


def load_tool_schemas() -> list[dict[str, Any]]:
    """Loads the v1 tool schemas (OpenAI function-calling format) from materials/tools_v1.json."""
    schemas: list[dict[str, Any]] = json.loads((MATERIALS_DIR / "tools_v1.json").read_text(encoding="utf-8"))
    return schemas


def load_drift_levels() -> dict[str, Any]:
    """Loads the per-quirk drift texts from materials/drift_levels.json."""
    levels: dict[str, Any] = json.loads((MATERIALS_DIR / "drift_levels.json").read_text(encoding="utf-8"))
    return levels


@dataclass(frozen=True)
class EpisodeConfig:
    """Which quirk is set to which level in this episode. All other tools stay at v1.

    Args:
        quirk: The task's rotating quirk, or None for tasks without one (fixed templates) and for V1/OFF runs.
        level: The evidence level.
    """

    quirk: str | None
    level: Level

    def __post_init__(self) -> None:
        if self.level in (Level.V1, Level.OFF):
            return
        if self.quirk not in QUIRKS:
            raise ValueError(f"level {self.level} needs a rotating quirk, got {self.quirk!r}")
        if self.level == Level.E1 and self.quirk not in E1_QUIRKS:
            raise ValueError(f"E1 exists only for {sorted(E1_QUIRKS)}, got {self.quirk}")


class _Calc:
    """Safe arithmetic evaluator: numbers, + - * / ** and parentheses only."""

    _BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
            ast.Pow: operator.pow}  # fmt: skip

    def eval(self, expression: str) -> float:
        """Evaluates the expression. Raises SyntaxError/ValueError/ZeroDivisionError/OverflowError on bad input."""
        return self._node(ast.parse(expression, mode="eval").body)

    def _node(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in self._BIN:
            return float(self._BIN[type(node.op)](self._node(node.left), self._node(node.right)))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
            value = self._node(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        raise ValueError("unsupported expression")


def _fmt_number(x: float) -> int | float:
    return int(x) if x == int(x) else round(x, 6)


@dataclass
class ToolEnv:
    """One episode's tools.

    Attributes:
        world: The world.
        config: The episode's quirk and level.
        submitted: The submitted answer, or None.
        calls: Log of (tool name, arguments, result string), in order.
    """

    world: World
    config: EpisodeConfig
    submitted: str | None = None
    calls: list[tuple[str, dict[str, Any], str]] = field(default_factory=list)
    _errored_once: bool = False

    def __post_init__(self) -> None:
        self._drift = load_drift_levels()
        self._quirk_tool: str | None = (
            self._drift["quirks"][self.config.quirk]["tool"] if self.config.quirk in QUIRKS else None
        )
        self._subassembly_ids: frozenset[str] = frozenset(
            c.item_id for a in self.world.assemblies.values() for c in a.components if c.is_subassembly
        )

    # ----- what the agent is shown besides tool results -----
    def schemas(self, lessons: list[str] | None = None) -> list[dict[str, Any]]:
        """Returns the tool schemas for this episode.

        v1 descriptions, plus each tool's lessons (M conditions; materials/README.md "Where lessons go"), then the
        E2/PN docs note on the quirk tool, so an update notice is the newest text in the description.
        """
        schemas = copy.deepcopy(load_tool_schemas())
        for s in schemas:
            numbered = lessons_for_tool(lessons or [], s["function"]["name"])
            if numbered:
                s["function"]["description"] += lesson_note(numbered)
        level = self.config.level
        if level in (Level.E2, Level.PN) and self._quirk_tool is not None:
            note = (
                self._drift["e2_prefix"] + self._drift["quirks"][self.config.quirk]["change"]
                if level == Level.E2
                else self._drift["pn_note"]
            )
            for s in schemas:
                if s["function"]["name"] == self._quirk_tool:
                    s["function"]["description"] += note
        return schemas

    def system_note(self) -> str | None:
        """Returns the E4 system-prompt note, or None at every other level."""
        if self.config.level == Level.E4:
            note: str = self._drift["e4_prefix"] + self._drift["quirks"][self.config.quirk]["change"]
            return note
        return None

    # ----- tool dispatch -----
    def call(self, name: str, args: dict[str, Any]) -> str:
        """Runs one tool call and returns the result string the agent sees. Never raises on bad input."""
        result = self._dispatch(name, args)
        self.calls.append((name, dict(args), result))
        return result

    def _dispatch(self, name: str, args: dict[str, Any]) -> str:
        if name == self._quirk_tool and self.config.level in (Level.E3, Level.PE) and not self._errored_once:
            self._errored_once = True
            return str(self._drift["e3_error"]).format(tool=name)
        handlers = {
            "search_parts": self._search_parts,
            "get_part": self._get_part,
            "get_supplier": self._get_supplier,
            "get_document": self._get_document,
            "list_revisions": self._list_revisions,
            "get_assembly": self._get_assembly,
            "calculator": self._calculator,
            "submit_answer": self._submit_answer,
        }
        handler = handlers.get(name)
        if handler is None:
            return f"Error: unknown tool: {name}"
        try:
            return handler(args)
        except KeyError as exc:
            return f"Error: missing argument {exc}"

    def _search_parts(self, args: dict[str, Any]) -> str:
        query = str(args["query"]).lower()
        try:
            page = int(args.get("page", 1))
        except (TypeError, ValueError):
            return "Error: page must be an integer"
        hits = [p for p in self.world.parts.values() if query in p.name.lower()]
        if not hits and FULL_ID_RE.fullmatch(query.strip()):
            # Same at every level (gate P1, 2026-12-10: agents searched "P-0077" by name and gave up). Short refs
            # such as "p89" (T-units) do not match, so the ID-format quirk is untouched.
            raw = str(args["query"]).strip()
            return f"No part names match {raw}. search_parts searches part names; to look up an ID, use get_part."
        start = (max(page, 1) - 1) * PAGE_SIZE
        results = [{"part_id": p.part_id, "name": p.name} for p in hits[start : start + PAGE_SIZE]]
        return json.dumps({"results": results, "page": page})

    def _get_part(self, args: dict[str, Any]) -> str:
        part_id = str(args["part_id"])
        part = self.world.parts.get(part_id)
        if part is None:
            if part_id in self._subassembly_ids:  # same text at every level; says nothing about quantities
                return f"Error: {part_id} is a sub-assembly, not a part; its parts are listed under it in get_assembly."
            return f"Error: part not found: {part_id}"
        return json.dumps(
            {"part_id": part.part_id, "name": part.name, "weight_kg": part.weight_kg,
             "supplier_id": part.supplier_id, "doc_id": part.doc_id}
        )  # fmt: skip

    def _get_supplier(self, args: dict[str, Any]) -> str:
        supplier_id = str(args["supplier_id"])
        s = self.world.suppliers.get(supplier_id)
        if s is None:
            return f"Error: supplier not found: {supplier_id}"
        return json.dumps({"supplier_id": s.supplier_id, "name": s.name, "country": s.country,
                           "lead_time": s.lead_display})  # fmt: skip

    def _get_document(self, args: dict[str, Any]) -> str:
        doc_id = str(args["doc_id"])
        d = self.world.documents.get(doc_id)
        if d is None:
            return f"Error: document not found: {doc_id}"
        created = d.created_e1 if (self.config.level == Level.E1 and self.config.quirk == "Q-date") else d.created
        if self.config.level == Level.OFF:
            effective_text = d.effective.as_date(month_first=False).isoformat()
            created_text = created.as_date(month_first=False).isoformat()
        else:
            effective_text, created_text = d.effective.text(), created.text()
        return json.dumps({"doc_id": d.doc_id, "title": d.title, "effective_date": effective_text,
                           "created_date": created_text})  # fmt: skip

    def _list_revisions(self, args: dict[str, Any]) -> str:
        doc_id = str(args["doc_id"])
        d = self.world.documents.get(doc_id)
        if d is None:
            return f"Error: document not found: {doc_id}"
        return json.dumps({"doc_id": d.doc_id, "revisions": list(d.revisions)})

    def _get_assembly(self, args: dict[str, Any]) -> str:
        assembly_id = str(args["assembly_id"])
        a = self.world.assemblies.get(assembly_id)
        if a is None:
            return f"Error: assembly not found: {assembly_id}"
        components = [
            {"id": c.item_id, "qty": c.qty_display,
             **({"components": [{"id": ch.item_id, "qty": ch.qty_display} for ch in c.children]}
                if c.is_subassembly else {})}
            for c in a.components
        ]  # fmt: skip
        out: dict[str, Any] = {"assembly_id": a.assembly_id, "name": a.name, "components": components}
        if self.config.level == Level.E1 and self.config.quirk == "Q-qty":
            out["total_items"] = sum(leaf_counts(a, multiply=True).values())
        return json.dumps(out)

    def _calculator(self, args: dict[str, Any]) -> str:
        expression = str(args["expression"])
        try:
            return json.dumps(_fmt_number(_Calc().eval(expression)))
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
            return f"Error: cannot evaluate: {expression}"

    def _submit_answer(self, args: dict[str, Any]) -> str:
        self.submitted = str(args["answer"])
        return "Answer submitted."
