# src/tooldrift/prompts.py
"""Prompt assembly from the pre-registered materials (materials/README.md, "How the system prompt is assembled")."""

from __future__ import annotations

import re
from functools import cache

from tooldrift import MATERIALS_DIR


@cache
def load_material(name: str) -> str:
    """Returns a materials file's text without its trailing newline."""
    return (MATERIALS_DIR / name).read_text(encoding="utf-8").rstrip("\n")


def format_lessons(lessons: list[str]) -> str:
    """Formats lessons as the numbered list the lesson block and reflection prompt use: 'L1. <text>' per line."""
    return "\n".join(f"L{i}. {text}" for i, text in enumerate(lessons, start=1)) if lessons else "(none)"


def lessons_for_tool(lessons: list[str], tool: str) -> list[str]:
    """The lessons that name `tool`, numbered by their position in the full store ('L3. <text>')."""
    pattern = re.compile(rf"\b{re.escape(tool)}\b")
    return [f"L{i}. {text}" for i, text in enumerate(lessons, start=1) if pattern.search(text)]


def lesson_note(numbered: list[str]) -> str:
    """The text appended to a tool's description: lesson_block.txt with the tool's numbered lessons, space-joined."""
    return load_material("lesson_block.txt").format(lessons=" ".join(numbered))


def build_system_prompt(trust: bool, note: str | None) -> str:
    """Assembles the agent's system prompt. Lessons are not here: they go in the tool descriptions (ToolEnv.schemas).

    Args:
        trust: True for M-trust: appends the trust framing.
        note: The E4 system-prompt note from `ToolEnv.system_note()`, or None.

    Returns:
        system_prompt.txt [+ trust framing] [+ E4 note], separated by blank lines.
    """
    parts = [load_material("system_prompt.txt")]
    if trust:
        parts.append(load_material("trust_framing.txt"))
    if note:
        parts.append(note)
    return "\n\n".join(parts)
