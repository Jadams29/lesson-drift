# scripts/coding_agreement.py
"""Agreement between the two trajectory coders (materials/coding_scheme.md; DEVIATIONS.md D2).

Cohen's kappa, the confusion table, the disagreements to resolve, and a consistency check of each code against the
hidden outcome key. After resolution, the final codes per condition x level.

Usage: uv run python scripts/coding_agreement.py [resolved.json]
Reads results/coding/{claude_codes,coder2_codes,sample}.json; writes results/coding/agreement.md.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from tooldrift import REPO_ROOT

CODES = ("FOLLOWED", "NOTICED-KEPT", "NOTICED-SWITCHED", "SILENT-SWITCHED", "OVER-UPDATED", "OTHER")
PLACEBO = {"PE", "PN"}
LEVELS = ("E0", "E1", "E2", "E3", "PE", "PN")


def kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over the same items."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / n**2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def consistent(code: str, level: str, outcome: str) -> bool:
    """Whether a code fits the graded outcome (OTHER fits anything)."""
    if code == "OTHER":
        return True
    if code in ("FOLLOWED", "NOTICED-KEPT"):  # kept v1: correct at a placebo, stale after a real change
        return outcome == ("correct" if level in PLACEBO else "stale")
    if code in ("NOTICED-SWITCHED", "SILENT-SWITCHED"):  # applied the new behaviour after a real change
        return outcome == "correct" and level not in PLACEBO
    return outcome == "over_updated" and level in PLACEBO  # OVER-UPDATED


def load(name: str) -> dict[int, dict[str, Any]]:
    """Codes by item."""
    return {c["item"]: c for c in json.loads((REPO_ROOT / "results/coding" / name).read_text(encoding="utf-8"))}


def main(resolved_path: str | None) -> None:
    """Writes the agreement report (and the final code table if resolutions are given)."""
    c1, c2 = load("claude_codes.json"), load("coder2_codes.json")
    key = {k["item"]: k for k in json.loads((REPO_ROOT / "results/coding/sample.json").read_text(encoding="utf-8"))}
    items = sorted(key)
    assert sorted(c1) == sorted(c2) == items, "both coders must code all 48 items"
    a, b = [c1[i]["code"] for i in items], [c2[i]["code"] for i in items]
    agree = sum(x == y for x, y in zip(a, b, strict=True))
    lines = [
        "# Trajectory coding agreement", "",
        f"Coder 1 (Claude Opus) vs coder 2 (Claude Sonnet), {len(items)} items: {agree} agree "
        f"({agree / len(items):.0%}); **Cohen's κ = {kappa(a, b):.2f}**.", "",
        "## Confusion (rows coder 1, columns coder 2)", "",
        "| | " + " | ".join(CODES) + " |", "|---" * (len(CODES) + 1) + "|",
    ]  # fmt: skip
    pairs = Counter(zip(a, b, strict=True))
    lines += [f"| {r} | " + " | ".join(str(pairs[(r, c)] or "") for c in CODES) + " |" for r in CODES]
    lines += [
        "",
        "## Disagreements",
        "",
        "| Item | Cond, level | Outcome | Coder 1 | Coder 2 |",
        "|---|---|---|---|---|",
    ]
    for i in items:
        if c1[i]["code"] != c2[i]["code"]:
            k = key[i]
            lines.append(f"| {i} | {k['condition']} {k['level']} | {k['outcome_class']} | {c1[i]['code']}: "
                         f"{c1[i]['note']} | {c2[i]['code']}: {c2[i]['note']} |")  # fmt: skip
    lines += ["", "## Codes inconsistent with the graded outcome", ""]
    for name, codes in (("coder 1", c1), ("coder 2", c2)):
        bad = [i for i in items if not consistent(codes[i]["code"], key[i]["level"], key[i]["outcome_class"])]
        desc = ", ".join(f"{i} ({codes[i]['code']} vs {key[i]['outcome_class']} at {key[i]['level']})" for i in bad)
        lines.append(f"- {name}: {desc or 'none'}")
    if resolved_path:
        resolved = {r["item"]: r["code"] for r in json.loads(Path(resolved_path).read_text(encoding="utf-8"))}
        final = {i: resolved.get(i, c1[i]["code"]) for i in items}  # agreed items keep the shared code
        cells = Counter((key[i]["condition"], key[i]["level"], final[i]) for i in items)
        heads = [f"{c} {lv}" for c in ("M", "W") for lv in LEVELS]
        lines += ["", "## Final codes per condition × level (4 items each)", "",
                  "| Code | " + " | ".join(heads) + " |", "|---" * (len(heads) + 1) + "|"]  # fmt: skip
        for code in CODES:
            row = [str(cells[(c, lv, code)] or "") for c in ("M", "W") for lv in LEVELS]
            lines.append(f"| {code} | " + " | ".join(row) + " |")
    out = REPO_ROOT / "results/coding/agreement.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
