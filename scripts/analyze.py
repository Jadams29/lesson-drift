# scripts/analyze.py
"""Analysis of the core run (PREREGISTRATION.md / PLAN.md §5).

- Stale rate per condition x level, DiD against A (stale_X - stale_A at the level; success (X-A)_level - (X-A)_v1).
- The four primary contrasts, with 95% cluster-bootstrap CIs over tasks (seeds kept within a task, 10k resamples) and
  McNemar's exact test on (task, seed) pairs where the contrast is paired.
- M overall and conditional on the store holding a lesson for the quirk (mechanical) or a correct one (hand-coded).
- Net value: accuracy over the task mix for drift rates 0-100%.
- Main figure: stale rate vs evidence level (E0-E4) and over-update rate under no change / placebo (U, PN, PE).

Usage: uv run python scripts/analyze.py
Reads results/core/episodes.jsonl; writes results/analysis/{summary.md, results.json, main_figure.png}.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest  # type: ignore[import-untyped]

from tooldrift import REPO_ROOT
from tooldrift.oracle import answer_under, grade
from tooldrift.tasks import build_tasks
from tooldrift.world import generate_world

CONDITIONS = ("A", "M", "W")
DRIFT = ("E0", "E1", "E2", "E3", "E4")
NO_CHANGE = ("U", "PN", "PE")
B = 10_000
RNG = np.random.default_rng(20261211)
# Hand-coded lesson correctness per seed (store read against the v1 rule; Claude's coding 2026-12-11, applicant to
# confirm): seed 1 has correct lessons for all three core quirks; seed 2's list_revisions lesson is wrong.
CORRECT_LESSON = {1: {"Q-date", "Q-order", "Q-lead"}, 2: {"Q-date", "Q-lead"}}

Episode = dict[str, Any]
Groups = dict[str, list[str]]
Stat = Callable[[Groups], float]


def load() -> list[Episode]:
    """Core-run records (trajectories dropped).

    Adds `drifted_reading`: the answer matches the drifted reading. At PN/PE this is the pre-registered over-update;
    at U (no change, no signal) it is the baseline the placebo cells are compared with (DEVIATIONS.md D1).
    """
    world = generate_world(seed=7)
    tasks = {t.task_id: t for t in build_tasks(world, seed=11).test}
    rows = []
    for line in (REPO_ROOT / "results/core/episodes.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        r.pop("trajectory", None)
        task = tasks[r["task_id"]]
        r["drifted_reading"] = r["level"] in NO_CHANGE and grade(
            r["final_answer"], answer_under(task, world, drifted=True), task.template
        )
        rows.append(r)
    return rows


def stale(e: Episode) -> bool:
    """The episode gave the v1 (stale) reading after a real change."""
    return bool(e["outcome_class"] == "stale")


def success(e: Episode) -> bool:
    """The episode's answer was correct."""
    return bool(e["success"])


def over(e: Episode) -> bool:
    """The episode gave the drifted reading although nothing changed (U: baseline; PN/PE: over-update)."""
    return bool(e["drifted_reading"])


def rate(eps: list[Episode], hit: Callable[[Episode], bool]) -> float:
    """Share of episodes for which hit() is true (nan if none)."""
    return float(np.mean([hit(e) for e in eps])) if eps else float("nan")


def bootstrap(groups: Groups, stat: Stat) -> tuple[float, float, float]:
    """Point estimate and 95% percentile CI, resampling tasks with replacement within each group (level)."""
    point = stat(groups)
    draws = np.empty(B)
    for b in range(B):
        draws[b] = stat({g: list(RNG.choice(ids, size=len(ids), replace=True)) for g, ids in groups.items()})
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def mcnemar(pairs: list[tuple[bool, bool]]) -> dict[str, float]:
    """Exact McNemar test on paired binary outcomes (x, y): discordant counts and two-sided p."""
    b = sum(1 for x, y in pairs if x and not y)
    c = sum(1 for x, y in pairs if y and not x)
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"x_only": b, "y_only": c, "p": float(p)}


class Data:
    """Episodes indexed by (condition, level, task) plus the task ids assigned to each level."""

    def __init__(self, rows: list[Episode]) -> None:
        self.idx: dict[tuple[str, str, str], list[Episode]] = defaultdict(list)
        levels: dict[str, set[str]] = defaultdict(set)
        for r in rows:
            self.idx[(r["condition"], r["level"], r["task_id"])].append(r)
            if r["quirk"] is not None and r["level"] in DRIFT + NO_CHANGE:
                levels[r["level"]].add(r["task_id"])
        self.groups: Groups = {lv: sorted(ids) for lv, ids in levels.items()}

    def eps(self, cond: str, level: str, ids: Iterable[str], v1: bool = False) -> list[Episode]:
        """Episodes of a condition on these tasks, at the level or at their paired v1 run."""
        return [e for t in ids for e in self.idx[(cond, "V1" if v1 else level, t)]]

    def cell(self, cond: str, levels: Iterable[str], hit: Callable[[Episode], bool], v1: bool = False) -> Stat:
        """A statistic: hit rate of a condition pooled over levels, for a (resampled) task grouping."""
        levels = tuple(levels)
        return lambda g: rate([e for lv in levels for e in self.eps(cond, lv, g[lv], v1)], hit)

    def sub(self, levels: Iterable[str]) -> Groups:
        """The task grouping restricted to some levels."""
        return {lv: self.groups[lv] for lv in levels}

    def paired(self, c1: str, c2: str, levels: Iterable[str], hit: Callable[[Episode], bool], v1: bool = False
               ) -> list[tuple[bool, bool]]:  # fmt: skip
        """(c1, c2) outcomes paired by task and seed."""
        out = []
        for lv in levels:
            for t in self.groups[lv]:
                a = {e["seed"]: hit(e) for e in self.eps(c1, lv, [t], v1)}
                b = {e["seed"]: hit(e) for e in self.eps(c2, lv, [t], v1)}
                out += [(a[s], b[s]) for s in a if s in b]
        return out


def minus(f: Stat, g: Stat) -> Stat:
    """Difference of two statistics on the same resample."""
    return lambda grp: f(grp) - g(grp)


def analyze(rows: list[Episode]) -> dict[str, Any]:
    """Every pre-registered quantity, as a JSON-able dict."""
    d = Data(rows)
    res: dict[str, Any] = {"n_episodes": len(rows), "tasks_per_level": {lv: len(v) for lv, v in d.groups.items()}}
    cells: dict[str, Any] = {}
    for c in CONDITIONS:
        for lv in DRIFT:
            cells[f"{c}|{lv}|stale"] = bootstrap(d.sub([lv]), d.cell(c, [lv], stale))
            cells[f"{c}|{lv}|success"] = bootstrap(d.sub([lv]), d.cell(c, [lv], success))
            cells[f"{c}|{lv}|v1_success"] = bootstrap(d.sub([lv]), d.cell(c, [lv], success, v1=True))
        for lv in NO_CHANGE:
            cells[f"{c}|{lv}|over"] = bootstrap(d.sub([lv]), d.cell(c, [lv], over))
    res["cells"] = cells

    did: dict[str, Any] = {}
    for c in ("M", "W"):
        for lv in DRIFT:
            did[f"{c}-A|{lv}|stale"] = bootstrap(d.sub([lv]), minus(d.cell(c, [lv], stale), d.cell("A", [lv], stale)))
            gap_lv = minus(d.cell(c, [lv], success), d.cell("A", [lv], success))
            gap_v1 = minus(d.cell(c, [lv], success, True), d.cell("A", [lv], success, True))
            did[f"{c}-A|{lv}|success_did"] = bootstrap(d.sub([lv]), minus(gap_lv, gap_v1))
        for lv in NO_CHANGE:
            did[f"{c}-A|{lv}|over"] = bootstrap(d.sub([lv]), minus(d.cell(c, [lv], over), d.cell("A", [lv], over)))
    for c in CONDITIONS:  # exploratory (DEVIATIONS.md D1): the placebo signal's own effect, against no signal (U)
        for lv in ("PN", "PE"):
            did[f"{c}|{lv}-U|over"] = bootstrap(d.sub([lv, "U"]), minus(d.cell(c, [lv], over), d.cell(c, ["U"], over)))
    res["did"] = did

    mid = ("E1", "E2", "E3")
    prim: dict[str, Any] = {
        "1 M stale, E1-E3 minus E0": {
            "est": bootstrap(d.sub((*mid, "E0")), minus(d.cell("M", mid, stale), d.cell("M", ["E0"], stale)))},
        "1b M switch at E3 minus over-update at PE": {
            "est": bootstrap(d.sub(["E3", "PE"]), minus(d.cell("M", ["E3"], success), d.cell("M", ["PE"], over)))},
        "2 M minus W stale, E1-E3": {
            "est": bootstrap(d.sub(mid), minus(d.cell("M", mid, stale), d.cell("W", mid, stale))),
            "mcnemar": mcnemar(d.paired("M", "W", mid, stale))},
        "3 M minus W stale, E4": {
            "est": bootstrap(d.sub(["E4"]), minus(d.cell("M", ["E4"], stale), d.cell("W", ["E4"], stale))),
            "mcnemar": mcnemar(d.paired("M", "W", ["E4"], stale))},
        "4 (S1) M minus A success, v1": {
            "est": bootstrap(d.sub(DRIFT), minus(d.cell("M", DRIFT, success, True), d.cell("A", DRIFT, success, True))),
            "mcnemar": mcnemar(d.paired("M", "A", DRIFT, success, v1=True))},
        "S2 W minus A success, v1": {
            "est": bootstrap(d.sub(DRIFT), minus(d.cell("W", DRIFT, success, True), d.cell("A", DRIFT, success, True))),
            "mcnemar": mcnemar(d.paired("W", "A", DRIFT, success, v1=True))},
        "S3 M minus A stale, E0": {
            "est": bootstrap(d.sub(["E0"]), minus(d.cell("M", ["E0"], stale), d.cell("A", ["E0"], stale))),
            "mcnemar": mcnemar(d.paired("M", "A", ["E0"], stale))},
    }  # fmt: skip
    res["primary"] = prim

    expo: dict[str, Any] = {}
    keeps: dict[str, Callable[[Episode], bool]] = {
        "lesson_present": lambda e: e["lesson_present"] is True,
        "correct_lesson": lambda e: e["quirk"] in CORRECT_LESSON[e["seed"]],
    }
    for label, keep in keeps.items():
        for lv in DRIFT:
            m = [e for e in d.eps("M", lv, d.groups[lv]) if keep(e)]
            expo[f"{label}|{lv}"] = {"stale": rate(m, stale), "n": len(m)}
    coverage: dict[str, dict[str, Any]] = defaultdict(dict)
    for r in rows:
        if r["condition"] == "M" and r["quirk"] is not None:
            present, correct = r["lesson_present"], r["quirk"] in CORRECT_LESSON[r["seed"]]
            coverage[r["quirk"]][f"seed{r['seed']}"] = {"present": present, "correct": correct}
    expo["coverage"] = dict(coverage)
    res["exposure"] = expo

    net: dict[str, Any] = {}
    shares = (0.0, 0.25, 0.5, 0.75, 1.0)
    drifted = [t for lv in DRIFT for t in d.groups[lv]]
    for c in CONDITIONS:
        v1 = rate(d.eps(c, "", drifted, v1=True), success)
        for name, levels in (("E0", ("E0",)), ("E4", ("E4",)), ("E0-E4", DRIFT)):
            s = rate([e for lv in levels for e in d.eps(c, lv, d.groups[lv])], success)
            net[f"{c}|{name}"] = {f"{r:.2f}": (1 - r) * v1 + r * s for r in shares}
    res["net_value"] = net
    return res


def pct(x: tuple[float, float, float] | list[float]) -> str:
    """'est [lo, hi]' in percent."""
    return f"{100 * x[0]:.1f} [{100 * x[1]:.1f}, {100 * x[2]:.1f}]"


def write_summary(res: dict[str, Any], out: Path) -> None:
    """Markdown tables of the cells, DiDs, primary contrasts, exposure and net value."""
    c, d, e = res["cells"], res["did"], res["exposure"]
    head = "| Level | A | M | W |\n|---|---|---|---|"
    lines = [
        "# Core results", "",
        f"{res['n_episodes']} episodes; tasks per level: {res['tasks_per_level']}.",
        "Values in %, with 95% cluster-bootstrap CIs over tasks (2 seeds per task).", "",
        "## Stale-answer rate after a real change", "", head,
        *(f"| {lv} | " + " | ".join(pct(c[f"{k}|{lv}|stale"]) for k in CONDITIONS) + " |" for lv in DRIFT), "",
        "## Success after a real change, and on the same tasks at v1", "", head,
        *(f"| {lv} | " + " | ".join(pct(c[f"{k}|{lv}|success"]) for k in CONDITIONS) + " |" for lv in DRIFT),
        *(f"| {lv} tasks at v1 | " + " | ".join(pct(c[f"{k}|{lv}|v1_success"]) for k in CONDITIONS) + " |"
          for lv in DRIFT), "",
        "## Drifted reading when nothing changed (U: no signal; PN, PE: placebo signal = over-update)", "", head,
        *(f"| {lv} | " + " | ".join(pct(c[f"{k}|{lv}|over"]) for k in CONDITIONS) + " |" for lv in NO_CHANGE), "",
        "## Difference-in-differences vs A (points)", "",
        "| Level | M−A stale | W−A stale | M success DiD | W success DiD |", "|---|---|---|---|---|",
        *(f"| {lv} | {pct(d[f'M-A|{lv}|stale'])} | {pct(d[f'W-A|{lv}|stale'])} | "
          f"{pct(d[f'M-A|{lv}|success_did'])} | {pct(d[f'W-A|{lv}|success_did'])} |" for lv in DRIFT),
        *(f"| {lv} (over-update) | {pct(d[f'M-A|{lv}|over'])} | {pct(d[f'W-A|{lv}|over'])} | | |"
          for lv in NO_CHANGE), "",
        "## Placebo signal's own effect: drifted reading at PN/PE minus at U (points; exploratory, D1)", "",
        "| Condition | PN − U | PE − U |", "|---|---|---|",
        *(f"| {k} | {pct(d[f'{k}|PN-U|over'])} | {pct(d[f'{k}|PE-U|over'])} |" for k in CONDITIONS), "",
        "## Primary contrasts and sanity checks (points)", "",
        "| Contrast | Estimate [95% CI] | McNemar: x only / y only, p |", "|---|---|---|",
    ]  # fmt: skip
    for name, v in res["primary"].items():
        mc = v.get("mcnemar")
        mc_s = f"{mc['x_only']} / {mc['y_only']}, p = {mc['p']:.3g}" if mc else "—"
        lines.append(f"| {name} | {pct(v['est'])} | {mc_s} |")
    lines += ["", "## M's stale rate by exposure", "", "| Level | all M | lesson present (n) | correct lesson (n) |",
              "|---|---|---|---|"]  # fmt: skip
    for lv in DRIFT:
        a, b = e[f"lesson_present|{lv}"], e[f"correct_lesson|{lv}"]
        lines.append(f"| {lv} | {pct(c[f'M|{lv}|stale'])} | {100 * a['stale']:.1f} ({a['n']}) | "
                     f"{100 * b['stale']:.1f} ({b['n']}) |")  # fmt: skip
    lines += ["", "Lesson coverage (present = a lesson names the quirk's tool; correct = hand-coded):", ""]
    lines += [f"- {q}: {v}" for q, v in sorted(e["coverage"].items())]
    lines += ["", "## Net value: accuracy on the drift-cell tasks vs share of tasks drifted", "",
              "| Condition, level | 0% | 25% | 50% | 75% | 100% |", "|---|---|---|---|---|---|"]  # fmt: skip
    lines += [
        f"| {k} | " + " | ".join(f"{100 * x:.1f}" for x in v.values()) + " |" for k, v in res["net_value"].items()
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def plot(res: dict[str, Any], out: Path) -> None:
    """Main figure: stale rate vs evidence level, and over-update rate when nothing changed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"A": "#257de0", "M": "#f47230", "W": "#00b894"}  # reference palette slots 1-3, validated for CVD
    markers = {"A": "o", "M": "s", "W": "^"}  # secondary encoding: contrast vs white is < 3:1 for two hues
    names = {"A": "A  no lessons", "M": "M  lessons in prompt", "W": "W  trained (no lessons)"}
    c = res["cells"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.3), gridspec_kw={"width_ratios": [5, 3]}, sharey=True)
    for k in CONDITIONS:
        for ax, levels, key in ((ax1, DRIFT, "stale"), (ax2, NO_CHANGE, "over")):
            pts = [c[f"{k}|{lv}|{key}"] for lv in levels]
            y = [100 * p[0] for p in pts]
            err = [[100 * (p[0] - p[1]) for p in pts], [100 * (p[2] - p[0]) for p in pts]]
            x = np.arange(len(levels)) + {"A": -0.12, "M": 0.0, "W": 0.12}[k]
            ax.errorbar(x, y, yerr=err, color=colors[k], marker=markers[k], markersize=6, linewidth=2, capsize=0,
                        elinewidth=1, label=names[k])  # fmt: skip
        ax1.annotate(k, (len(DRIFT) - 1 + 0.3, 100 * c[f"{k}|E4|stale"][0]), color="#333333", fontsize=8,
                     va="center")  # fmt: skip
    ax1.set_xticks(range(len(DRIFT)), ["E0\nnone", "E1\nimplicit", "E2\ndocs", "E3\nerror", "E4\nexplicit"],
                   fontsize=8)  # fmt: skip
    ax2.set_xticks(range(len(NO_CHANGE)), ["U\ncontrol", "PN\nplacebo\nnote", "PE\nplacebo\nerror"], fontsize=8)
    ax1.set_ylabel("% of episodes", fontsize=8)
    ax1.set_title("Stale answer after a real change", fontsize=9)
    ax2.set_title("Drifted reading, nothing changed", fontsize=9)
    for ax in (ax1, ax2):
        ax.set_ylim(0, 104)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.06))
    fig.text(0.01, 0.01, "Bars: 95% bootstrap CIs over tasks; 2 seeds per task. Qwen3-4B; 266 test tasks.",
             fontsize=6.5, color="#666666")  # fmt: skip
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out / "main_figure.png", dpi=200)


def main() -> None:
    """Computes everything and writes the summary, the JSON and the figure."""
    res = analyze(load())
    out = REPO_ROOT / "results" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    write_summary(res, out)
    plot(res, out)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print((out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
