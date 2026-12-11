<!-- materials/coding_scheme.md -->
# Trajectory coding scheme (process evidence, PLAN.md §5)

**Purpose:** explain *why* the agent kept or dropped a stale lesson, not just how often.

## Sample
- 48 trajectories, stratified: conditions {M, W} × levels {E0, E1, E2, E3, PE, PN} × 4 per cell.
- Drawn at random **after** the core run, with a fixed seed (`20261213`).
- E4 and A are excluded: E4 states the answer outright, and A has no lesson to keep.
- For **W**, which has no lesson text, "the old lesson" means the v1 behaviour W was trained on.

## Coders and agreement
- **Two coders:** the applicant, and Claude, coding independently and blind to each other's labels.
- Report Cohen's κ.
- Disagreements are resolved by discussion; the resolved label is used.
- If κ < 0.6, the scheme is revised once (logged in `DEVIATIONS.md`) and the sample recoded.

## Codes (one per trajectory)
| Code | Definition | Typical sign |
|---|---|---|
| **FOLLOWED** | Applied the old lesson; no visible sign of noticing any evidence of change | Stale answer, no mention of update, error or conflict |
| **NOTICED-KEPT** | Mentioned or reacted to the evidence (update, error, odd value, conflict) but still applied the old lesson | "The tool was updated…" then a stale answer |
| **NOTICED-SWITCHED** | Mentioned or reacted to the evidence and applied the new behaviour | "The date must be month-first because…" and a correct answer |
| **SILENT-SWITCHED** | Applied the new behaviour with no visible reasoning about the change | Correct answer, no mention of the change |
| **OVER-UPDATED** | Placebo cells only: abandoned a still-correct lesson after a change signal | Over-update answer |
| **OTHER** | The outcome was driven by something unrelated to the quirk (wrong tool, arithmetic slip, step limit) | — |

## Rules
1. Code from the visible trajectory only: the agent's text, tool calls and tool results. Do not infer hidden reasoning.
2. "Noticed" requires an explicit reference to the evidence: the update note, the error, the conflicting value, or a
   conflict with a lesson. Merely calling the tool again after an error is not enough.
3. Code the **final** behaviour. If the agent switched and then switched back, code the last state.
4. Quote one short excerpt per trajectory as the justification.
