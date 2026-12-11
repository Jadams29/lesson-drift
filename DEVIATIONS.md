# DEVIATIONS — changes after the preregistration (commit 2def81e)

## D1 (2026-12-11, analysis): baseline for over-updating at U

**What was pre-registered.** `over_update_gold` is defined only at the placebo levels (PN, PE): an episode there is
`over_updated` if it gives the drifted reading although nothing changed. At U (no change, no signal) the drifted
reading is graded `other_wrong`, so U's over-update rate is 0 by construction.

**Why that is not enough.** U is the natural baseline for the placebo cells: it shows how often a condition gives the
drifted reading with no signal at all. A's v1 success on the drift-cell tasks is only about 21%, i.e. A's default
reading is mostly the drifted one, so A's "over-updating" at PN/PE (71–73%) is largely its default and not a response
to the placebo signal.

**What we added.** `scripts/analyze.py` re-grades each U, PN and PE episode's final answer against the drifted reading
(`oracle.answer_under(..., drifted=True)`, the same function that defines `over_update_gold`). At PN and PE this
equals the pre-registered `over_updated` label in every episode (checked: 139 of 139). At U it gives the baseline. We
report the drifted-reading rate at U, PN and PE, and, as an **exploratory** contrast, PN − U and PE − U per condition
(cluster bootstrap as pre-registered). No pre-registered quantity changed; the primary contrasts are unaffected.

## D2 (2026-12-11, trajectory coding): second coder is a model, not the applicant

**What was pre-registered.** Two independent coders, the applicant and Claude, blind to each other's labels
(`materials/coding_scheme.md`).

**What changed.** At the applicant's request, the applicant did not code. Coder 1 is a Claude (Opus) subagent; coder 2
is a separate Claude **Sonnet** subagent (a different model, for more independence). Each saw only the coding scheme
and the blind sheet (`results/coding/sheet.md`), never the other's labels or the outcome key, and both got the same
instructions. Disagreements are resolved by a third reading (Claude), recorded per item.

**Consequence.** Cohen's κ here measures agreement between two models of the same family, which can share blind spots;
it is weaker evidence of reliability than human–model agreement. The report says so.
