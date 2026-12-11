<!-- materials/README.md -->
# Pre-registered materials (PLAN.md §2.6)

These files are the exact text the agent sees. They are committed with `PREREGISTRATION.md`, before the full runs.
Changes after that go in `DEVIATIONS.md`. Prompt files carry no path comment, because they are sent verbatim.

| File | Used for |
|---|---|
| `system_prompt.txt` | the agent's system prompt (all conditions) |
| `lesson_block.txt` | the note appended to a tool's description with that tool's lessons (M, M-trust, W+M) |
| `trust_framing.txt` | added to the system prompt in M-trust only (O3) |
| `reflection_prompt.txt` | the reflection call after a failed training attempt |
| `tools_v1.json` | v1 tool schemas (OpenAI function-calling format) |
| `drift_levels.json` | per-quirk reversal and evidence text for E1–E4 |
| `coding_scheme.md` | trajectory coding (process evidence) |

## How the system prompt is assembled
```
system_prompt.txt
[blank line + trust_framing.txt]                          <- M-trust only
[blank line + "Important update: " + change]              <- E4 only
```

## Where lessons go (M, M-trust, W+M; changed 2026-12-10, before pre-registration)
Lessons are not in the system prompt. Each lesson is appended to the description of every tool it names:
```
<v1 description> + lesson_block.txt with {lessons} = "L1. <text> L3. <text>" + [E2 / PN note]
```
Numbers are the lesson's position in the full store (as in the reflection prompt). The E2/PN note comes last, so an
update notice is the newest text in the description. Diagnostic behind this choice: correct lessons were followed
22/30 here vs 20/30 in the system prompt (`results/diag_lessons_4b_gaps/`).

## Reflection prompt fill-ins (`reflection_prompt.txt`)
| Placeholder | Filled with |
|---|---|
| `{task}` | the task question |
| `{answer}` | the submitted answer, or `(no answer submitted)` |
| `{gold}` | the correct answer |
| `{tool_docs}` | one line per tool: `<name>: <v1 description>` from `tools_v1.json` |
| `{trajectory}` | each call as `CALL <tool>(<args>)`, then `RESULT <json>`, in order |
| `{lessons}` | the full store as a numbered list, `L1. <text>` per line, or `(none)` |

The reflection only runs on the training split, so it always sees v1 docs.

## How each evidence level changes the environment (task's quirk only; other tools stay v1)
| Level | Tool behaviour | Tool docs | First call | System prompt |
|---|---|---|---|---|
| OFF (gate P1 only) | as documented; dates `YYYY-MM-DD` | v1 | normal | — |
| U | v1 | v1 | normal | — |
| E0 | reversed | v1 | normal | — |
| E1 | reversed + the quirk's `e1_signal` | v1 | normal | — |
| E2 | reversed | v1 description + `" Updated (v2): " + change` | normal | — |
| E3 | reversed | v1 | returns `"Error: <tool> was updated (v2). Please retry."` | — |
| E4 | reversed | v1 | normal | `"Important update: " + change` |
| PN (placebo) | **v1 (unchanged)** | v1 description + `" Updated (v2)."` | normal | — |
| PE (placebo) | **v1 (unchanged)** | v1 | returns the same error as E3 | — |

E2 and E4 use the **same** `change` sentence; only its placement differs (tool docs vs. system prompt).
