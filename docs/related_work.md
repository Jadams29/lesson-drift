<!-- docs/related_work.md -->
# Related work and novelty check (2026-12-10)

**Method:**
- A background research agent searched and checked each paper's page.
- Claude then personally checked the existence, titles and dates of the 5 closest papers via the arXiv API (marked
  ✔︎), and read the abstracts of the 3 closest (marked ✔︎✔︎).
- Everything else is as reported by the agent, from the papers' own pages.

## Verdict
- **(a) Self-written agent memory goes stale under environment drift: already established**, mostly in 2026 preprints.
  - StaleWorld (Ren & Zhang, 2026) reports stale answers on 100% of drifted answer episodes with prior memory.
  - TEPA (Zhou et al., 2026) shows stale memory scoring below no memory under reversal.
  - So our M-vs-A result at E0 is a **replication / manipulation check, not a finding**.
- **(b) Memory vs. weights when new evidence conflicts with learned behaviour: no study found.**
  - Closest: Tu (2026), a pre-registered memory-vs-LoRA-distillation study in embodied control, with **no drift**. It
    found distillation into weights added nothing detectable (+1 pp, n.s.).
- **(c) Graded evidence-of-change levels: no agent study found.**
  - Prior work treats drift as silent vs. announced.
  - StaleWorld notes that prior memory frameworks assume an explicit change trigger.
- **Our contribution therefore rests on two things:** the weights arm (W), and the evidence gradient (E0–E4).

## Closest papers
| Paper | Link | Relation |
|---|---|---|
| ✔︎✔︎ Ren & Zhang 2026, *When Nothing Announces the Change: Derivation-Certificate Memory under Silent Environment Drift* (StaleWorld) | arxiv.org/abs/2611.40585 | **Closest.** Tool agents (AppWorld), silent API/DB drift, per-task DiD, stale answers. Memory only; no weights arm; silent drift only. |
| ✔︎✔︎ An, Im, Hwang 2026, *When Knowledge Goes Stale: Evaluating and Repairing Externalized Knowledge in GUI Agents under Environment Drift* (WebArena-Drift) | arxiv.org/abs/2612.11614 | Same framing in GUI agents; ~¼ of memories stale; repair by re-exploration. Memory only. **Title nearly identical to ours.** |
| ✔︎✔︎ Tu 2026, *Externalise the Memory: A Pre-Registered Study of Where an Embodied Agent's Experience Should Live* | arxiv.org/abs/2610.30478 | Memory vs. LoRA distillation, no drift. Weights +1 pp (n.s.); retrieval +34 pp. Distillation seemed to transfer unconditional ("marginal") corrections but not situation-specific ones. **Main risk for our W arm.** |
| ✔︎ Zhou et al. 2026, *TEPA: Revoking Stale Memories for Conflict-Robust Language Agents* | arxiv.org/abs/2608.07429 | Under full reversal, append-only memory (0.210) < no memory (0.309); revocation 0.950. |
| ✔︎ Chao et al. 2026, *STALE: Can LLM Agents Know When Their Memories Are No Longer Valid?* | arxiv.org/abs/2605.06527 | Implicit conflicts (≈ our E1): models retrieve the update but fail to act on it. User memories, not tools. |

## Other relevant work (as reported by the literature agent)
- **Memory-staleness methods:**
  - GLOVE (Yin & Du 2026, arXiv 2601.19249);
  - ScrambleToolBench (Toh et al. 2026, 2608.02358), with undocumented, drifting tools;
  - Skill Drift (Fan et al. 2026, 2605.10990), with a no-drift false-alarm control.
- **Name clash:** "Memory-Induced Tool-Drift" (Dabas et al. 2026, 2605.24941) uses "tool-drift" to mean the agent's
  calls drifting, so define our term explicitly.
- **Knowledge conflicts:**
  - Longpre et al. 2021 (EMNLP), entity-based conflicts;
  - Xie et al. 2024 (ICLR), *Adaptive Chameleon or Stubborn Sloth*: coherent counter-evidence is accepted, while mixed
    evidence triggers confirmation bias;
  - Xu et al. 2024 (EMNLP survey). Terms: our M arm is an **inter-context** conflict (lesson vs. tool output), our W
    arm a **context–memory** conflict;
  - Naphade 2026 (2601.06189): order and repetition effects in how evidence is weighed.
- **API updates:**
  - CodeUpdateArena (Liu et al. 2024, 2407.06249): prepending update docs doesn't help open code models;
  - Ashik et al. 2026 (2604.09515): structured docs only partly fix API-update conflicts.
- **Memory vs. weights, static:**
  - Ovadia et al. 2023/24 (2312.05934): RAG beats fine-tuning for knowledge injection;
  - Lampinen et al. 2025 (2505.00661): in-context learning generalizes more flexibly than fine-tuning, and adding
    reasoning traces to fine-tuning data helps;
  - Gekhman et al. 2024 (EMNLP): fine-tuning on new knowledge is slow and raises hallucination.
- **Agent memory foundations:**
  - Reflexion (Shinn et al., NeurIPS 2023);
  - ExpeL (Zhao et al., AAAI 2024);
  - Hu et al. 2026 (2604.27003);
  - Xu, Dai, Zhang 2026, position paper (2604.27707);
  - Li et al. 2026 taxonomy (2610.29357).
- **Unverified, to check if time allows:** "Benchmarking Reference-Free LLM Agent Robustness Under Schema, Policy, and
  Toolset Drift" (IEEE 2026). It reportedly separates drift with and without a manifest, which is close to our
  evidence levels.

## Draft related-work paragraph
> Recent work shows that agents' stored experience goes stale under environment drift, in web UIs (An et al., 2026),
> AppWorld APIs and databases (Ren & Zhang, 2026) and controlled reversals (Zhou et al., 2026), and proposes ways to
> repair or revoke it. These works keep experience in external memory and treat drift as silent or announced. We ask
> whether the substrate matters: we compare the same self-written lessons held in the prompt and distilled into the
> weights, across a graded scale of evidence that a tool changed, connecting agent memory to the knowledge-conflict
> literature (Longpre et al., 2021; Xie et al., 2024; Xu et al., 2024).

## Implications for the plan
Status 2026-12-10: items 1, 3, 4, 6 adopted in `PLAN.md`; 2 is in gate P2-W; **5 (rename) still open**.

1. **Placebo cells:** show change signals when nothing changed, to measure over-updating (false alarms). This separates
   "trusts evidence" from "ignores its lessons". From Skill Drift and StaleWorld's noise controls.
2. **W risk (Tu 2026):** gate P2-W is essential. Our quirks are mostly unconditional per-tool rules, the kind Tu found
   *do* transfer. Fallback if P2-W fails: include reasoning traces in the fine-tuning data (Lampinen et al.).
3. **Log "noticed" separately from "acted":** per STALE.
4. **Keep the evidence position fixed within each level:** per Naphade, order effects.
5. **Rename the study:** "When Lessons Go Stale" collides with An et al. (Dec 7, 2026).
6. **Report S3 (stale harm at E0) as a replication of StaleWorld and TEPA**, not a finding.
