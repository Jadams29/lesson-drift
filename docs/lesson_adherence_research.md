# docs/lesson_adherence_research.md

# Why correct lessons lose to explicit docs and field names (literature pass, 2026-12-10)

Prompted by the correct-lessons diagnostics (`results/diag_*`): Qwen3-4B and Qwen3-8B follow correct lessons where
the tool docs are silent (Q-date, ID format: 5/5) and ignore them where the lesson contradicts a doc sentence or a
field name (Q-order, Q-lead, Q-qty: 0–1/5). Gathered by a research subagent; [V] = abstract checked this session,
[M] = cited from memory, **re-verify before citing in the report**.

## Evidence
- **Small models cannot override semantic priors in context.** Wei et al., *Larger LMs do ICL differently*,
  arXiv 2303.03846 [V]: small models cannot follow flipped labels; instruction tuning increases prior reliance.
  Replicated on Llama 3B–70B, arXiv 2405.19592 [V]. *Semantic Anchors … Why Small LLMs Cannot Flip Their Labels*,
  arXiv 2511.21038 [V]: semantic override rate 0 for 1–12B open models under few-shot prompting.
- **"Strong prior" failure on in-context redefinitions:** Inverse Scaling, *Redefine* task, arXiv 2306.09479 [V];
  chain of thought helps large models, arXiv 2211.02011 [V].
- **Conflict resolution between instruction sources is weak and superficial:** IHEval, arXiv 2502.08745 [V]: best open
  model resolves 48% of conflicts; no improvement with size. Instruction hierarchy (tool outputs = lowest privilege),
  arXiv 2404.13208 [M]; StruQ 2402.06363, SecAlign 2410.05451 [M]. Not confirmed that Qwen3 has such training.
- **Tool descriptions steer behaviour strongly:** arXiv 2505.18135 [V] (description edits change usage up to 10×,
  incl. Qwen2.5-7B); BiasBusters arXiv 2510.00307 [V].
- **What helps:** state-conditioned, retrieved guidelines (AutoGuide, arXiv 2403.08978 [V]) over all insights in the
  prompt (ExpeL 2308.10144 [M]); rewriting tool docs from experience (DRAFT, arXiv 2410.08197 [V]; EASYTOOL
  2401.06201 [M]; ToolObserver, arXiv 2602.15197 [V]); counterfactual demonstrations and opinion-framed prompts
  (arXiv 2303.11315 [V]); memories are copied by surface similarity (arXiv 2505.16067 [V]).
- **Self-correction without external feedback fails** (Huang et al., arXiv 2310.01798 [M]), matching reflections that
  restate the docs.
- **Gap:** no paper found on agent self-memory under doc/field-name conflict for small open models; our pattern
  (gap → followed, contradiction → ignored) appears to be a reportable finding.

## Ranked changes suggested
1. Patch the conflicting doc sentence itself (DRAFT-style) — likely to work, but it is doc editing, not memory.
2. Remove the cue in the result (rename keys / annotate items) — architecture change.
3. Make the agent state the applicable lesson before acting ("Applicable lesson: L2 → items[0]"); also try 8B with
   thinking on.
4. One counterfactual few-shot example of a lesson overriding a doc claim.
5. Explicit precedence statement ("lessons override docs") — weakest evidence; cheap null-result ablation.

Our own redesign (quirks as undocumented gaps, neutral field names; applicant decision 2026-12-10) removes the
explicit contradiction, i.e. a version of 1+2 applied to the environment rather than to the lessons.
