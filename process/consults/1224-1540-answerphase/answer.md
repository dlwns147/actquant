# E-0194 — The missing cost of finishing

**My view:** HX1017 may be good because it selectively shortens the lifetime of reasoning state while preserving the state needed to complete a structured answer. F1 optimizes only the first effect. I would test a second, independently measured constraint before committing to dynamic widths.

## 1. Mechanism and cheapest discriminating test

I suspect the recurrent state represents unfinished obligations. During reasoning, these include unresolved alternatives and checks worth revisiting. During answer generation, they include an open string, an incomplete object, and a required field still to come. Accelerated forgetting weakens both. This helps escape repeated deliberation and makes a locally plausible ending attractive prematurely.

Steps 29–32 support this interpretation. Preserving the prompt did little. Restricting E77 forgetting to thinking recovered 34.5 ZebraLogic points in the exact state. The mechanism can therefore operate without rounding noise.

**Cheapest test:** On identical teacher-forced answer prefixes, compare three continuations of the state from the same F1 boundary state.

- Exact writes.
- Exact writes with F1’s measured old-content coefficient \(a\) alone.
- Real F1 writes.

Measure the change in the logit margin of premature termination against required continuation at structural decisions. Include ordinary answer tokens as controls. No free generation or grading is necessary.

I predict the second arm reproduces a substantial, directionally consistent fraction of the third arm’s structural margin loss. If it does nothing while real F1 damages structural decisions, I would abandon the simple forgetting account for F1. Step 43 alone cannot distinguish these mechanisms because exact writes remove both effects.

## 2. The missing accuracy-free quantity

I would measure **loss of required-continuation margin**.

Use fresh, non-benchmark calibration prompts requesting multi-part structured responses. Include JSON with a long explanation followed by mandatory fields, nested lists, and prose with required successive sections. Generate exact-model reasoning and answers. Vary field names, order and explanation length. Retain structurally valid traces without checking semantic correctness.

Teacher-force the complete traces. Score only positions after `</think>` where the next structural action discharges an outstanding obligation. Examples include closing an explanation string, opening the next required field, continuing a list, and starting a required subsequent section. Exclude value tokens. Define legal continuation and premature-ending token sets from the template and tokenizer.

At each position measure

\[
m_t=\operatorname{LSE}_{v\in C_t}z_v-
    \operatorname{LSE}_{v\in S_t}z_v.
\]

Here \(C_t\) contains valid structural continuations and \(S_t\) contains premature closures, EOS or incompatible transitions. Include failure to close a string by treating continued prose as the competitor at its intended boundary.

Use the existing gradient machinery and uniform-map write laws to estimate each head-width option’s signed change \(\delta m_{thb}\). My allocation cost is

\[
A_{hb}=\mathbb E_t[(-\delta m_{thb})_+].
\]

Average within each trace first. Validate the additive approximation by replaying complete candidate plans.

**Rule without a fitted weight:** Compute the minimum-Eq.8-damage plan \(P_D\) from the independent table. Maximize \(E\) under the existing byte and damage constraints, adding

\[
A(P)\le A(P_D).
\]

This has a feasible reference, uses no HX1017 information, and allows beneficial forgetting wherever it is structurally cheap. Report how much \(E\) survives.

## 3. Fixed versus changing widths

My preference is to establish the fixed rule first. A fixed plan sacrifices some reasoning benefit if the same heads serve incompatible roles. Switching sacrifices information when narrowing heads, cannot restore previously discarded information when widening, and incurs conversion overhead.

The deciding experiment is a paired \(2\times2\) crossing of F1 and the independently constructed answer-protecting plan across thinking and answering. Include actual state conversion at `</think>`, equal resident bytes, and identical boundary histories within each thinking arm. Measure conversion latency separately.

Choose switching if F1→protected retains F1's closing advantage and materially beats both fixed plans on completed structured answers. Step 43 supplies an approximate upper bound on recoverability.

## 4. Nearest work

- [RTAQ, 2611.37751](https://arxiv.org/abs/2611.37751) protects termination-sensitive experts under a bit budget. [ConciseQuant, 2612.24291](https://arxiv.org/abs/2612.24291) penalizes directional reflection shifts at matched prefixes. Both are close to the proposed measurement principle.
- [ThinKV, 2510.01290](https://arxiv.org/abs/2510.01290) adapts KV precision and eviction by thought importance. An exact precedent for equal-byte recurrent-state width switching at `</think>` is **not checked**.

## 5. What is overclaimed

- **The 77 failures contain zero assessable solutions.** `readF1b.py` skips cell comparison in all three failure branches. Correct underlying cells remain unestablished.
- I independently counted 46 broken JSON and 28 missing-solution failures for F1, versus 10 and 1 for F0 before continuation. Caps were 52 versus 46. The structural difference is substantial.
- F0 versus F1 changes the option set and placement simultaneously. Equal aggregate damage does not identify excess \(E\) as causal.
- KX establishes near-sufficiency for the compensation effect in the exact \(a\)-only experiment. KC excludes 63 heads, whereas KX includes 61. Zero crossing itself awaits KZ/KO. The gain is already eight points by 8K, so late accumulation is plausible, not established.

**The central prediction is that heads valuable for ending reasoning differ in their cost to answer completion.** If measured independently, that difference could explain HX1017 and produce its equal without inheriting its widths.