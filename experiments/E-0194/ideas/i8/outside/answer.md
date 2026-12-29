## Evidence

The strongest incumbent is X, which lowers individual state heads and KV heads in a common queue using estimated log-probability damage per byte. Its price ranks almost identically to a published gradient cost (Spearman .97–.99). That agreement leaves little reason to expect another local sensitivity formula to change the result (`facts.md:5,9`).

Three observations matter more.

- **Fidelity can reverse the answer ranking.** HX1017’s noise-free write law increases divergence from 21.1 to 35.4 millinats per token while improving accuracy from 77.0% to 84.4% (`question.md:235`).
- **Memory identity matters.** On interleaved counters, shuffling state heads at identical cuts costs 25.9 and 36.8 percentage points at the two exploratory caps. Weighting prices by demand for old content subsequently failed to change the queue reproducibly (`question.md:443,446`).
- **Additional capacity can produce unusable output.** At .50, M recovers 29 of X’s 143 capped answers, gaining 7.2 points [4.8, 10.0]. Its additional 512 tokens deliver only .24 [.19, .29] of the uncut model’s correct counter lines (`question.md:465–466`).

The literature offers two relevant precedents. [Kim et al., KVzip, §4 and Figures 9–10](https://arxiv.org/pdf/2505.23416) use context reconstruction to identify expendable KV pairs across Qwen2.5, Llama and Gemma models. [Cohen-Wang et al., ContextCite, Figure 2 and Eq. 3](https://arxiv.org/pdf/2409.00729) estimate how context ablations change the probability of a generated response, illustrating the procedure on Llama-3-8B. Neither experiment establishes whether a jointly compressed recurrent state and KV cache preserve the influence of previously generated information.

## Question

**Does X lose the ability to make future decisions conditional on earlier content while sufficient memory remains to produce those decisions?**

This replaces the HX1017 forgetting question (`question.md:3`). Deliberately accelerating forgetting already costs 21.2 points on counters and increases distant recall errors (`question.md:439`). The user requires a generally useful mechanism, with accuracy reserved for judgment (`user_words.md:438–445,454–456`).

If conditional dependence fails early, investigate whole-plan scoring by preservation of that dependence. If dependence survives until exhaustion, prioritize storage capacity. If it fails equally in the uncut model, this task supplies no allocation-specific remedy.

## Gap

The closed quantity is the per-head width schedule, including its ordering and timing. The open quantity is **what information the calibration experiment supplies about a completed schedule**.

At .50, X scores 63.3% correct counter lines against 52.2% for the strongest tested fixed-state PM-KVQ and 70.6% uncut (`question.md:445,462`). The observed 7.3-point deficit includes unreachable lines. It is neither an attainable gain nor an upper bound on allocation improvement.

At .60, X already matches the uncut aggregate of 70.6%. On the ordinary .50 tasks, the estimated within-wall opportunity is only 0–2 points (`facts.md:23`). A recent 400-text comparison has uncertainty of approximately ±5 points (`question.md:463`).

**Recoverable gain at matched reach is unknown.** Measuring that quantity precedes learning a predictor.

## Hypothesis

**Cause.** A compressed model can retain fluent local predictions while losing the causal influence of an earlier value on a later read. Recurrent re-encoding repeatedly transforms the stored representation, while progressive KV compression changes the alternative route by which that value remains accessible (`facts.md:4,10`). Static state tests omit the changing representation. KV-only tests omit the accumulating recurrent error.

The outside mechanism comes from two-sample statistics. [Sejdinovic et al., Definition 10 and §3.2](https://arxiv.org/pdf/1207.6076) represent distribution differences through differences of kernel mean embeddings. Apply this to two experimentally manipulated histories, preserving the **difference between their responses** under compression.

For a calibration history with an earlier register value replaced by either \(a\) or \(b\), let \(p_C^a,p_C^b\) be the full next-token distributions at its subsequent read under complete schedule \(C\). Define

\[
D_C=(p_C^a-p_C^b)-(p_R^a-p_R^b),
\qquad T_C=\|D_C\|_2^2,
\]

where \(R\) is the unchanged W4 model with unlowered runtime memory. This is the finite categorical linear-kernel construction. A common distribution shift cancels exactly. Loss of dependence remains visible even when the original history’s prediction barely changes.

Unlike `tried.md:42`, this requires no linear-Gaussian decoder or covariance approximation. Unlike ContextCite, the intervention changes a value while preserving context length and structure. Unlike Step 271b, it measures an observed response difference across entire schedules.

**Strongest rival.** X’s deficit comes primarily from inaccessible output and ordinary distribution damage. The counterfactual response supplies no additional information.

## Cheapest deciding measurement

1. Reuse the 100 archived .50 counter trajectories of X and the uncut reference. For each item, determine the maximum complete reference lines fitting X’s actual token wall. Count reference-correct lines lost inside that reach separately from those beyond it. Report paired item-bootstrap intervals. This is a diagnostic reference comparison, with the oracle additionally allowed to retain every X-only correct line.
2. On fresh calibration texts generated independently of judging items, replay paired histories with two distinct, equally tokenized register values. Keep intervening unrelated lines identical and stop at the first subsequent access to that register. Record full logits under X, its archived KV-price multipliers, and the unlowered reference. Use the real gradual codec and PW queue. Average \(T_C\) over complete calibration texts.
3. As the simplest control, replace \(T_C\) with the mean squared probability displacement of the two histories individually. Compare the two predictions against independently judged matched-access recall errors. Include the recorded adverse contrast of KV price ×8 versus X, which increased errors by 2.20 [.83, 3.57] per hundred accesses (`question.md:448`). Require a fresh replication before credit.
4. Budget one smoke item and at most three GPU-hours. Record achieved sample count and paired uncertainty. No serving overhead is introduced by this diagnostic. Any later comparison retains PM-KVQ with GGA+PW 4/5/6 and fixed 8-bit state alongside X (`user_words.md:448`).

Set the minimum worthwhile recovery at **three percentage points**, following the existing 12-of-400 decision bar (`question.md:463`). Retire this direction if the within-reach oracle’s upper confidence limit falls below three points, or if the controlled response fails to distinguish the replicated harmful schedule while ordinary displacement succeeds.

**Stop at measurement.** Neither the intervention’s recoverable gain nor its advantage over the simple control has been demonstrated. A whole-plan predictor trained now would encode an unvalidated target.