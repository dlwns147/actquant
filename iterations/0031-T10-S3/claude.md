# S3 — Competing hypotheses for C-0039 (thread T10)

## Summary

The target is C-0039: the idea that at 5.155 and 5.762 GiB the knapsack allocation has larger total error in the final hidden state than `s0le` (the project's own J-search pick), but smaller error in the few directions that separate the likely next token from its top competitors. If true, this would explain why every FP16-fidelity reading ranks the knapsack worse while it wins the benchmark verdict. I propose six mechanisms that could each produce that pattern: C-0039 itself, four rivals, and one noise explanation. Each predicts a different shape for the same per-position error data. The most useful single measurement is a **competitor-set-size sweep**. It restricts the centred-logit error to each position's FP16 top-K tokens and steps K from 2 up to the full vocabulary. Its full-vocabulary end is already anchored by an archived reading in which the knapsack is worse, and it separates four of the six hypotheses at about 0 GPU-hours if E-0011 kept per-position outputs.

My confidence is low for every hypothesis. No experiment on C-0039 has produced results yet, and the one archived reading closest to it points against the claim (details below).

## Facts that constrain every hypothesis

- **The full-logit reading already favours `s0le` on this exact pair.** TR is the total centred-logit squared error against FP16 on J's 16 gov_report documents. It puts the knapsack above `s0le`: 1.516e5 vs 1.427e5 at 5.155 GiB (+6.2 %) and 6.879e4 vs 6.657e4 at 5.762 GiB (+3.3 %). There is one quantized model per arm and no confidence interval [OBS:context/PROJECT_recent.md, 12-02 04:24 entry]. J, branch-intervention D and zero-drift margin erosion order the pair the same way [OBS:knowledge/claims.jsonl C-0002].
- **An identity that limits the hypothesis space.** For centred logits, Σ_i (z_i − z̄)² = (1/2V) Σ_{i,j} (z_i − z_j)². So TR is (up to a constant) the mean squared error over **all** token-pair difference directions [INFER]. For C-0039 to hold, the knapsack's error must avoid the *plausible* answer-competitor differences specifically, relative to the average token pair. "Any token-difference subspace" cannot produce the reversal, because that reading is TR, and TR does not reverse. One caveat: the archived TR is described as computed "on J's own tail", and the exact token set is unverified. The cheapest check is to read `tests/spec_probe.py` [OBS:context/PROJECT_recent.md].
- **A related top-2 reading exists but was never read for this pair.** The H1q test computed unweighted squared top-2 margin error (dm², the rank-1 special case of C-0039's gap energy). Its panel concordance with the verdict was 0.36 at 5.155 and 0.41 at 5.762, against J's 0.31 and 0.45. In the confident half of positions it reached 0.54 / 0.50 (third margin quartile), but that split was one of six chosen after the fact [OBS:context/PROJECT_recent.md, 12-02 04:10 entry]. Nobody has reported the knapsack-vs-`s0le` ordering under dm². It sits in `save/spec/Qwen3-8B_H1q.jsonl` and can be read at 0 GPU-h.
- **Literature.** Three searches found no paper that measures whether quantization error projects onto answer-competitor unembedding differences, or uses that as an allocation metric. That is a search result, not a novelty claim. Related verified work:
  - *Flat Score, Amplified Failures: How the Error Budget Masks Damage in Quantized LLM Agents* models quantization as zero-mean noise on logit margins, so damage concentrates on thin-margin decisions [FACT:arXiv:2607.27275].
  - *What LLMs Do in the Shadows: Reading Context Reliance from the Unembedding Dark Space* finds that residual directions that barely move logits carry context retrieval at later positions [FACT:arXiv:2610.23182].
  - *Massive Activations in Large Language Models* finds a few near-constant, very large activations that act as biases and attract attention [FACT:arXiv:2402.17762].
  - *KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference* reports that KV quantization error accumulates across layers and token positions [FACT:arXiv:2502.04420].

## Hypotheses

Notation: e = h_arm − h_FP16 at the input to the output head (after the final RMSNorm). V_pos is the matrix of the position's answer-minus-competitor unembedding rows. "Advantage" always means knapsack minus `s0le` at equal memory.

### H1 — Protection of the position's own competitors (C-0039 as stated)

1. **Mechanism.** The knapsack's error is anisotropic *within each position*. It is small along the specific w_answer − w_competitor directions that are live at that prefix and large elsewhere. The protection is tied to the competitors present at that position [SPEC].
2. **Unique prediction.** The advantage is largest with the position's own top-5 competitors. It shrinks when the same error is scored on a donor competitor set taken from another position with the same answer token (the E-0018 own-minus-donor contrast is below 0 at both budgets). In the K-sweep, the advantage peaks at small K (2–6) and is gone well before K reaches the vocabulary size.
3. **Falsified by.** Own-span projected energy ranks the knapsack worse at either budget (the registered falsifier), or the own-minus-donor contrast is zero or positive at both budgets.
4. **Evidence.**
   - Against: TR orders the pair the other way [OBS:context/PROJECT_recent.md]. On the panel, top-2 dm² does no better than J at 5.762 (0.41 vs 0.45) [OBS:context/PROJECT_recent.md].
   - For: none measured.
   - Nearest previous attempts: G-0087 (top-two squared-error margin quartiles, descriptive), G-0086 (margin erosion, closed) and G-0001 (soft margin and confident-token weightings, closed) [OBS:knowledge/graveyard.jsonl].
5. **Prior.** Low–medium. The geometry is principled, but the only nearby archived reading (dm²) shows no edge at 5.762 [INFER].
6. **If true.** A metric could score error energy in each position's own competitor span on prose. This would need an explicit argument that it is not a J-family reweighting of G-0086 / G-0087.

### H2 — Protection of a shared "plausible vocabulary" subspace

1. **Mechanism.** The knapsack's extra logit error falls mostly on implausible tokens (the long tail of roughly 151k tokens, none ever near the top). That inflates TR, but no decision ever reads those tokens. The protected subspace is shared across positions; it does not depend on the current competitors [SPEC].
2. **Unique prediction.**
   - In the K-sweep, the advantage persists from K = 2 up to K in the hundreds and reverses only as K approaches the vocabulary.
   - A fixed, position-independent plausible set (tokens that ever appear in FP16's top-20 on the prose) shows the same advantage as own spans.
   - The E-0018 own-minus-donor contrast is about 0.
3. **Falsified by.** The advantage disappears by K ≈ 20, or the fixed plausible set gives the ordering of the full-vocabulary TR.
4. **Evidence.**
   - For: the TR/C-0039 tension is exactly what this hypothesis resolves [INFER].
   - Against: J is probability-weighted, so it looks mainly at plausible tokens, yet it also ranks the knapsack worse [OBS:knowledge/claims.jsonl C-0002]. Part of that may come from J emphasising low-margin positions (see H3).
   - Nearest previous attempts: G-0054 (top-10 overlap inside a closed 16-reading screen) and G-0085 (TR).
5. **Prior.** Medium. A tail of roughly 150k never-plausible tokens can dominate an unweighted vocabulary sum [INFER].
6. **If true.** Error measured only inside a fixed plausible-token subspace, which is cheap and needs no labels. It must be argued distinct from TR restricted to a token set (G-0085).

### H3 — Allocation across positions by FP16 confidence, not across directions

1. **Mechanism.** The knapsack's error is not anisotropic within a position. Its error is lower at positions where FP16 is confident (large top-1 margin: copies, label tokens, determined continuations) and higher at uncertain prose positions, which dominate the totals. Benchmark answers are mostly confident-position decisions [SPEC].
2. **Unique prediction.** Within each FP16-margin quartile, the knapsack and `s0le` have the **same** projected fraction ‖Pe‖²/‖e‖². The whole advantage comes from total error in the top margin quartiles. Restricting to own competitor spans adds nothing once positions are stratified.
3. **Falsified by.** The knapsack has higher total error in the confident quartiles at either budget, or the projected-fraction difference stays non-zero within strata.
4. **Evidence.**
   - For (weak): on the panel the signal sat in the confident half (third/fourth-quartile concordance 0.54 / 0.38 at 5.155 and 0.50 / 0.55 at 5.762), and a J-like low-margin weighting scored worst (0.05 at 5.762). This was a post-hoc split among six [OBS:context/PROJECT_recent.md].
   - Against: G-0087 notes that the registered hybrid test falsified the related "J discounts confident tokens" explanation [OBS:knowledge/graveyard.jsonl].
   - Nearest previous attempts: G-0001 (confident-token restrictions) and G-0087.
5. **Prior.** Medium as an explanation. Its solution space sits close to the graveyard, which is why it is worth discriminating: if H3 explains the pattern, a C-0039-style metric would just be a re-labelled confident-token weighting [INFER].
6. **If true.** Search would need a position-level model of where decisions occur, not a direction-level one. Any such metric must clear G-0001's revive_if condition.

### H4 — Lower error accumulation across long context through the KV cache

1. **Mechanism.** At short range the knapsack's per-position error is larger, but its K/V and attention allocation lets less error compound with position index over 16K. Benchmark decisions happen at the **end** of long contexts, while prose averages give every position equal weight [SPEC]. Accumulation of KV quantization error over token positions is reported in [FACT:arXiv:2502.04420].
2. **Unique prediction.** The knapsack-minus-`s0le` total error falls with position index and is negative in the last decile of positions at both budgets. This holds for **total** error, so no competitor subspace is needed.
3. **Falsified by.** The difference is flat or rising with position index, or the documents are too short to reach long-context positions. Unknown; the cheapest check is to read the J document token lengths.
4. **Evidence.**
   - For (indirect): the project's tacit record says Llama's lead grows from 16K to 64K and Qwen3 loses recall at 32K [OBS:CHARTER.md §6].
   - Against: none measured.
   - Nearest previous attempts: G-0069 (attention-output error, closed) and G-0081 (RoPE distance-variance of attention-logit error, closed as a forbidden hybrid judge). Neither tested position-binned growth of the intact-config error.
5. **Prior.** Low–medium. The mechanism is well motivated, but it is untested here, and the gov_report lengths may not reach 16K [INFER].
6. **If true.** Score the error at late positions or its growth rate with position. This is a new axis for metrics and does not read the knapsack.

### H5 — Boring: a few outlier positions or channels dominate total error (measurement artifact)

1. **Mechanism.** The knapsack's extra total error sits in a few positions (attention-sink/BOS tokens, newlines) or in the few massive-activation channels [FACT:arXiv:2402.17762]. Those components barely move competitor logits. Mean energy is non-robust, so they decide the "total" ordering [SPEC].
2. **Unique prediction.**
   - Dropping the top 1 % of positions by error norm, or the top 8 channels by FP16 magnitude, reverses the **total** ordering on its own.
   - After that trim, the own-span advantage disappears too.
   - The K-sweep shows no smooth dependence on K.
3. **Falsified by.** The trimmed total keeps the knapsack worse at both budgets, and the own-span advantage survives the trim.
4. **Evidence.** None measured. Codex has noted (R3) that RMSNorm removes residual magnitude, which weakens but does not remove this route at the post-norm readout [OBS:context/PROJECT_recent.md].
5. **Prior.** Low–medium.
6. **If true.** Mainly a correction to how readout errors are aggregated. It closes C-0039 rather than opening a metric.

### H6 — Boring: sampling and quantization noise; no reliable separation

1. **Mechanism.** The verdict margins are small (+0.87 [+0.11, +1.60] and +1.06 [+0.38, +1.75] macro points, knapsack minus `s0le`) [OBS:CHARTER.md §4]. The prose readings differ by 3–6 % on 16 documents with one quantized model per arm. Any readout ordering of this single pair could be a coin flip [SPEC].
2. **Unique prediction.**
   - Document-bootstrap 95 % intervals of the knapsack-minus-`s0le` difference contain 0 for total, own-span and gap energies at both budgets.
   - About half of the 16 documents favour each arm.
   - Under the T04 idea (a new calibration draw), the ordering would change.
3. **Falsified by.** At either budget the interval for total or own-span energy excludes 0.
4. **Evidence.** No interval was reported for TR on this pair, so this is unknown. The panel-wide note "between-config variance only 1.2–2× paired noise from 5.155 up" supports a weak signal [OBS:context/PROJECT_recent.md, R8 entry].
5. **Prior.** Medium.
6. **If true.** Any readout metric needs many more documents or positions before it can separate configurations this close.

## Discrimination table

Predicted sign of the knapsack-minus-`s0le` difference (− means the knapsack is better).

| Hypothesis | M0: archived top-2 dm² (0 GPU-h) | M1: own-span vs total (E-0011) | M2: own − donor (E-0018) | M3: K-sweep, K = 2→V | M4: total error by FP16-margin quartile | M5: total error by position decile | M6: trimmed total | M7: document-bootstrap CI |
|---|---|---|---|---|---|---|---|---|
| H1 own competitors | − at both | own −, total + | < 0 | − at small K, crosses to + by K ≈ 20–100 | projected fraction differs within strata | no trend | still + | excludes 0 |
| H2 plausible subspace | − | own −, total + | ≈ 0 | − up to K in the hundreds, + only near V | not specific | no trend | still + | excludes 0 |
| H3 confident positions | − in confident quartiles only | depends on mixture | ≈ 0 | same sign at every K within a stratum | − in confident quartiles, + in uncertain ones | no trend | still + | excludes 0 within strata |
| H4 long-context accumulation | not specific | not specific | ≈ 0 | same sign at every K within a decile | not specific | falling, − in the last decile | still + | excludes 0 in late deciles |
| H5 outliers | not specific | own − only before trim | ≈ 0 | irregular | not specific | spikes at sink positions | **−** | depends |
| H6 noise | CI covers 0 | CI covers 0 | CI covers 0 | CIs cover 0 at every K | CIs cover 0 | CIs cover 0 | CI covers 0 | **covers 0** |

## Highest discriminative power per GPU-hour

**M3, the competitor-set-size sweep.** Restrict the centred-logit error to each position's FP16 top-K tokens for K ∈ {2, 6, 20, 100, 1000, V} and compute the knapsack-minus-`s0le` difference at both budgets with document-bootstrap intervals.

- **Built-in check.** Its K = V end should reproduce the archived TR ordering (knapsack worse). If it does not, the pipeline is wrong.
- **What it separates.** Where the sign crosses separates H1 (crossing at small K) from H2 (crossing near V). H5 shows up as an irregular curve that changes under trimming, and H6 as intervals containing 0 at every K.
- **Free add-ons.** If each position's record carries its FP16 margin and position index, the same pass yields M4 and M5, which separate H3 and H4.
- **Cost.** About 0 GPU-h if E-0011 saved per-position post-norm head-input errors or top-K logits for both arms and FP16. We don't know yet whether it did. The cheapest check is to inspect E-0011's manifest and tensor shapes. If they are missing, a replay is needed, roughly estimated at 1 GPU-h in an earlier review with no timing record.

Run **M0** first. It is free, already archived, and gives the first ordering of this pair under the rank-1 case of C-0039. If dm² ranks the knapsack worse at both budgets, H1's prior drops further.

## Parking lot (outside this thread's scope)

- The "dark space" route [FACT:arXiv:2610.23182]: the knapsack's advantage may live in retrieval-carrying residual directions at intermediate layers, not at the readout. This overlaps T06 (key precision and retrieval) and the C-0043 / C-0054 / C-0055 retrieval hypotheses in the main thread.

Sources:
- [Massive Activations in Large Language Models (arXiv:2402.17762)](https://arxiv.org/abs/2402.17762)
- [KVTuner (arXiv:2502.04420)](https://arxiv.org/pdf/2502.04420)
- [What LLMs Do in the Shadows (arXiv:2610.23182)](https://arxiv.org/pdf/2610.23182)
- [Flat Score, Amplified Failures (arXiv:2607.27275)](https://arxiv.org/pdf/2607.27275)