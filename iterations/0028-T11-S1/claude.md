# Stage S1 (diagnose) — Thread T11: does answer stability under shuffling track which configuration wins?

## Summary

Thread T11 owns C-0042. C-0042 claims that the benchmark ranking of compressed configurations follows a reference-free quantity: how often a configuration gives the same answer when demonstrations or documents are shuffled in ways that leave the correct answer unchanged. Nobody has measured this quantity on any arm. Its two main rivals predict different results. One is that shuffle stability only repeats FP16 fidelity. The other is that it saturates near 1 and cannot tell arms apart. I propose three experiments, all well under the 64 GPU-h cap, and recommend running Proposal 1 first. It is a direct four-budget test of the stated prediction for about 20 GPU-h on L40S. How sure I am: there is no measurement yet, only reasoning about which outcome each hypothesis implies [INFER].

**Nearest previous attempts.**
- R14 "NL" was a self-noise nonlinearity index. It also measured a configuration against itself, but it perturbed the weights, not the input order, and it was closed before running [OBS:context/LEDGER.md].
- "PERM" was a spectral permutation control, recorded as descriptive only with mean concordance 0.47 [OBS:context/LEDGER.md].
- "FD" scored the first divergence from teacher text. It was FP16-referenced and did not replicate [OBS:context/LEDGER.md].

C-0042 differs from all three. It perturbs the input, keeps the answer fixed, and uses no FP16 reference. This is a new mechanism, so the generic graveyard `revive_if` ("a NEW mechanism … with a stated prediction that differs") is met, and none of these rows is reproposed as it was. The motivation also rests on a recorded observation. At 5.762 GiB, both arms put probability 1.000 on the same first token for ICL (in-context learning) items, yet 38 items are correct only for the knapsack and 5 only for s0le. The decision is therefore about which label is chosen, not about confidence, and order sensitivity is a candidate source of that difference [OBS:CHARTER.md §6][INFER].

**Literature.** I did not search in this session. Order sensitivity of in-context learning ("Fantastically Ordered Prompts", Lu et al.) and position effects in long contexts ("Lost in the Middle", Liu et al.) are unverified recollections and are not cited as support. The cheapest check is one search before the prereg to confirm both papers and to look for prior "self-consistency under permutation as a quantization metric" work, which the 12-02 directive requires for any gap claim.

## Hypotheses being discriminated

| Label | Statement |
|---|---|
| H-stab (C-0042) | Shuffle agreement follows the archived verdict sign. The knapsack is more stable than s0le at 5.155 and 5.762 GiB and less stable at 4.548 and 5.357 GiB. |
| H-fid (fidelity confound) | Shuffle agreement is another FP16-fidelity reading. It ranks s0le at or above the knapsack wherever s0le's answers match FP16 more often. Every fidelity reading on prose has done this at the target budgets [OBS:CHARTER.md §6]. |
| H-ceil (insensitive) | Every arm's agreement exceeds 0.98, or the knapsack-minus-s0le differences fall inside the noise between shuffle draws. Under the claim's own `falsified_by`, this kills C-0042 as a metric. |
| H-pos (position, not identity) | Instability comes only from where the gold document sits (a KV-cache retrieval effect). Shuffling demonstrations then gives no separation between arms, while shuffling documents does. |

---

## Proposal 1 (top): four-budget shuffle-agreement probe on synthetic, benchmark-free prompts

1. **Targets.** C-0042's stated prediction and its `falsified_by`. As side readings, it contrasts with C-0039 (error energy in the directions that separate the answer from its top competitors) and C-0041 (compression correcting FP16's own errors).

2. **What is measured.** The arms are FP16, knapsack and s0le at 4.548, 5.155, 5.357 and 5.762 GiB. The knapsack is used unchanged, only as a comparator. Two synthetic prompt generators are used, both with freshly seeded content, so no verdict items are involved:
   - **(a) Synthetic in-context classification.** Each prompt has 16K tokens of demonstrations, 6–20 arbitrary label strings and a rule that fixes the answer.
   - **(b) Synthetic multi-document key-value lookup.** The gold record is one document among distractors.

   Each item has 8 shuffles that leave the answer unchanged. For (a) the demonstration order is permuted; for (b) the document order is permuted, with the gold position stratified into quintiles. The primary metric is agreement: the share of shuffle pairs giving the same greedy answer, using the full decoded label string, not only the first token. Secondary readings, all reported separately:
   - entropy of the answer distribution across shuffles;
   - correctness;
   - FP16 match rate;
   - per-shuffle logit gap between the top answer and the runner-up.

3. **Predictions.** Here, Δ means the knapsack's agreement minus s0le's agreement.

| Budget (GiB) | H-stab | H-fid | H-ceil | H-pos |
|---|---|---|---|---|
| 5.155 / 5.762 | Δ > 0 | Δ ≤ 0, following which arm matches FP16 more often | \|Δ\| inside the noise interval, all > 0.98 | Δ > 0 on generator (b) only |
| 4.548 / 5.357 | Δ < 0 | Δ follows FP16 match | inside the noise interval | (b) only |
| Partial correlation with FP16 match, across items | clearly nonzero | ≈ 0 | n/a | n/a |

   The hypotheses predict different cells, so the experiment is informative.

4. **Smallest setup.**
   - Existing arm configurations from the `archs.csv` files, which require no new search.
   - 120 items per generator × 8 shuffles × 9 arms (FP16 plus 8 compressed), with short greedy decodes.
   - Paired bootstrap over items for every Δ.
   - Smoke-test on one item first.

5. **Known-answer sanity checks.**
   - Running the same order twice must give agreement of exactly 1.000, which checks determinism.
   - A deliberately damaged control (uniform 2-bit KV cache) must have lower agreement than FP16, with a CI that excludes 0.
   - FP16 agreement must be below 1, which shows the probe has headroom. If FP16 is at or above 0.99, the generator is too easy and must be made harder before any arm is read.

6. **Cost.** About 8,600 forward passes at 16K. At about 7 s per pass on L40S this is about 17 GPU-h, plus about 3 GPU-h of controls: **about 20 GPU-h** in total.

7. **Ledger effect.**
   - **H-stab pattern** (correct sign at 3 or more of the 4 budgets, with nonzero partial correlation after controlling for FP16 match): C-0042 moves toward supported, and the thread goes to S2/S3 to derive a stability metric and a search PoC on a knapsack-independent pool.
   - **Wrong sign at 2 or more budgets, or all arms above 0.98:** C-0042 is falsified under its own rule and moves to the graveyard. The `revive_if` would be a new permutation family (not tested here) that separates the arms.
   - **H-fid pattern:** C-0042 is refuted as a non-FP16 signal, and the result is recorded as one more fidelity reading.
   - **H-pos pattern:** record a narrower new claim, that stability under document-position shuffles tracks retrieval damage. This is relevant to C-0043 (key collision).

## Proposal 2: mechanism check on labelled historical items

1. **Target.** Whether the knapsack's exclusive wins are items on which s0le's answer is unstable under shuffling. Proposal 1 tests whether the arms differ in stability; this tests whether stability is why the knapsack wins.

2. **What is measured.** The items are the historical-panel ICL and RAG (retrieval-augmented generation) items where the two arms disagree (correct for one arm only) at 5.155 and 5.762 GiB. These are verdict items used only as labelled diagnosis, never for selection, as the charter allows. A matched sample of items both arms get right is included. Each item is rerun under 6 answer-preserving shuffles for knapsack, s0le and FP16, recording per-item agreement and the generated tokens.

3. **Predictions.**

| Reading | H-stab | H-fid / C-0041 | Neither |
|---|---|---|---|
| s0le's agreement on knapsack-only wins vs on both-correct items | lower | no difference, but FP16 is wrong on those items (C-0041) | no difference |
| s0le's original answer on knapsack-only wins | one of several answers it gives under shuffling | a stable wrong answer | stable wrong answer |

4. **Setup.** The discordant sets are about 40–60 items per budget, for example 38 + 5 for ICL at 5.762 GiB [OBS:CHARTER.md §6]. With matched controls, this is about 200 items × 6 shuffles × 3 arms × 2 budgets.

5. **Sanity check.** Reproduce each arm's archived answer on the original order for at least 98% of items before any shuffle is read.

6. **Cost.** About **14 GPU-h**. The verdict-format item reruns should be on A100 to match the stored outputs.

7. **Ledger effect.**
   - If s0le's answers on its losses are unstable, this is a mechanism link supporting C-0042.
   - If they are stable and wrong, H-stab is ruled out for these items, and C-0041 or C-0039 gains a pointer to examine.
   - Either way, the result is reported per task with tokens.

## Proposal 3: does the ranking generalize across a knapsack-independent pool?

1. **Target.** The "benchmark ranking" part of C-0042, beyond the single knapsack-versus-s0le pair.

2. **What is measured.** Proposal 1's agreement, with half the items, on the uniformly sampled feasible configurations that T07 (uniform feasible sample versus the knapsack) is scoring on the fresh six-task panel. The output is the rank correlation between agreement and T07's verdict scores at each budget, with J's correlation as the comparator.

3. **Predictions.**
   - **H-stab:** Spearman correlation with the verdict above J's, with a CI that excludes 0.
   - **H-fid:** about equal to J's.
   - **H-ceil:** about 0.

4. **Setup.** Read T07's configurations and fresh verdict once that verdict exists. This step depends on T07.

5. **Sanity check.** As in Proposal 1, plus the arms from Proposal 1 must reproduce their agreement values.

6. **Cost.** About 30 configurations × 0.9 GPU-h, roughly **28 GPU-h**.

7. **Ledger effect.** Only this experiment can promote C-0042 to a candidate search metric. A positive result would go to S3 for a prospective locked-pick trial.

---

## Why the top proposal beats the others

Proposal 1 tests C-0042's own preregistered prediction and falsifier directly, at all four budgets, in about 20 GPU-h, with no dependency on another thread. It is also the only one of the three that can cheaply rule out both the ceiling outcome and the fidelity-confound outcome before more compute is spent. If C-0042 fails there (wrong sign at two budgets, or saturation), Proposals 2 and 3 are not needed. Proposal 2 explains a mechanism but cannot by itself support a metric. Proposal 3 is the strongest evidence for a metric, but it costs more and has to wait for T07's verdict.

**Parking lot.** Stability under weight dither (as opposed to input shuffling) repeats R14 NL and stays closed.