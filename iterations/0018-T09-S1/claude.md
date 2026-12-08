Most of the material is read. I'm now writing the three experiment proposals for thread T09 (claim C-0041).

# Thread T09, Stage S1: experiments to test whether compression corrects FP16 reference errors (C-0041)

## Summary
C-0041 is the hypothesis that part of the knapsack's advantage over s0le at 5.155 and 5.762 GiB comes from items where the FP16 model is wrong and the knapsack is right. If true, every FP16-referenced fidelity metric counts that gain as damage. The only evidence so far is TREC coarse: the knapsack scores 0.789 against 0.680 for FP16 [OBS:C-0008]. On TREC fine and Banking77 the knapsack only matches FP16 [OBS:C-0008]. The proposals below are ranked by information per GPU-hour:
- **P1** is a CPU-only count of FP16 correctness among the items that only one arm gets right.
- **P2** is a CPU-only check of whether the knapsack's "corrections" land on items where FP16 was nearly tied.
- **P3** is a small GPU null: does random, metric-free compression produce as many corrections as the knapsack?

My prior is moderate that C-0041 fails outside TREC coarse, since the knapsack only matches FP16 on the other ICL tasks [INFER]. P1 is cheap enough that the prior should not decide.

**Open data question.** I could not check in this session whether FP16 verdict outputs exist on HELMET-200 and LongBench-16K under `save/awq_table/`; the directory listing needed approval. The cheapest check is to list that directory for an FP16 arm. If none exists, one FP16 verdict pass on A100 is needed (estimate below).

Nearest previous attempts:
- R17 renaming test (C-0013): FP16 was scored only on ICL tasks.
- The "knapsack beats FP16" observation (C-0008).
- Threads T01 and T02 own the TREC coarse mechanism (C-0024, a constant class offset; C-0025, better class discrimination).
- No graveyard entry tests reference-error correction, so this does not revive anything.

## Competing hypotheses
- **H-ref (C-0041).** The knapsack's exclusive wins over s0le are enriched for items FP16 gets wrong. In other words, compression corrects the reference.
- **H-pres (preservation).** The knapsack's exclusive wins are items FP16 gets right and s0le breaks. The knapsack wins by staying closer to FP16 on the items that matter. FP16-referenced metrics are then right in direction but weight the wrong items.
- **H-flip (symmetric noise).** Exclusive wins on FP16-wrong items are near-tie flips that occur equally often for both arms and for random compression.

## P1: decompose exclusive wins by FP16 correctness (0 GPU-h if FP16 verdict outputs exist)

**Target.** C-0041's registered prediction and falsifier.

**What is measured.** Per task (HELMET-200: json_kv, 4 KILT, msmarco, 4 ICL; LongBench-16K: 8 tasks) and per budget (4.548, 5.155, 5.357, 5.762 GiB), each item is classified by the 2×2×2 table of knapsack, s0le and FP16 correctness. Native metrics are thresholded at item level and the continuous score is also kept. The quantities are:
- f_K = FP16-wrong fraction among the knapsack's exclusive wins, and f_S = the same for s0le's exclusive wins;
- the score contribution of FP16-wrong items to the paired macro difference;
- paired intervals from a query-cluster bootstrap (E-0001 clustering);
- for every discordant item, the generated tokens and the gold log-prob from the stored logit passes.

**Predictions:**

| Quantity (families other than TREC coarse) | H-ref | H-pres | H-flip |
|---|---|---|---|
| f_K − f_S | > 0, resolved | < 0 (s0le's wins are the FP16-wrong ones) | ≈ 0 |
| Share of knapsack − s0le gain on FP16-wrong items | material (≥ 25 %) | ≈ 0 or negative | ≈ 0 |
| Knapsack exclusive wins on FP16-right items | minority | majority | proportional to base rate |

**Smallest setup.** Stored verdict outputs and logits only. This is a CPU job via `rloop job --gpus 0`.

**Known-answer sanity check.** TREC coarse must reproduce C-0008: f_K > f_S, with knapsack accuracy 0.789 against FP16 0.680. A second check: two stored FP16 passes compared against each other should give near-zero exclusive wins. If FP16 is deterministic, they must give exactly zero.

**Cost.** 0 GPU-h if FP16 outputs exist. Otherwise one FP16 HELMET-200 + LongBench-16K pass on A100, which I estimate at 4–8 GPU-h. That is a guess, not measured; the cheapest check is the runtime of an archived arm's log.

**Ledger consequences:**
- **H-ref holds in at least one non-TREC-coarse family:** C-0041 is supported, and S2/S3 should pursue reference-free metrics (C-0042, shuffle-agreement, becomes higher priority).
- **Falsifier met** (f_K not above f_S in every non-TREC-coarse family): C-0041 is refuted, and the TREC coarse effect stays a single-task anomaly owned by T01/T02.
- **H-pres:** a new observation that the knapsack wins by preserving FP16-correct items. This would strengthen C-0039 (error projected onto answer-discriminating directions).

## P2: FP16 margin on corrected items (0 GPU-h, runs on P1's output)

**Target.** H-ref against H-flip, which P1's counts alone cannot separate.

**What is measured.** For FP16-wrong items, FP16's log-odds margin between its wrong answer and gold, taken from the stored logit passes (first decision token, and full-answer log-prob where stored). Compare the margin distribution of items the knapsack corrects against items s0le corrects and items neither corrects. Also measure each arm's "spoil" rate on FP16-right items with the same small margins.

**Predictions:**
- **H-flip:** corrections concentrate at |margin| near 0, and the correction rate on near-ties equals the spoil rate on near-ties for every arm.
- **H-ref:** the knapsack corrects items with non-trivial FP16 margins, and its correction rate exceeds its spoil rate at matched margin.

**Sanity check.** At margin 0 under a symmetric perturbation, the correction rate should equal the spoil rate. On TREC coarse, the C-0008 net gain must show up as correction rate exceeding spoil rate.

**Cost.** 0 GPU-h, CPU only.

**Ledger consequences.**
- **Correction rate equals spoil rate at matched margin:** strong evidence for H-flip, so C-0041 is refuted even if P1's counts favour it.
- **Correction rate exceeds spoil rate:** supports C-0041 with a mechanism-level signature.

## P3: random-compression null for corrections (about 12–20 L40S GPU-h)

**Target.** Whether the knapsack's correction excess is specific to its allocation, or something any compression at that memory produces.

**Setup.** Draw 6 metric-free, uniformly sampled feasible configurations at 5.762 GiB. They must not be derived from the knapsack. They can share C-0038's sampler, but thread T07 owns that pool, so draw a separate seed. Score them on FP16-wrong items only, from fresh banking77 / clinic150 / json_kv items, which leaves TREC coarse to T01/T02. Measure each configuration's correction rate and spoil rate.

**Predictions:**
- **H-ref specific to the knapsack:** the knapsack's correction rate is above the random-sample distribution.
- **H-flip:** the knapsack is inside the random distribution.

**Sanity check.** FP16 itself has correction rate 0.

**Cost.** Roughly 12–20 L40S GPU-h. This is an estimate, under the 64 GPU-h cap.

**Ledger consequences.** If corrections are generic, C-0041 is at most a property of compression in general, not something a search can exploit.

## Why the top proposal beats the others
P1 costs nothing, or a few GPU-hours if FP16 outputs are missing. It directly evaluates C-0041's registered falsifier across all task families and every budget, with tokens and logits, and the three hypotheses predict different signs for it. P2 adds the margin reading that separates real correction from near-tie noise, using the same data, so it should run in the same CPU job. P3 only matters if P1 and P2 support H-ref, so it should wait.

**Parking lot.** If H-ref holds, a reference-free decision metric becomes a candidate for an S2 thread.