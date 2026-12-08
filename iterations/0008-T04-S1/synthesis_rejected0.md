# Synthesis — Iteration 8, Thread T04 (C-0032: can the AWQ calibration draw reverse the knapsack's paired advantage?)

## Summary

Both candidates propose the same core experiment for C-0032. C-0032 is the hypothesis that changing only the activation-aware weight quantization (AWQ) calibration sample can reverse the archived knapsack lead over `s0le`. That lead is +0.87 eight-family macro points at 5.155 GiB and +1.06 at 5.762 GiB, each measured with a single calibration draw. `s0le` is the J-search pick, where J is token-averaged JSD (Jensen–Shannon divergence) to FP16 on prose. The shared design re-quantizes both unchanged allocations under three matched calibration draws and reads the signed paired gap at each draw.

The candidates differ in three ways:
- Candidate A adds a cheap logit-only gate before the full verdict, a quantizer-replay check, and per-layer weight probes.
- Candidate B adds a stricter inference rule (item-resampled simultaneous intervals, plus an explicit "inconclusive" outcome) and an archive-provenance check.

The reviewers split their preference, one for each candidate. Both reviewers agree that a failed log-probability gate must not count as evidence against C-0032. The merged shortlist is therefore B's crossed full-verdict design with A's quantizer replay and item-level diagnostics. One question stays open: whether to keep any staging at all. A timing check of about 1 GPU-h settles it.

## 1. Convergent

- **The right measurement is the signed paired gap per draw.** Both candidates measure knapsack minus `s0le` on the 8-family macro, under 3 matched AWQ calibration draws (the archived draw plus 2 new ones), at 5.155 and 5.762 GiB. The predictions come straight from C-0032: a standard deviation of at least 0.7 macro points with a sign change supports it, and a standard deviation below 0.3 with stable signs counts against it. [OBS:knowledge/claims.jsonl]
- **The archived CIs leave out calibration variance.** The archived paired 95 % CIs, +0.87 [+0.11, +1.60] and +1.06 [+0.38, +1.75], reflect only resampling of evaluation items. They contain no variance from the calibration draw. [OBS:CHARTER.md §4] [INFER]
- **Matched draws.** Each draw uses the same calibration source, sample size and preprocessing as production. Within a draw, both arms and both budgets get the identical calibration examples, so the gap is paired within the draw. [INFER]
- **Verdict data stays out of calibration.** The knapsack is used only as an intact comparator. Its allocation is re-quantized unchanged. [INFER]
- **Per-task outputs are kept.** Both report per-task scores with generated tokens and logits, as the charter requires. [OBS:CHARTER.md §4]
- **Cost.** Both expect the full experiment to fit under the 64-GPU-h per-experiment cap. A estimates this at about 30 A100-h. B treats it as a break-even allowance of 8 GPU-h per evaluation. [INFER]

## 2. Divergent (single-source points that survived review)

**From A:**
- **Quantizer replay check.** Re-quantize with the original draw and confirm that the stored model, or its stored gold log-probs, is reproduced. Both reviewers kept this; it is the only check that tests the quantization path itself. Both reviewers also corrected the reference. The replay must target the four archived 5.155 / 5.762 GiB models under `search/save/logit/`. A's original reference, `json_kv` at 4.548 GiB (−6.06), is outside the experiment. The comparison must also be per item, because a mean within 0.1 nats can hide item-level discrepancies. [OBS:reviews]
- **Nearest previous attempts and graveyard check.**
  - FAC (Fisher-aligned calibration, Dec 1) changed the calibration used to price a metric, not the AWQ sample. [OBS:context/LEDGER.md]
  - G-0144 (`jkqk`, the q/k bit split) noted only that AWQ scales are config-dependent. [OBS:knowledge/graveyard.jsonl]
  - No graveyard entry covers AWQ calibration-draw variance.
- **Calibration provenance is a prerequisite and still unknown.** The codebase's AWQ calibration corpus, sample count, sequence length and seed have not been read. The cheapest check is to grep the AWQ entry point. [OBS:candidates/A.md]
- **Rules question for the PI (non-blocking).** Re-quantizing the knapsack's allocation unchanged, under the same procedural perturbation given to both arms, is read as fair use of an unchanged comparator. It is still a new use of the knapsack config, so the PI should confirm it. [INFER]
- **Item flip rates.** Compare how often individual items flip between draws within an arm with how often they flip between arms within a draw. This was kept as an explanatory diagnostic collected alongside the full verdict, not as a decision gate. [OBS:reviews]
- **Proposal 2: per-layer weight perturbation.** Measure the relative change in AWQ scales and in dequantized weights between draws, broken down by layer type and bit-width. This is a near-free add-on that shows *where* draw noise enters. On its own it cannot show that any verdict changes. [INFER]
- **Proposal 3: draw noise across the C-0003 pool.** C-0003 is the observation that even a benchmark oracle over the five knapsack-independent arms trails the knapsack by 1.01 / 0.92 macro points. Proposal 3 measures draw-induced log-prob change against between-config differences in that pool. It survives only as a secondary idea. R1 notes that a logit comparison cannot bound the benchmark ranking unless the ranking itself is measured. [OBS:reviews/R1.md]
- **Cross-thread consequences.** A sign reversal would require reinterpreting:
  - C-0003 (the oracle ceiling);
  - C-0023 (power for the prospective trial);
  - threads T01 and T02 (TREC coarse mechanisms), which read single-draw gaps.

  A stable gap would remove calibration noise as an explanation of those gaps. [INFER]

**From B:**
- **Three-way decision rule.**
  - Support requires a reversal *and* paired item-resampled intervals that resolve the opposing signs.
  - "Against" requires a standard deviation below 0.3, stable signs, and narrow item intervals.
  - Everything else (a large spread without reversal, a reversal below 0.7, or unresolved signs) leaves C-0032 hypothesized. [INFER]
- **Joint cluster resampling.** Resample question clusters jointly across arms, draws and budgets, keeping questions shared between tasks (for example TREC coarse and fine) together. Report simultaneous intervals for the six signed gaps. [INFER]
- **Archive provenance gate.** Reuse the four archived draw-0 cells only if calibration provenance, item hashes, GPU type and scoring all match. Otherwise run 3 fresh draws, which means 12 new evaluations. [INFER]
- **Pipeline known-answer checks.** Two identical copies of one archived output must give exactly zero gaps. Recovering the two published gaps from the distinct archived arms must reproduce +0.87 and +1.06 to the reported rounding. [INFER]
- **No fresh success claim.** Reused verdict items answer a reproducibility question only and carry no fresh benchmark success claim. [INFER]
- **Three draws only bound the spread.** Three draws bound a spread of the stated size but say little about the frequency of rare reversals. R1 made the same point against A's brief. [INFER]

**Factual correction (from R1, verified against G-0141).** A said TREC coarse/fine "survived taskwise Holm correction at 5.155 and 5.762" and listed `json_kv` among the gap-carrying tasks. The ledger row (G-0141, full task table and family re-score) says otherwise:
- At 5.155 GiB, only `trec_fine` survived (+7.9).
- At 5.762 GiB, `trec_coarse` (+9.7), `samsum` (+1.9) and `multi_news` (+0.8) survived.
- The large `json_kv` gain (+19.0) was at 4.548 GiB, outside both targets.

[OBS:knowledge/graveyard.jsonl]

## 3. Conflicts

| Conflict | Position A | Position B / reviewers | Cheapest resolving action | Cost |
|---|---|---|---|---|
| **Staging before the full verdict.** | Run a logit-only Stage 1. Run the full verdict only if the draw-to-draw log-prob change is at least 0.2 × the between-arm difference. | B: commit to the full crossed verdict. R1: the gate is fatal, because a mean log-prob can stay fixed while near-margin items flip, and an ungated task can reverse the macro. R2: the gate is fixable if gate failure is labelled "not tested". | Time one calibration plus one full verdict on the target hardware, and read the elapsed times of equivalent archived jobs. If 8 evaluations (or 12, if provenance fails) plus 4 replays fit under 64 GPU-h, staging saves nothing and is dropped. | ≈1–3 A100-h, plus reading archived SLURM logs (CPU only) |
| **Per-evaluation cost.** | About 2.75–3 A100-h per full verdict, extrapolated from one PROJECT_recent entry (two hybrids at about 5.5 A100-h). | 8 GPU-h per evaluation as a break-even allowance, not a measurement. | The same timing check. | Included above |

## 4. Dropped

- **The logit gate's power to weaken C-0032.** Both reviewers say a gate failure cannot justify the label "weakened": the log-prob ratio has no derived link to the macro sign, and the 0.2 / 0.5 thresholds are uncalibrated constants. A gate failure can therefore mean only "not tested". Whether to keep the gate at all is the conflict above.
- **The `json_kv` 4.548 GiB replay reference.** It is the wrong model for this experiment and is replaced by the target-budget replay (R2).
- **A's brief wording "the knapsack lead is an allocation effect" after three stable draws.** This overreaches. Three draws count only against variability of the stated size (R1).
- **B's comparison against single-configuration and single-task reruns.** These were alternatives B never proposed (R2), so the comparison carries no information.
- **No fabrication was found by either reviewer.** A cites two calibration studies that are recorded as verified in RESEARCH.md. R1 says it checked them, and a third study, this session: arXiv:2311.09755, arXiv:2405.20835, and arXiv:2608.15046 (calibration-dependent method ordering). This synthesis did not verify them itself, so it puts them in no refs block.

## 5. Ranked shortlist (experiments)

1. **Crossed draw × intact allocation × budget full verdict.** This is B's design, with A's target-budget per-item quantizer replay, item flip rates and weight-perturbation add-on, and B's decision rule. It is the only design that measures the quantity C-0032 predicts.
2. **Timing and provenance pre-check.** Read the AWQ loader's corpus, sample count and seed, and time one calibration plus one verdict. It is cheap, and it settles both the conflicts and the 8-vs-12 evaluation count. It runs first, as step 0 of #1.
3. **Proposal 3 (C-0003 pool draw noise).** Secondary. It is worth running only if #1 shows draw sensitivity, and only with verdicts, not logits alone.

## 6. Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0032","status":"hypothesized","notes":"Iteration 8 (T04, S1) synthesis: the registered test is a crossed design. Both unchanged allocations (knapsack and s0le) are re-quantized under three matched AWQ calibration draws at 5.155 and 5.762 GiB. Support requires a sign reversal with gap standard deviation of at least 0.7 macro points and item-resampled simultaneous intervals that resolve the opposing signs. A log-probability-only reading can never weaken this claim. Per G-0141, the gap-carrying tasks are trec_fine at 5.155 GiB and trec_coarse, samsum and multi_news at 5.762 GiB."}
{"op":"update","id":"C-0015","status":"open","notes":"Iteration 8 (T04) preregistered a crossed calibration-draw experiment on the knapsack and s0le allocations at 5.155 and 5.762 GiB. Its per-draw paired gaps and item flip rates will give the first estimate of calibration-draw variance in verdicts and paired differences."}
```

~~~prereg
# Preregistration — E-TBD: Crossed AWQ calibration draws on the knapsack vs s0le paired gap

**In plain words:** The knapsack baseline beat our J-search pick `s0le` by about 1 macro point at two memory budgets, but each result came from a single AWQ calibration sample. We re-quantize both unchanged allocations with two new calibration samples and re-run the full benchmark. The question is whether the knapsack's lead survives. If the lead flips sign with large spread, the archived "knapsack wins" may partly be calibration noise. If it stays put with small spread, calibration noise is ruled out at that size.

- Type: discriminative
- Target claims: C-0032 (the calibration draw can reverse the paired advantage); parent C-0015 (how much the AWQ draw changes verdicts)
- Question: Across three matched AWQ calibration draws, does the signed 8-family macro gap (knapsack minus s0le) at 5.155 and 5.762 GiB have SD ≥ 0.7 points and change sign, or SD < 0.3 with a stable positive sign?

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0032: the draw changes the paired advantage | At ≥1 budget, the 3 gaps include both signs, the sample SD is ≥ 0.7 macro points, and the item-resampled simultaneous intervals resolve the opposing signs | At both budgets, all 3 gaps are > 0, the SD is < 0.3, and the intervals are narrow (half-width < 0.5 points) |

## Design
- **Step 0 (pre-check, before locking the run list):**
  - (a) Read the AWQ calibration loader: corpus, n samples, sequence length, seed mechanism.
  - (b) Check the provenance of the 4 archived target cells: calibration seed, item hashes, GPU type, scorer version.
  - (c) Time 1 calibration plus 1 full verdict on A100-80GB.
  - If the projected total exceeds 64 GPU-h, stop and return to S1.
- **Manipulated variable:** the AWQ calibration draw d ∈ {0 (archived), 1, 2}. Draws share the corpus, size and preprocessing and use disjoint samples selected by seed. Within a draw, all arms and budgets get the identical examples.
- **Controlled variables:** the allocation manifests (s0le and the knapsack final, both unchanged at 5.155 and 5.762 GiB), the checkpoint (Qwen3-8B, 16K), quantizer settings, prompts, decoding, scorer and GPU type (A100-80GB for every cell).
- **Strongest simple baseline:** the archived single-draw gaps, +0.87 [+0.11, +1.60] at 5.155 GiB and +1.06 [+0.38, +1.75] at 5.762 GiB.
- **Model / data:** HELMET-200 + LongBench-16K verdict (8 families), reused items. This is a reproducibility diagnostic only, with no fresh success claim. There are 8 new evaluations; if the draw-0 provenance check fails, there are 12.
- **Seeds:** 3 calibration draws per arm × budget.
- **Known-answer / sanity tests:**
  1. Quantizer replay: re-quantize the 4 archived target models with draw 0. Per-item gold log-probs must match those stored in `search/save/logit/` within 0.1 nats on ≥ 99 % of items. Failure means the AWQ path is not reproducible, and the result is inconclusive.
  2. Two identical copies of one archived output give exactly zero gap and zero spread.
  3. The pipeline recovers +0.87 and +1.06 from the distinct archived arms, to the reported rounding.
  4. The FP16 model shows zero flip rate across draws.

## Metrics
- **Primary:** the signed macro gap g(budget, draw), its sample SD over 3 draws per budget, and its sign. Simultaneous 95 % intervals for the 6 gaps come from question-cluster bootstrap, resampled jointly across arms, draws and budgets.
- **Secondary:**
  - per-task gaps (with focus on trec_fine at 5.155 GiB, and trec_coarse, samsum and multi_news at 5.762 GiB);
  - the within-arm between-draw item flip rate vs the between-arm within-draw flip rate;
  - per-linear relative change in AWQ scales and dequantized weights between draws, by layer type and bit-width.
- **Scoring-audit trigger:** if any cell's macro differs from its draw-0 replay by more than 2 points, or the generated outputs are empty or truncated on more than 1 % of items, pause and audit the scoring.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Reversal at ≥1 budget, SD ≥ 0.7, signs resolved by the intervals | Archived knapsack wins are not robust to the calibration draw | C-0032 → supported (citing this experiment); C-0003, C-0023, T01 and T02 flagged for reinterpretation | Escalate to PI: the verdict protocol may need draw-averaging |
| Both budgets: all gaps > 0, SD < 0.3, narrow intervals | No draw sensitivity of the stated size (rare reversals not excluded) | C-0032 → refuted, then graveyard with revive_if "different corpus or sample size shows sensitivity" | S1 for other threads; report the SD as a nuisance-variance estimate for C-0023 |
| Anything else (large spread without reversal, reversal below 0.7, unresolved signs) | Inconclusive at 3 draws | C-0032 stays hypothesized; record all 6 gaps and the SDs | S1: decide whether more draws are worth it |
| Replay sanity check fails | Quantizer not reproducible | No change | Fix the pipeline, then re-register |

## Budget
- Max GPU-hours: 64 (A's estimate is about 30 A100-h for 8 evaluations plus 4 replays, or about 40 if 12 evaluations are needed; Step 0 replaces this with a measurement)
- Max wall-clock: 4 days, including queue time

## Pseudocode
```
assert step0_projection <= 64
for d in [0,1,2]: calib[d] = sample(corpus, n, seed=d)        # d=0 must equal archived draw
for b in [5.155, 5.762]:
  for arm in [s0le, knapsack]:
    for d in draws_to_run:                                     # d=0 reused only if provenance ok
      m = awq_quantize(manifest[arm,b], calib[d])
      if d==0: check_replay(m, stored_logits[arm,b])
      out[arm,b,d] = run_verdict(m)                            # tokens + logits + per-task scores
g[b,d] = macro(out[knap,b,d]) - macro(out[s0le,b,d])
CI = cluster_bootstrap_joint(out, simultaneous=True)
apply decision table to (g, sd(g[b,:]), signs, CI)
```
~~~

~~~brief
**What changed.** Nothing has been measured yet. The test of whether a different calibration sample could flip the knapsack's archived win is now fully specified, and both models agree that a cheap log-probability reading alone cannot count against the idea.
**Question.** C-0032 (the calibration-sample hypothesis): can changing only the weight-quantization calibration sample reverse the knapsack's lead over our J-search pick s0le? The lead is +0.87 macro points at 5.155 GiB and +1.06 at 5.762 GiB, each from a single calibration run.
**Result.** The proposal re-quantizes both unchanged allocations with two new calibration samples at both budgets and runs the full HELMET-200 plus LongBench-16K benchmark: 8 new evaluations, or 12 if the archived run's provenance can't be confirmed. First, re-quantizing with the original sample must reproduce the stored per-item log-probabilities.
**Why we think so.** Reasoning only. The archived confidence intervals cover which benchmark items were drawn, not which calibration sample was used.
**What would prove it wrong.** The knapsack stays ahead under all three samples at both budgets, with spread below 0.3 points.
**Disagreements.** One model wants a cheap log-probability stage first and the other wants to go straight to the full run. A timing check of about 1–3 GPU-hours settles it. Please also confirm that re-quantizing the knapsack's allocation unchanged, with the same new sample given to both sides, counts as fair use of an unchanged comparator.
**Next.** Read the codebase's calibration loader and time one run, then the full experiment: estimated 30–40 A100-hours, under the 64-hour cap.
~~~