# Preregistration — E-TBD (engine assigns id): Calibration-draw replication of the knapsack vs s0le gap

**In plain words.** The knapsack baseline beat our prose-fidelity search pick (`s0le`) by about 1 macro point at 5.155 and 5.762 GiB, but each result comes from one calibration run of the weight quantizer. We re-quantize both unchanged allocations with three matched calibration samples. We then check whether the knapsack's lead keeps its sign and size. If it flips, the archived "knapsack wins" may partly be calibration noise. If it is stable and tightly measured, it counts against calibration variability of the size C-0032 proposes.

- Type: discriminative
- Target claims: C-0032 (the calibration draw can reverse the knapsack advantage over `s0le`), C-0015 (the open question on how much the AWQ draw changes paired differences)
- Question: across three matched AWQ calibration draws, does the knapsack minus `s0le` 8-family macro gap at 5.155 and 5.762 GiB show an SD of at least 0.7 points and a sign reversal resolved over benchmark items, or three positive gaps with an SD below 0.3 points at both budgets?

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0032: the calibration draw changes the paired advantage | At ≥ 1 budget: the three observed gaps include both signs, the sample SD is ≥ 0.7 macro points, and the simultaneous item intervals resolve at least one positive and one negative gap (each excludes 0) | At both budgets: all three gaps positive, sample SD < 0.3 macro points, and all six simultaneous half-widths < 0.5 points |
| Common-movement null (both arms move together) | Arm scores move across draws but gaps keep the archived sign | — |

## Design
- **Manipulated variable:** the AWQ calibration sample, drawn from the same benchmark-free source with the same sample count, sequence length and preprocessing as production. Draws are disjoint, selected by seed. Within a draw, the identical examples are used for both arms and both budgets.
- **Controlled variables:**
  - the four allocation manifests (`s0le` and knapsack at 5.155 / 5.762 GiB from the archived `archs.csv`, unchanged);
  - the checkpoint (Qwen3-8B, 16K), quantizer settings, prompts, decoding, scorers and task weights;
  - the GPU type (A100-80GB for everything);
  - `LONGBENCH_MAXLEN=16384`.
- **Strongest simple baseline:** the archived single-draw gaps, +0.87 [+0.11, +1.60] and +1.06 [+0.38, +1.75].
- **Model / data:** Qwen3-8B 16K; the HELMET-200 and LongBench-16K verdict items as archived. These items judge only and carry no fresh success claim.
- **Draws:** 3 per arm and budget (draw 0 plus 2 new, or 3 fresh in Branch F).
- **Pre-check (CPU, 0 GPU-h):**
  1. Read the AWQ calibration loader and record its corpus, sample count, sequence length and seed.
  2. Decide whether the archived draw-0 examples are recoverable, and whether the provenance, item hashes, scorer and hardware of the four archived cells are aligned.
  3. Read the elapsed times of equivalent archived jobs.
- **Branch R (archived draw verified):**
  - (a) Re-quantize all four archived models with draw 0 and run logit passes.
  - (b) Replay acceptance: for each model, ≥ 99 % of scoreable items have |Δ gold log-prob| ≤ 0.1 nats against `search/save/logit/`. This threshold is a new synthesis choice. It detects a non-deterministic quantizer, the wrong calibration examples or settings, and misaligned items, any of which would make draw 0 not a true replicate. The 0.1-nat scale comes from the earlier L40S re-measurement (−6.06 vs −6.10).
  - (c) If the replay passes, load all four archived benchmark outputs as the draw-0 cells.
  - (d) Quantize and fully evaluate 8 new cells (draws 1 and 2).
  - If the replay fails for any model, switch to Branch F.
- **Branch F (archived draw not recoverable, or replay failed):**
  - Draws 0′, 1 and 2 are all fresh: 12 full evaluations.
  - Repeatability check in place of the replay: quantize each of the four manifests under draw 1 twice, independently. The dequantized weights must be bitwise identical, or ≥ 99 % of items must agree within 0.1 nats on the logit pass (the same synthesis-chosen threshold).
  - If this fails, outcome I.
- **Known-answer / sanity tests (any failure, or a check that cannot be run → outcome I):**
  1. Pipeline zero test: two copies of the same archived output pass through pairing and bootstrap, and every gap and SD must be exactly 0.
  2. Recover both published gaps from the distinct archived outputs, to their reported rounding.
  3. The Branch R replay or the Branch F repeatability check.
  4. A one-item smoke test of the quantize-and-evaluate script before submission.
- **Timed pilot and feasibility rule:**
  - Time one calibration plus one complete evaluation of a single cell: draw 1, `s0le`, 5.155 GiB, under the frozen protocol. That cell counts as an evaluation cell if every protocol hash matches.
  - Project the total for the active branch.
  - If the projection plus the GPU-h already spent is ≤ 64, run the rest. Otherwise stop, return to S1, and leave C-0032 untested.
- **Scoring audit (new synthesis choice):**
  - Triggers:
    - (i) a prompt hash or item count differs from the archive;
    - (ii) any task score for one arm changes by more than 2 points between draws;
    - (iii) generated tokens are identical but scores differ, or vice versa, for any item.
  - Checks: prompt hash, scorer version, item alignment, output completeness, and logit/token consistency.
  - A real calibration effect can move a task by more than 2 points. If all audit checks pass, the cell returns to the analysis unchanged. If any check fails or cannot be run, the outcome is I.

## Metrics
- **Primary:**
  - per budget b and draw d, gap_{b,d} = macro(knapsack) − macro(`s0le`), using the archived task scoring and 8-family weights;
  - per budget, the sample SD of the three gaps and their signs.
- **Uncertainty:**
  - A joint question-cluster bootstrap with 10,000 replicates. Each replicate resamples underlying question clusters jointly across arms, draws and budgets, keeps a cluster shared between TREC coarse and fine as one unit, and keeps the original task weights.
  - Each replicate recomputes all six gaps and both across-draw SDs.
  - Simultaneous intervals for the six gaps are Bonferroni percentile intervals at level 1 − 0.05/6.
  - A 95 % percentile interval for each budget's SD is reported as its item-resampling uncertainty.
  - These intervals are conditional on the three realized draws. They do not estimate how often future draws reverse the ordering.
  - Two readings are reported separately: (a) whether the observed gaps meet the sign and spread thresholds, and (b) whether the item intervals resolve the signs.
- **Secondary:**
  - per-task, per-budget arm scores with generated tokens and logits;
  - per-item gold log-prob and top-1 margin;
  - the flip rate between draws within an arm vs between arms within a draw;
  - the per-linear relative change in AWQ scales and dequantized weights between draws, by layer type and bit-width, compared with the between-arm difference on layers that share a bit-width (key projections flagged for C-0034).

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change (only after a passed experiment audit) | Next stage |
|---|---|---|---|
| S: at ≥ 1 budget, both signs, SD ≥ 0.7, and at least one positive and one negative simultaneous interval exclude 0 | The archived advantage depends on the calibration draw at the predicted size | C-0032 → supported (evidence: this E-id). C-0003, C-0023, T01 and T02 flagged for reinterpretation | S2 / PI escalation (protocol: average the verdict over draws) |
| F: at both budgets, all gaps > 0, SD < 0.3, all half-widths < 0.5 | Counts against draw variability of the specified size under this calibration procedure. Rare reversals not excluded | C-0032 → refuted. Graveyard, revive_if: a different calibration corpus or sample size shows draw sensitivity | Close T04 |
| M: anything else (large spread without reversal, reversal below the spread threshold, unresolved signs) | Inconclusive between magnitude change and imprecision | C-0032 stays hypothesized. The six gaps and SD intervals are recorded as a nuisance-variance input for C-0023 | S1 |
| I: a sanity, replay, repeatability or audit check fails or cannot be run, or the feasibility rule stops the run | Not tested | None | S1 |

## Budget
- Max GPU-hours: 64 (pre-check 0; pilot and smoke test included).
- Synthesis extrapolations from A's per-model figures (about 0.3–0.5 A100-h per quantization plus logit pass, about 2.75–3 A100-h per full evaluation). A's own estimate was about 30 A100-h for 8 evaluations plus 1 replay only.
  - Branch R: 4 replays (about 2 h) + 8 evaluations (about 24 h) + smoke test, about 26–30 A100-h.
  - Branch F: 12 evaluations (about 36 h) + 4 repeat quantizations (about 2 h) + smoke test, about 38–42 A100-h.
  - Both branches are replaced by the timed pilot's projection.
- Max wall-clock: about 3 days, given queue congestion.

## Pseudocode
```
precheck = read_awq_loader(); prov = verify_archive(cells4)  # CPU
assert pipeline_zero_test() and recover_published_gaps()     # else I
smoke_test_one_item()
if prov.ok:
    for m in cells4:
        q = quantize(m, draw0); lp = logit_pass(q)
        if frac(|lp - stored_lp[m]| <= 0.1) < 0.99: prov.ok = False; break
if prov.ok:
    draws = [draw0, d1, d2]; cells = {(m, draw0): archived_output(m) for m in cells4}
    new = [(m, d) for m in cells4 for d in (d1, d2)]
else:
    draws = [d0f, d1, d2]; cells = {}
    new = [(m, d) for m in cells4 for d in draws]
    for m in cells4:
        if not repeatable(quantize(m, d1), quantize(m, d1)): return I
t = timed_pilot(("s0le", 5.155), d1)            # counts as a cell if hashes match
if spent + projected(t, len(new)) > 64: return I  # back to S1, untested
for (m, d) in new: cells[(m, d)] = evaluate(quantize(m, d))  # tokens + logits kept
if any(audit_trigger(c) and not audit_pass(c) for c in cells): return I
gaps[b][d] = macro(cells[knap, b, d]) - macro(cells[s0le, b, d])
boot = joint_cluster_bootstrap(cells, B=10000)  # recompute 6 gaps and 2 SDs per replicate
CI6 = bonferroni_percentile(boot.gaps, 0.05/6); sdCI = percentile(boot.sd, 95)
apply decision table (S / F / M); secondary diagnostics on the same models
```
