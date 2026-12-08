# Synthesis — Iteration 8, Stage S1 (Diagnose), Thread T04: does the AWQ calibration draw change the paired advantage? (C-0032)

## Summary

Both candidates propose the same core experiment for C-0032, the hypothesis that changing only the activation-aware weight quantization (AWQ) calibration sample can reverse the archived knapsack lead over `s0le`. `s0le` is the allocation chosen by the J search, which matches the full-precision model's predictions on prose. The experiment re-quantizes the two unchanged allocations at 5.155 and 5.762 GiB under three matched calibration draws. It then measures the spread and sign of the paired benchmark gap for each draw.

The candidates differ on staging, sanity checks and inference:
- One candidate (A) gates the full benchmark run on a log-probability screen.
- The other (B) runs the full comparison directly and counts a reversal only when item-level intervals resolve it.

One reviewer judged A's gate fatal, and the other required it to be fixed. The merged design therefore drops the gate as a stopping rule. It keeps A's quantizer replay, cost reasoning, provenance and rules checks, and B's joint item-resampling inference.

This revision fixes every issue the faithfulness checker raised:
- both archive branches can now be executed;
- the bootstrap SD (standard deviation) uncertainty is restored;
- the falsification rule is complete;
- the staging rule is the same everywhere;
- each cost is attributed to its source, and the diagnostics that were omitted are back.

Confidence that this is the right next experiment for T04 is moderate, and it rests on reasoning only. No new data exists.

---

## 1. Convergent (both candidates)

- **The target quantity is the signed paired gap per draw.** Both candidates measure the knapsack minus `s0le` score on the 8-family macro for each matched calibration draw and each target budget. They report the three gaps per budget and their across-draw sample SD against C-0032's thresholds: SD ≥ 0.7 macro points plus a sign change supports it, and SD < 0.3 with stable signs counts against it. [OBS:knowledge/claims.jsonl]
- **The archived gaps are single-draw.** The archived values are +0.87 [+0.11, +1.60] at 5.155 GiB and +1.06 [+0.38, +1.75] at 5.762 GiB (knapsack minus `s0le`, paired 95 % CI from item resampling). These intervals contain no calibration-draw variance. [OBS:CHARTER.md §4] [INFER]
- **Matched draws.** A matched draw uses the same calibration source, sample size and preprocessing, with different samples. Within a draw, both arms and both budgets use the identical calibration examples. [INFER]
- **The knapsack stays intact.** Its archived allocation is evaluated unchanged, as a comparator only. No seeding, swaps, hybrids or matching. [INFER]
- **Logits and tokens.** Both candidates report per-task results at each budget and keep the generated tokens and logits. [INFER]
- **No fresh success claim.** Reusing the archived verdict items answers a reproducibility question about the archived advantage. It does not count as a fresh section-7 success claim. [INFER]

## 2. Divergent (survived review)

**From A:**
- **Nearest previous attempts.** FAC (Fisher-aligned calibration, Dec 1) re-chose the calibration *tasks used to price a metric*, not the AWQ quantizer sample, and was closed for transfer failure. G-0144 (`jkqk`, the q/k vs v/o attention split, Dec 2) noted that changing q/k bits "also changed the AWQ scale tuple". So AWQ scales are known to depend on the configuration, but sensitivity to the calibration sample was never measured. No graveyard entry covers calibration-draw variance, so nothing is being revived. [OBS:context/LEDGER.md] [OBS:knowledge/graveyard.jsonl]
- **Quantizer replay.** Re-quantizing with the original draw must reproduce the archived models. This is the main way the experiment could fail silently. Per reviewer R2, the replay targets are the four archived 5.155 / 5.762 models, not the 4.548 `s0le` json_kv value. [INFER]
- **Unknown calibration setup.** The codebase's AWQ calibration corpus, sample count, sequence length and seed are unknown. The cheapest check is to read the AWQ calibration loader. This is a prerequisite for defining a "matched draw". [INFER]
- **Rules question for the PI (non-blocking).** Is re-quantizing the unchanged knapsack allocation under a calibration perturbation shared by both arms an allowed use of an unchanged comparator? Both reviews accepted that it is in scope. It is still flagged. [INFER]
- **Secondary item diagnostics:**
  - per-item gold log-probability and top-1 decision margins;
  - the per-item flip rate between draws within an arm, compared with the flip rate between arms within a draw. [INFER]
- **Secondary weight diagnostic (A's Proposal 2).** The per-linear relative change in AWQ scales and dequantized weights between draws, by layer type and bit-width. It is compared with the between-arm weight difference on layers where both arms have the same bit-width. If key projections turn out to be draw-sensitive, that bears on C-0034 (the hypothesis that attention-key precision predicts long-context retrieval loss). [SPEC]
- **Cross-thread implications.** A reversal would require reinterpreting C-0003 (even a benchmark oracle over the five knapsack-independent arms trails the knapsack by 1.01 / 0.92 macro), T01 / T02 (the TREC coarse mechanisms), and C-0023 (power and paired variance of the joint verdict). [INFER]
- **Broader archive screen (A's Proposal 3, ranked low).** One extra draw for the five knapsack-independent arms, logit-only. [INFER]

**From B:**
- **A three-way decision table** with an explicit middle outcome: the magnitude changes without reversal, or the evidence is imprecise. In that case C-0032 stays hypothesized. [INFER]
- **Support requires resolution over items.** A reversal counts as support only if paired item uncertainty resolves the opposing signs. [INFER]
- **Joint question-cluster bootstrap** across arms, draws and budgets. It preserves questions shared between TREC coarse and fine and keeps the original task weights. It gives simultaneous intervals for the six gaps. [INFER]
- **Conditional reuse of the archived draw.** Archived draw-0 cells are used only after their calibration provenance, item hashes, hardware type and scoring are verified as aligned. If the archived draw cannot be verified, three fresh draws are run. [INFER]
- **Pipeline checks.** An identical-output copy must give gaps and spread of exactly zero. The two published gaps must be recovered from the archived outputs. [INFER]
- **One-item smoke test** before the full run. [INFER]
- **A timing-based feasibility check:** if the projected total exceeds the cap, return to S1 instead of launching. [INFER]

## 3. Conflicts

| Conflict | Position A | Position B | Cheapest resolving action and cost |
|---|---|---|---|
| Staging | Gate the full verdict on a log-prob ratio of at least 0.2 (logit stage about 5 A100-h). | Run the full comparison directly, subject to fitting the cap. | One part is settled by review, not by argument: both reviews found that the log-prob gate has no derived link to a macro sign flip (Dropped item D1). The remaining open question is only whether the full comparison fits the 64 GPU-h cap. The resolving action is a timed pilot: one calibration plus one complete-item evaluation of one cell on A100. Cost is about 3–4 A100-h (synthesis extrapolation), counted inside the cap. The timing settles affordability only. It cannot show whether a cheaper screen would detect benchmark reversals. |
| Cost per full evaluation | About 2.75–3 A100-h, extrapolated from one 12-01 PROJECT_recent entry (two hybrids, about 5.5 A100-h). | No estimate. 8 GPU-h per evaluation is the break-even allowance (5.33 for the 12-evaluation fallback). | The same timed pilot. It also reads elapsed times from equivalent archived jobs (CPU, about 0 GPU-h). |

**Rule used throughout (prereg and brief): run the full comparison if the timed projection fits the remaining cap. Otherwise do not launch, return to S1, and leave C-0032 untested.**

## 4. Dropped

- **D1 — A's log-probability stopping gate**, which also recorded C-0032 as "weakened" if the gate failed. R1 found it fatal: the mean gold log-prob can stay flat while near-margin items cross decision boundaries, and an unmeasured task can reverse the macro. R2 found the 0.2 / 0.5 thresholds uncalibrated and the "weakened" label unjustified. Log-probabilities are still collected, as secondary diagnostics only.
- **D2 — A's replay reference of json_kv at 4.548 GiB (−6.06).** That model is not a re-quantized arm (R1, R2). It is replaced by the replay of the four target-budget models.
- **D3 — The brief's claim that stable draws prove the lead "is an allocation effect"** (R1). Three stable draws count only against variability of the specified size under the tested calibration procedure. Rare reversals remain possible.
- **D4 — Literature refs.** A cited arXiv:2311.09755 and arXiv:2405.20835 from an earlier record, without re-verifying them. R1 cited them and arXiv:2608.15046 as related work. This synthesis did not locate them itself this session, so it emits no refs block. They remain in the shared literature record.

## 5. Ranked shortlist (experiments, by information gain per GPU-hour)

1. **Crossed calibration-draw replication of the two intact target pairs, with full verdict** (merged design, prereg below). It is the only proposal that measures C-0032's stated quantity: the sign and spread of the paired macro gap. It costs about 30–45 A100-h, a synthesis extrapolation within the 64 GPU-h cap.
2. **Per-linear weight-perturbation analysis (A's Proposal 2), run as a secondary on the same quantized models.** It costs almost nothing extra and shows where draw noise enters. It can only explain a measured reversal, not establish one.
3. **One extra draw for the five knapsack-independent arms, logit-only (A's Proposal 3).** It costs about 4–5 A100-h (A's estimate). It bears on C-0003's reliability but does not test the knapsack-vs-`s0le` sign or the benchmark ranking. Defer it until item 1 is read.

## 6. Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0032","status":"hypothesized","notes":"Iteration 8 synthesis registered a crossed experiment: both unchanged allocations (knapsack and s0le) at 5.155 and 5.762 GiB, three matched AWQ calibration draws, full HELMET-200 plus LongBench-16K verdict, with a joint question-cluster bootstrap. A log-probability gate was rejected because mean gold log-probability has no derived link to a macro sign flip. The archived multiple-comparison analysis (taskwise Holm correction) found that trec_fine survived at 5.155 GiB and trec_coarse, samsum and multi_news survived at 5.762 GiB. That analysis does not establish that these tasks alone carried the aggregate gap. Any status change requires a passed experiment audit."}
{"op":"update","id":"C-0015","status":"open","notes":"Iteration 8 synthesis: the crossed draw-by-allocation experiment preregistered for C-0032 (knapsack and s0le at 5.155 and 5.762 GiB, three matched AWQ calibration draws) is the seed-by-allocation contrast this question asks for. It also reports per-arm task scores across draws as a reproducibility reading."}
```

---

~~~prereg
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
~~~

---

~~~brief
**What changed.** The calibration-draw question for the knapsack's lead is now a registered, affordable experiment with a complete decision rule. Nothing has been measured yet.

**Question.** The knapsack baseline beat `s0le` by 0.87 points at 5.155 gibibytes (GiB) and 1.06 points at 5.762 GiB. `s0le` is the allocation our search picked by matching the full-precision model's predictions on prose. The score is the average over eight benchmark families. Each lead comes from a single run of the weight quantizer's calibration step. Could the lead flip if only the calibration sample changed? This is hypothesis C-0032, supported by reasoning only.

**Result.** Both models propose re-quantizing both allocations, unchanged, with three matched calibration samples (the same examples for both). Each is scored on the full benchmark at both budgets with tokens and logits. A short timed pilot decides whether the run fits the 64 GPU-hour cap. If it does not, we stop and the question stays untested.

**Why we think so.** Reasoning only. The archived confidence intervals reflect which benchmark items were drawn, not which calibration sample was used.

**What would prove it wrong.** At both budgets, all three gaps favour the knapsack, their standard deviation is below 0.3 points, and every item-level interval is narrower than ±0.5 points. That counts against variability of the proposed size under this calibration procedure. Rare flips would not be ruled out.

**Disagreements.** One model wanted a cheap log-probability screen to stop early. Both reviews rejected it because it cannot detect benchmark reversals.

**Next.** First, read the calibration code and check that the archive can be replayed. Then the full run, about 26–42 A100 GPU-hours (extrapolated). Please confirm that re-quantizing the unchanged knapsack allocation this way is allowed.
~~~