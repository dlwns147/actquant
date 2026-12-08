# Audit E-0035

## Recomputed verdict

**KILL under the locked exact-match rule. The submitted `per_unit.jsonl` scores HOLD.** The difference comes from how the runner scores generated text. The preregistered smoke compares the entire stripped response with the expected value. The full runner instead extracts the first hexadecimal string of at least six characters and compares that string with the answer.

The runner retained both scores, so the correction requires no inference rerun. All **2,048** calibration and dense responses have `smoke_text_match=false`. Under the locked rule, all eight allocations tie at zero in both calibration layouts. The registered ascending-hash tie-break selects allocation **3** (`65e7c12c…`) twice. That satisfies the `same_pick` kill row. The scientific conclusion is narrow: neither layout distinguished allocations on exact-format accuracy in this pilot. The identical choice came from the tie-break. [Preregistration](experiments/E-0035/prereg.md) · [Full runner](search_tests_rloop/t19_gap.py) · [Locked hashes](experiments/E-0035/results/raw/lock.json)

| Registered row | Submitted value and uncertainty | Locked whole-response score |
|---|---|---|
| Win `pick_gain_pp > 10` | +0.78125 pp, paired LR 95% CI [−4.983, +6.628]. Fails. Even the upper bound is below 10. | 0 pp, paired LR 95% CI [−1.489, +1.489]. Fails. |
| Win `pick_gain_lcb_pp > 0` | −4.983 pp. Fails. | −1.489 pp. Fails. |
| Win `rho_skipped > 0.60` | 0.8623, paired bootstrap 95% CI [0.5150, 0.8982]. Passes on the point estimate. The interval crosses 0.60. | Undefined because all rates tie. Registered engine value −2. Fails. |
| Win `rho_gain > 0.20` | 0.2179, paired bootstrap 95% CI [−0.0336, 0.3480]. Passes by 0.0179, within sampling uncertainty. | Undefined, engine value −2. Fails. |
| Kill `pick_gain_ucb_pp < 0` | +6.628 pp. Fails. | +1.489 pp. Fails. |
| Kill `same_pick > 0.5` | 0, fixed locked hashes 3 and 5. Fails. | 1, fixed hashes 3 and 3. **Passes.** |

The submitted paired table has 113 both right, seven skipped-only, six ordinary-only and two both wrong. The 13 discordant `per_unit` rows give \(100(7-6)/128=0.78125\) pp, consistent with `metrics.json`. I inspected the submitted LR endpoints and the 2,000-resample rank intervals. I independently derived the corrected LR interval from the registered inversion: with zero discordances its endpoints are \(\pm100[1-\exp(-3.84146/(2n))]\). The two endpoint rows and hash identity each have one aggregate unit, so their reference-scorer bootstrap intervals collapse to their recorded values. A scientific rank interval is undefined on the corrected data because every resample is constant. [Per-unit scores](experiments/E-0035/results/per_unit.jsonl) · [Metrics](experiments/E-0035/results/metrics.json) · [Finalizer](experiments/E-0035/code/finalize.py)

## Per level and outputs

The experiment covers one model, Qwen3-8B, one synthetic retrieval task and one dense memory cap. The following counts show where the parser produced the apparent ranking.

| Allocation | Ordinary parsed / 64 | Skipped parsed / 64 | Dense parsed / 128 |
|---:|---:|---:|---:|
| 0 | 57 | 52 | 119 |
| 1 | 40 | 23 | 98 |
| 2 | 64 | 38 | 93 |
| 3 | 64 | 61 | 119 |
| 4 | 54 | 50 | 85 |
| 5 | 64 | 62 | 120 |
| 6 | 64 | 60 | 103 |
| 7 | 0 | 0 | 0 |

Ordinary calibration had four perfect parsed scores and selected allocation 3 by hash. Skipped calibration selected allocation 5 by one answer over allocation 3. Allocation 5 also achieved the highest observed dense parsed score. Consequently, even the best allocation in the pool could improve on the ordinary pick by only **one answer**, against a win threshold requiring at least 13. The parsed result measures a change in ranking, but the observed pool offered too little headroom for a selection win. [Calibration lock](experiments/E-0035/results/raw/lock.json) · [Dense metrics](experiments/E-0035/results/metrics.json)

| Dense level | Skipped-only / ordinary-only | Parsed gain, pp | Parsed skipped ρ | Parsed ρ gain |
|---|---:|---:|---:|---:|
| Even | 2 / 2 | 0 | 0.898 | 0.107 |
| Odd | 5 / 4 | +1.5625 | 0.762 | 0.217 |
| 000–031 | 1 / 0 | +3.125 | 0.898 | 0.190 |
| 032–063 | 3 / 3 | 0 | 0.855 | 0.322 |
| 064–095 | 3 / 3 | 0 | 0.683 | 0.402 |
| 096–127 | 0 / 0 | 0 | 0.862 | 0.058 |

I recounted the discordances by `half` and `query_block` and used midranks of the eight dense rates against the full calibration rankings. The first block supplies the entire net gain. No level clears the 10-point selection threshold. The rank-gain threshold passes on odd queries and in the two middle blocks. The dense split-half correlation is 0.898. The reference scorer attaches `by` fields only to query units, so it gives no level-specific values or intervals for the five aggregate prediction rows. I did not reproduce subgroup bootstrap intervals. [Per-unit scores](experiments/E-0035/results/per_unit.jsonl) · [Reference scorer](scripts/score.py)

Under whole-response scoring, every allocation has zero successes in every table cell. Each half and block therefore has gain 0, undefined correlations, engine rank fields −2 and the same calibration pick. Applying the registered LR formula within levels gives endpoint rows of approximately −2.96 and +2.96 pp per half, and −5.83 and +5.83 pp per block. The same-pick kill applies throughout.

**Query `12097/0` shows what changed.** Allocation 5 generated 34 tokens, giving the correct `45b485940ae811cd` inside a sentence with backticks, followed by a blank line and “This”. The full runner awarded a success. Allocation 3 spent all 64 tokens describing the task and stopped mid-key. Its output contained no parsed value. The first gold-token logits were nearly identical, 14.125 and 14.188. Allocation 5 reached the answer at decode step 17, where the gold logit was 35.0 and the teacher-forced span log probability was −0.000023. Allocation 3’s reported boundary fell back to the prompt end, where the span log probability was −9.876. Those boundary measurements condition on different text. Competitor margins were unrecorded. [Generated outputs](experiments/E-0035/results/outputs.jsonl)

All nine dense parser failures for allocation 3 and all eight for allocation 5 were labeled malformed. Their malformed responses averaged 57.8 and 61.8 generated tokens, respectively, compared with 48.5 and 35.5 for parsed successes. Other allocations had different failures: allocation 4 produced 18 prefix-preserving suffix errors on dense queries, and allocation 7 produced 127 malformed responses and one suffix error. No dense response was labeled a wrong-record copy. [Output and signal summary](experiments/E-0035/results/metrics.json)

## Validity

- **PASS — coverage.** The raw shards contain 64 calibration queries per allocation in each short layout and 128 dense queries per allocation, totaling 1,024 calibration and 1,024 dense evaluations. The per-unit file contains all 128 paired gains and 1,024 allocation-level dense scores.
- **FAIL — production scorer.** The submitted rows follow the scorer used by the full runner. Its `exact_match=parsed == answer` differs from the locked `text.strip() == answer`. The embedded one-item smoke scored allocation 0 false in every layout. The A100 sanity runner awarded parsed successes in every layout for that allocation.
- **PASS — fit/evaluation separation.** Smoke, calibration and dense query namespaces use seeds 11897, 11997 and 12097. The calibration lock uses calibration rows alone. The dense phase checks the lock digest and frozen pool before generating dense evaluation queries.
- **PASS — matched baseline.** The ordinary and skipped arms shared queries, token hashes, eight allocations, greedy decoder, BF16 execution and A100-80GB hardware. Both used 16,320 physical prompt slots. Skipping moved the last rotary index from 16,319 to 24,511. Dense used the same last rotary index and 24,512 physical slots.
- **PASS — registered rivals.** The full dense pool permits the rank and split-half comparisons, and the calibration ties expose weak allocation separation. Under strict scoring, the all-zero rates prevent a scientific rank comparison. The data cannot distinguish a dense-content effect from a cache-occupancy effect.
- **FAIL — job timestamps.** All 12 launches in `jobs.jsonl` have end records. The 12 original job logs have execution stamps, but the ledger uses launch-based absolute times. For dense 6–7 it gives 1796370389–1796373109 while the log gives 1796385578–1796388298. Both durations are 2,720 seconds. Four earlier dense submissions appear only in the submission manifest; their scheduler dispositions were unverified.
- **PASS — preregistration lock.** The SHA-256 of `prereg.md` matches `prereg.lock`, `9395ce680cce19632c6349affe8a5636add20ebb36034ab8431b02ab6660c8f2`.
- **PASS — forward-path sanity.** The A100 record for allocations 0 and 4 shows matching ordinary/skipped token hashes, the registered rotary and physical offsets, identical zero-gap replay tokens and zero first-gold-logit difference. The projection was 11.42 GPU-hours and 2.86 wall-hours, within budget.
- **FAIL — complete smoke and fixture verification.** Sanity evidence is in `results/raw/`, with no `results/smoke/` directory. A100 sanity and full jobs invoke the same runner path. Its byte identity across jobs was unverified. Parser fixtures are present. I found no recorded execution of the registered known-rank, constant-rank or paired win/loss/same-pick analysis fixtures. [Sanity record](experiments/E-0035/results/raw/sanity_summary.json)
- **PASS — aggregate and figure reconciliation.** The submitted aggregate values match the parsed-score calculation. No figure was present under `results/`.
- **PASS — citations.** The preregistration cites no titled external publication. There was no bibliographic title to verify.

```audit
pass: false
verdict: kill
interval: "Locked whole-response gain 0 pp, paired LR 95% CI [-1.489, 1.489]. Submitted parsed gain +0.78125 pp, paired LR 95% CI [-4.983, 6.628]. The corrected kill is triggered by same_pick=1."
blocking:
  - class: D
    flip: "hold -> kill"
    bound: "All 2,048 whole-response scores are false. Both calibration rankings tie across all eight allocations and their smallest hash belongs to allocation 3."
    finding: "The production parser credited values embedded in noncompliant responses, changing both the rankings and the registered same-pick decision."
    fix: "Use the stored smoke_text_match field for calibration and dense exact match, reapply the locked hash tie-break, and regenerate the rows. Retain parsed-value accuracy as a diagnostic."
nonblocking: []
```