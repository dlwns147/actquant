# Blind review of the two Stage S1 (diagnose) proposals for thread T09: C-0041, "compression corrects FP16 reference errors"

## Summary
Both candidates propose the same core experiment. It runs on CPU over archived outputs and splits each compressed arm's exclusive wins (items that only one of the two arms answers correctly) by whether the FP16 model got that item right. The two arms are the knapsack comparator and s0le, the J-selected pick. Neither candidate has a fatal flaw in its top proposal. A specifies that one experiment more carefully: it gives a worked fixture with exact expected numbers, it does not threshold graded scores, and it states the alignment preconditions. B adds the one measurement that really separates the hypotheses, a margin-matched comparison of correction rate against spoil rate (P2). B's third proposal (P3) breaks charter constraints and should not survive in its current form. I narrowly prefer B, because its P2 has the most information value per GPU-hour of anything in either candidate. I am moderately confident in that preference.

## Candidate A

**Fatal flaws.** None. The single proposal is admissible: it costs 0 GPU-h, uses no fresh verdict items, involves no knapsack-derived configurations, and tests C-0041's registered falsifier directly.

**Evidence problems.**
- The citation `arXiv:2407.09141`, *Accuracy is Not All You Need*, is a real paper on correct↔incorrect flips under compression, and the attribution is appropriate. I found no fabrication.
- `[OBS:knowledge/claims.jsonl]` is used for the "knapsack beats FP16 on TREC coarse" statement. That statement is actually C-0008, a TREC coarse accuracy observation: FP16 0.680, s0le 0.680, knapsack 0.789. The tag should name that claim. This is minor.

**Fixable weaknesses.**
1. A names a third hypothesis, "both arms correct at comparable rates". It does not name the stronger alternative: that corrections are near-tie flips any perturbation would produce. Under that alternative, an excess count of FP16-wrong wins for the knapsack would not mean the knapsack's allocation is special. The fraction, count and contribution contrasts cannot separate this from real correction. A margin-conditioned analysis can, and B's P2 is one.
2. A says a missing FP16 run makes the comparison "unavailable", but gives no cost or plan to fill the gap. Whether FP16 verdict outputs exist on HELMET-200 and LongBench-16K is the main practical unknown. C-0008's FP16 numbers came from an L40S renaming run on ICL tasks only.
3. The support rule requires positive lower bounds on three contrasts in the same family at both budgets, under simultaneous 95% bounds. On archived panels of 200 items per task, this has very likely low power. A gives no power estimate, so the most likely outcome is "retain as hypothesized". A should say this up front.

**Unique value.**
- The four-item fixture checks the join and scorer against exact expected outputs: fractions 2/2 and 0/1, +50 / −25 / +25 percentage points, and sign reversal when the arm names are swapped.
- A also requires that the stratum contributions add back up to the official paired difference.
- A refuses to binarize graded scores; it reports contributions for FP16 zero, partial and full credit instead.
- A records how each gain arose (label-score reversal versus parsing or formatting) from tokens and logits.
- A notes that count and contribution are algebraically linked, so they are not independent confirmations.

**Clarity.** The text is good. "Prose-fidelity metric" (J) is not defined.

## Candidate B

**Fatal flaws.** None in P1 or P2. P3 has disqualifying problems, but it is ranked last and explicitly deferred:
- It scores benchmark items on L40S. The charter requires A100 or H200 for benchmarks.
- It uses up fresh banking77, clinic150 and json_kv items on a diagnostic. These are the only verified fresh families, and they are reserved for the prospective verdict.
- It needs FP16 runs on those fresh items, which are not in its cost estimate.
- It overlaps with T07's uniform-sampling scope.

**Evidence problems.**
- `[OBS:C-0008]` correctly supports the TREC coarse, TREC fine and Banking77 numbers.
- B cites no papers, so there is nothing to fabricate.
- B's 4–8 GPU-h figure for an FP16 verdict pass is honestly labelled as a guess.

**Fixable weaknesses.**
1. **Sanity-check hardware.** P1's known-answer check says "TREC coarse must reproduce C-0008". C-0008 was measured on L40S, while the verdict archive is A100. A failure to reproduce could be a hardware effect, not a pipeline bug. B should name the matched FP16 run, or loosen the check to direction only.
2. **Arbitrary cutoffs.** P1 thresholds native metrics into right/wrong at the item level without saying where the cutoff goes, and adds a "material (≥ 25 %)" share threshold. Both are arbitrary cutoffs of the kind the charter disfavours. A's split into FP16 zero, partial and full credit is better.
3. **H-pres prediction is too strong.** The table predicts f_K − f_S < 0 under H-pres (preservation), where f_K and f_S are the FP16-wrong fractions among the knapsack's and s0le's exclusive wins. Preservation only implies that f_K is low. It says nothing about s0le's exclusive wins. That cell should read "≈ 0 or < 0".
4. **P2 data limits.** P2 relies on "stored logit passes" having FP16 gold-vs-chosen log-odds for generative tasks, which the archive may not contain. The cheapest check is to list the `search/save/logit/` contents for an FP16 arm. On ICL items, the first-token margin may also be the wrong quantity, because C-0008's context says ICL decisions lie in answer identity, not in the first token.
5. **No pipeline fixture.** P1 has no equivalent of A's synthetic join test.

**Unique value.**
- **P2, margin-matched correction rate versus spoil rate.** This is the only proposed measurement where H-ref (real correction) and H-flip (symmetric near-tie noise) predict different outcomes. It costs 0 GPU-h on the same job.
- **The symmetric-perturbation sanity check**: correction rate equals spoil rate at margin 0.
- **The FP16-vs-FP16 determinism check.**
- **A plain availability check** for FP16 verdict outputs, with a fallback.
- P3's idea of a null distribution of corrections from metric-free random compression is worth keeping as a future question, but only on historical or regenerated items with A100 scoring.

**Clarity.** The text is good, with each ID and term explained. The mention of the "E-0001 clustering" needs one line: it is the query-cluster deduplication used for the paired bootstrap.

## Head-to-head
Both top proposals measure the same thing, and A specifies it more rigorously. The question that matters for the next stage, though, is whether the knapsack's FP16-wrong wins are a real, allocation-specific correction or just near-tie noise. Only B's P2 answers that, at zero extra cost. The synthesis should take A's P1 specification (fixture, contributions that add back up, no binarization, route recording), add B's P2 margin analysis and availability check, and drop P3 as written.

```verdict
preferred: B
fatal:
  A: []
  B: ["P3 (deferred, rank 3) scores benchmarks on L40S and consumes reserved fresh verdict items for a diagnostic; must be dropped or redesigned"]
fabrication_suspected:
  A: []
  B: []
```