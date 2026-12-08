Both candidates are read and A's ledger figures are checked; writing the review now.

# Phase B blind review: thread T05, C-0033 (search seeds select distinct near-ties)

## Summary
Both candidates test C-0033. The claim is that re-running the fixed-budget stage-2 allocation search on Qwen3-8B with a different random seed would pick a materially different allocation, with a prose-fidelity score J (token-averaged JSD to FP16 on 16 gov_report documents) inside J's repeatability band, and a different benchmark macro. Candidate A is more useful. It is staged correctly: a free CPU bootstrap comes first, and a single-seed GPU run fits the 64 GPU-h cap. It also spots that the claim's "≥1 macro point" threshold cannot be told apart from benchmark noise. Candidate B gives one proposal (three seeds) whose cost it never estimates and which very likely exceeds the cap. Its exact-match score-cache idea is still the best cost-reduction idea in either answer. I checked every ledger figure A cites against `context/LEDGER.md` and they are correct. Neither candidate cites papers, so I found no fabrication.

## Shared blind spot (both candidates)
The R11 finding (`context/PROJECT_recent.md`, 12-02 04:45 entry) reports that at 5.155 and 5.762 GiB, all three knapsack parts are absent from the stage-1 sets that define the stage-2 product space. Stage 1 is the per-axis search that builds the candidate set the product search runs over; the knapsack's parts are attention-W, MLP-W and joint KV/pruning. So a stage-2 seed re-run, by construction, searches a space that already excludes the knapsack's region.

C-0033's parent is C-0011, the question of whether a knapsack-independent pool contains a config that beats both baselines (generator vs selector problem). For that question, a "supported" C-0033 would mean only that there is variance inside a restricted space. Neither candidate says whether the seed re-run also re-runs stage 1 or only stage 2. Both should state this, and the ledger consequence should note that a stage-2-only re-run cannot bear on reachability.

## Candidate A

**Fatal flaws:** none.

**Evidence problems:** none. I verified each cited figure in `context/LEDGER.md`:
- the MAD study (G-0112): mean absolute macro gap 1.10 for J-tied pairs versus 1.08 for random pairs;
- G-0123: an in-band arm only 0.001 ln J from the minimum lost 2.54 macro;
- G-0117: a document-noise floor of 0.02 ln J;
- item-half full reliability of 0.84 (Nov 30 row);
- about 35 A100-h for 8 configs (`context/PROJECT_recent.md`, 12-01).

**Fixable weaknesses:**
1. **The noise control in P2(d) is likely degenerate.** P2(d) re-scores `s0le` on the same items and the same GPU type. Generation is presumably deterministic, which is consistent with the L40S re-measurement matching the stored log-probs. A re-score would then give a near-zero spread and make any macro gap look "beyond noise". The right comparison is the paired query-cluster bootstrap CI of the pick-minus-`s0le` macro, as B proposes, plus the random-pair baseline. This would also save about 9 A100-h.
2. **The cost may exceed the cap.** The upper end is 48 GPU-h for the search plus 4 × 4.4 = 17.6 A100-h for verdicts, which totals about 65.6 GPU-h, above the 64 GPU-h cap. Dropping the re-scores (point 1) brings it to about 57 GPU-h. A should also state a stop rule in case the search runs long.
3. **P1 measures J-measurement instability, not seed instability.** A's own table admits that P1 cannot separate H-NT (seed near-ties with verdict differences) from H-VN (the picks differ but their verdict gaps stay within noise). More importantly, a document-bootstrap argmin over a fixed archive says nothing about which configs a different seed would visit. P1's "drop P2 if the effective number of picks is about 1" rule is therefore too strong. A stable argmin under document resampling does not imply that the search converges across seeds. The rule should demote P2, not cancel it.
4. **P1 depends on per-document J being stored in `iter_200.stats`.** A flags this itself, which is good. If the values are absent, P1 needs GPU re-scoring, and the cost line should say so.
5. **A deviates from the claim.** It uses one seed where the claim says three. The justification (the cap) is sound, but A should say explicitly that the claim's "span across three seeds" prediction becomes a two-point comparison (new pick vs `s0le`), and how that changes `falsified_by`.

**Unique value (keep in synthesis):**
- The critique that a "≥1 macro" span is uninformative when random pairs already differ by about 1.08 macro.
- The four-hypothesis table. Its H-UC hypothesis (seeds reach resolvably different J, meaning the search is under-converged) cleanly separates a search-method gap from a metric tie.
- CPU-first staging.
- The sanity checks: a synthetic archive with known effective pick counts, and replaying 2 rounds with the archive seed.

**Clarity:** this is good overall. "Within-budget allocation SD" needs its axes and standardization defined once, which B does better.

## Candidate B

**Fatal flaws:**
1. **The GPU-hour estimate is missing and the design probably cannot run under the cap.** The stage instructions require estimated GPU-hours within the per-experiment cap. B says the incremental cost is "unknown" and that it will enforce 64 GPU-h across three seeds. The ledger records 31–48 GPU-h per full stage-2 run (G-0093). Three seeds are therefore roughly 93–144 GPU-h before any benchmarking, unless cache hits are very high. B does not estimate the cache-hit rate, even though it is cheaply computable from the archive. B's own fallback ("a partial trajectory cannot establish full-budget convergence") means that hitting the cap gives no answer. As written, the only proposal is likely to come back inconclusive.

**Evidence problems:** none fabricated. `process/PROCESS.md` exists. Most statements are honestly tagged [INFER].

**Fixable weaknesses:**
1. **The verdict thresholds are not calibrated to noise.** B keeps the claim's 1-point and 0.4-point thresholds. A three-pick max-minus-min range is upward-biased by noise: with random pairs already differing by about 1.08 macro, a range of three noisy picks will often exceed 1 point even when the picks are truly equal. B does propose a paired cluster bootstrap for the range, but the decision still keys on the raw range.
2. **There is no cheap prior check before committing GPU time.** A's P1 could have gated B's run.
3. **The replay of the archived seed is assumed to be CPU-only.** This holds only if the surrogate fitting is deterministic and every evaluated candidate is cached. B should say how it would detect nondeterminism (for example, from GPU surrogate training).

**Unique value (keep in synthesis):**
- **Exact-match score caching.** Reuse a stored J only for an identical config and identical scoring conditions, and count cache hits against the evaluation budget. This could cut the cost of a new seed substantially. The synthesis should estimate the hit rate first, which is a CPU job.
- Checking distances **among** the new picks, not only from the archive, since seeds might all converge on one new allocation.
- Locking the picks before opening benchmark outputs.
- Known-answer checks: two serializations of the same allocation give distance 0, and identical outputs under fictitious seed IDs give a macro difference of 0.

**Clarity:** this is good, and the explanation of J is self-contained. B gives only one proposal (up to 3 were allowed), so there is no ranking to compare against.

## Head-to-head
A is more useful for T05's next step. It gives a zero-GPU discriminating check, a one-seed GPU run that fits the cap (once the degenerate re-score control is replaced by a paired bootstrap), and a correct diagnosis that the claim's thresholds sit at the noise level. B's single proposal lacks a cost estimate and likely exceeds the 64 GPU-h cap. The synthesis should take A's structure and add B's exact-match caching (with a CPU estimate of the hit rate), B's among-pick distances, and the pick-locking step. It should also state that a stage-2-only seed re-run cannot reach the knapsack's parts, per the R11 stage-1 restriction finding.

```verdict
preferred: A
fatal:
  A: []
  B: ["No GPU-hour estimate; three full stage-2 seeds at 31-48 GPU-h each (G-0093) very likely exceed the 64 GPU-h per-experiment cap, and the stated fallback makes a capped partial run inconclusive"]
fabrication_suspected:
  A: []
  B: []
```