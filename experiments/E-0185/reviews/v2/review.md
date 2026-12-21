**Keep the oracle experiment, but change its rejection rule before running it.** The most useful next result is whether future-read visibility explains damage beyond residual size. That determines whether to develop a new state-width cost model or redirect the effort toward the codec itself.

### What the existing evidence establishes

- The all-layer anomaly warrants replication. After correcting the decoder, exact restoration on all layers increased nontermination by **5.5 pp [1.0, 10.5]** relative to restoring J alone (`E-0184/results/d1/finding_d1nb.md:19–21`). Phase A is justified.
- Ongoing answer-phase quantization already has strong causal evidence. On the selected B2T panel, stopping quantization immediately after `</think>` raised format retention from **27.1% to 100%** (`E-0184/results/exp3/finding.md:9–15`). The fresh x4 experiment establishes whether that deficit generalizes.
- Neither result identifies which residual directions matter. That is the remaining gap relevant to G-80, G-107 and G-112 (`CHARTER.md:14–22`, `process/goal_sources.md:144–149`).

### Make the oracle experiment decisive

**1. Require equivalence evidence for rejection.** `code/ana185.py:263–265` rejects the mechanism whenever the X−R interval includes zero and the point estimate is smaller than F/3. That permits rejection even when the interval contains a substantial oracle advantage.

Bootstrap the paired contrast relative to F jointly by history. Require the entire interval to lie within a prespecified equivalence margin before rejecting a practically meaningful oracle advantage. Otherwise report unresolved. Also justify the margin against the measured oracle capture fraction. Removing 6.25% of residual energy need not recover one-third of the full-removal effect.

**2. Make energy matching a decision gate.** `code/hook185.py:96–107,283–298` allows each basis to remove whatever energy it can attain. `code/ana185.py:255–265` reports shortfalls without conditioning the verdict on them. Consequently, X can beat R or Xw because it removes more energy.

On forced rows, compute a common attainable target from the recorded residual and comparison bases, then verify actual removed and remaining energy in the intervention runs. If matching fails materially, withhold the directional verdict. Report the fraction of future-read energy each intervention actually removes as a manipulation check.

**3. Separate predictor adequacy from directional adequacy.** Exp 0 judges the full-rank causal score against residual size, whereas Exp 1 intervenes in the top-eight query subspace (`step.md:47–55,74–79`). A successful head ranking does not establish that this subspace captures the oracle directions. Use the already planned V-versus-X capture measurement directly when interpreting a causal null.

### Which ideas to pursue

The decision idea is the strongest eventual route to the user's deliverable. GGA already prices candidate widths with historical-state residuals and squared loss gradients (`knowledge/literature/2610.39931.md:20`). The proposed Fisher diagnostic is informative, but it does not reproduce that competitor. Preserve the prospective equal-byte disagreement test before claiming a better allocation model.

The design idea's deferred materialization remains worth retaining. Exp 1 cannot establish whether reducing re-encoding frequency helps independently of direction. The outside idea identifies another genuine boundary. The additive D channel deliberately excludes subsequent requantization of the correction. Its verdict concerns the direct transported residual, and a negative result leaves requantization-mediated damage open.

I would run the forced oracle comparison before committing the full free-generation budget. If oracle visibility wins and V captures it, continue to the behavioral arms. If X wins but V fails, improve the causal estimate. If a well-powered, energy-matched oracle comparison establishes equivalence, prioritize a live-versus-frozen requantization test before developing a read-based width rule.

```
next: change the step: retain Phase A, x4 and Exp 0, but amend the oracle rejection, energy-matching and directional-adequacy rules before GPU output.
why: E-0184/results/d1/finding_d1nb.md:19–21 and E-0184/results/exp3/finding.md:9–15 establish behavioral effects while leaving residual direction unidentified. E-0185/code/ana185.py:255–265 permits an inconclusive or energy-confounded oracle verdict.
test: 0 GPU-h for the decision-rule amendment and CPU synthetic checks, then use the already budgeted Exp 0 and forced Exp 1 rows. X advantage with adequate V supports behavioral testing, X advantage without V redirects predictor development, demonstrated equivalence redirects investigation toward requantization, insufficient precision remains unresolved.
blocker: The frozen rejection rule in step.md:86–89 treats failure to distinguish X from R as evidence of equivalence. The removal implementation in code/hook185.py:283–298 also permits unequal intervention strengths without a corresponding verdict gate.
```