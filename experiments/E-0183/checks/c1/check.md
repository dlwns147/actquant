**The finding contains a material sign error.** C5q loses to DB7T on MATH by 14.5 percentage points and wins on Zebra by 16.7 points. The frozen R2 rejection is correct.

### Numerical check

Reconstructed counts from `results/analysis183.json:3–73`, using the scoring definitions in `code/analysis183.py:11–21`.

| Panel | Arm | Correct | Capped | Finished accuracy |
|---|---|---:|---:|---:|
| MATH200 | HX1017 | 161 | 31 | 95.3% |
| | B2T | 167 | 25 | 95.4% |
| | DB7T | 137 | 58 | 96.5% |
| | C5q | 108 | 89 | 97.3% |
| | B2cT | 42 | 158 | 100% |
| Zebra546 | HX1017 | 461 | 74 | 97.7% |
| | B2T | 135 | 117 | 31.5% |
| Zebra150 | C5q | 127 | 23 | 100% |
| | DB7T | 102 | 30 | 85.0% |

All tabulated point estimates agree. Zebra546 retention is 463/546 versus 141/546, a −59.0 pp difference. B2cT versus B2T is −125/200 = −62.5 pp.

The reported within-investigation confidence intervals match `results/analysis_out.txt:10–19`. The bootstrap implementation pairs by item ID and uses the declared seed and resample count. The raw `/SSD` score files are unavailable locally, so independent bootstrap reproduction, token identity, and the cross-investigation paired intervals remain unverified.

### Additional findings

- **Allocation and memory.** `results/A.json:63–69` supports 359/316/229 differing heads and 25/0 for the controls. The layer histograms and byte differences agree. The engine ledger gives 6,997,760 + 24 × 4 = 6,997,856 bytes for all scored plans. Old B2 is 512 bytes higher. Old B1, B2c and DB7 have analytical totals in `A.json:4–9` but are absent from the engine ledger (`code/ledger183.sh:6–8`).
- **Predictions.** P2 only partially holds. Its frozen MATH range was +4 to +9 pp, observed +3.0, and B2old was stopped. P3's frozen text assigns 25% to the stated no-win prediction, whereas the finding reports 75% (`results/frozen183.md:34–35`).
- **Interpretation.** The sensitivity ablation is supported by `../E-0178/code/dp178.py:44–47` and `code/mk183.py:12–26,68`. Its large equal-budget MATH contrast is credible at the aggregate level. The claim that the 512-byte correction explains nothing is unsupported without the bridge. Historical B2 scored 87.5% versus B2T's 83.5% (`../E-0178/results/poc178.log:12`).
- **Historical comparison.** E-0178's −61.7 pp was two-seed Zebra accuracy, whereas −59.0 pp here measures single-seed retention (`../E-0178/results/conf178.log:5`). The qualitative failure recurs. Exact retention reproduction is unestablished.
- **Cost.** Worker submission-to-completion intervals total approximately 3.69 GPU-hours, including waiting, before the claimed 0.1 ledger hours (`jobs.jsonl:3–18`). The stated 4.9 GPU-hours exceeds this accounting. `jobs_remote.jsonl` is unavailable.
- **Scope.** The nine completed arms and fourteen stopped arms agree with the queue and notebook. The development-data limitation is appropriately disclosed. No independent generalization claim follows.

```text
verdict: problem
level: recomputed
problems: [finding.md:37 reverses C5q versus DB7T MATH sign, finding.md:32 overstates P2 and changes P3 probability, finding.md:36 excludes an unmeasured budget effect, finding.md:35 claims exact retention reproduction across different metrics, finding.md:11 overstates engine-ledger coverage, finding.md:39 GPU-hours conflict with jobs.jsonl:3–18]
settle_by: Run the frozen B2old MATH200 bridge against existing B2T rows with identical engine and seed, reporting paired accuracy and cap differences. Estimated 0.3–0.5 GPU-hours on one RTX PRO 6000.
```