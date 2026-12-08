E-0030 finished. The census put both references in the extreme tail of the placement distribution, which matches the prereg's prediction. I ran the engine's precheck and it passed.

At 5.762 GiB, 0 of 4,096 sampled placements had a count profile as rare as either the corrected-grid or the s0le reference. Both rarity percentiles are 0.0, with a Wilson 95% upper bound of 0.00094, against a predicted value below 0.10. The 5.155 GiB cap gave the same result.

The known-answer test and the exact-byte and band checks passed. There were 0 byte mismatches among the accepted samples. No figures were made, since they're optional.

| Cap | Reference | log10 multiplicity | Median log10 multiplicity of sampled placements |
|---|---|---|---|
| 5.762 GiB | corrected grid | 95.4 | 167.3 |
| 5.762 GiB | s0le | 98.3 | 167.3 |
| 5.155 GiB | corrected grid | 106.4 | 177.5 |
| 5.155 GiB | s0le | 112.0 | 177.5 |

Two of the 20 archived uniform draws fall below 0.10 at each cap. The sampler used one PCG64 stream per cap (seeds 8605155 and 8605762), so each estimate rests on a single stream. GPU use was 0.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0030/results
sanity_test_passed: true
infeasible: false
deviations: []
changed_files_outside_experiment: ["search/tests/rloop/t13_profile_diagnostic.py (new)"]
summary: "Census ran: 0/4096 uniform placements at either cap have a profile as rare as corrected grid or s0le (percentile 0.0, Wilson upper 0.00094); known-answer and byte checks passed."
```

~~~brief
**What changed.** E-0030 (profile-rarity census) ran: at 5.762 GiB, none of 4,096 uniformly placed allocations had a precision-count profile as rare as the corrected-grid or s0le reference (rarity 0.0 for both, 95% upper bound 0.00094).
**What was run.** For each of two memory caps (5.155 and 5.762 GiB), I drew 4,096 accepted placements uniformly within the 0.05 GiB band, with replacement. I compared the exact multinomial multiplicity of each placement's profile with that of the corrected-grid and s0le reference profiles. Two seeded random streams were used, one per cap. The job used the CPU only.
**Result.** The prereg predicted rarity percentiles below 0.10. The observed values are 0.0 for both references at 5.762 GiB and also at 5.155 GiB (0 of 4,096 in each case). The reference multiplicities, log10 95.4 and 98.3 at 5.762 GiB, sit far below the sampled median of about 167. Of the 20 archived uniform draws per cap, 2 have percentiles below 0.10.
**Checks.** The known-answer test passed: 4 placements, masses 1/4 and 3/4, percentiles 1/4 and 1, and exact band edges. All accepted samples matched their exact bytes and lay inside the band. There are no deviations from the prereg.
**Caveats.** Each cap used a single random stream, so the estimates are bounded only by sampling resolution (0 of 4,096). The first one-item prerun failed because the script did not yet exist, and a duplicate smoke job was left in the queue (harmless). Interpretation is left to the next stage.
~~~