E-0030, the precision-profile rarity census, passes the read-only audit. At the primary 5.762 GiB cap, none of 4,096 accepted placements from one seeded stream had a profile as rare as either corrected grid or `s0le`, the existing benchmark-free search pick. Both pointwise 95% Wilson upper bounds are 0.0937%, below the preregistered 10% cutoff. [OBS:experiment/results/census.json]

The preregistered decision is to record the coverage observation and keep C-0094, the question of what limits fixed-cost joint compression search, open. The census measured how often uniform placement reaches low-multiplicity profiles. Whether sampling those profiles more often improves benchmark scores remains open. [INFER]

### Conformance and checks

A profile counts how many layers use each option for each component role. Its multiplicity is the number of layer assignments with those counts. The implementation verifies identical options and costs within each role, then multiplies the role-wise multinomial counts and compares the resulting integers with an inclusive `<=`. The reused sampler weights proposals by completion counts and rejects placements outside the exact byte band. Both references and all 20 archived allocations per cap are in band. This was a diagnostic with fixed references, so training, evaluation splits, checkpoint selection and matched tuning were inapplicable. Benchmark outcomes did not enter the computation. [OBS:t13_profile_diagnostic.py] [OBS:e0013b_frame.py] [OBS:experiment/results/census.json]

The full run and successful smoke run both logged the known-answer fixture. The fixture enumerated four legal placements, recovered masses of ¼ and ¾ and rarity percentiles of ¼ and 1, and passed both inclusive-edge and one-byte-outside checks. The full census reported zero byte mismatches across 8,192 accepted placements. [OBS:experiment/results/smoke.json] [OBS:experiment/results/census.json]

### Numerical and execution checks

- For each of the four references, the saved count gives \(0/4096=0\). Substituting that count into the Wilson formula gives an upper bound of \(1.959964^2/(4096+1.959964^2)\approx0.00093698\), matching the census. The four point estimates also match `metrics.json` and `per_unit.jsonl`. The accepted counts reconcile with the rejection totals at both caps, and two of 20 archived percentiles fall below 10% at each cap. The saved census aggregates the draws, so the individual tail comparisons could not be independently recounted from the artifacts. [OBS:experiment/results/census.json] [OBS:experiment/results/metrics.json] [OBS:experiment/results/per_unit.jsonl]
- The original Slurm logs match the job records and submitted commands. Job `1718787` ran the full census, `1718788` ran the smoke that produced the saved artifact, `1718747` ran a duplicate smoke, and `1718367` was the initial smoke that failed before the script existed. The executor disclosed the diagnostic script added outside the experiment directory. No figures were submitted. [OBS:experiment/results/jobs.jsonl] [OBS:experiment/results/jobs/submitted.jsonl] [OBS:experiment/exec_stdout.md]

```verdict
pass: true
redesign: false
redesign_reason: ""
blocking: []
nonblocking:
  - "The known-answer fixture in t13_profile_diagnostic.py:51–66 uses a separate toy multiplicity function and enumerates placements without calling the production draw or tally. It verifies the specified answers and band edges. A future fixture could exercise the production multiplicity and inclusive tally directly. Static review supports the production calculation for this run."
  - "The census saves aggregate counts and quantiles, while per_unit.jsonl:1–4 contains one summary per reference. Saving the exact sampled multiplicities or a frequency table would allow an independent recount of the tail events."
  - "The job-time fingerprints in results/jobs.jsonl:2–3 cover the launcher only. The current configured inputs and sampler sources match the hashes embedded in the census, but the diagnostic source itself is Git-ignored and lacks a job-time fingerprint. Capture that source and its hash with future submissions."
  - "The job records and original logs identify job 1718787 as full and 1718788 as smoke. The claim in exec_report.md that their names were swapped should be corrected. The full job also logged a container cleanup error after producing its outputs, with return code zero recorded."
  - "The smoke artifact records one accepted sample and zero byte mismatches in results/smoke.json:295–302. The bytes, profile, and architecture hash are reported for the references only. Save those fields for the smoke draw as well so its acceptance can be checked from the artifact."
prereg_deviations:
  - "The preregistration allowed zero GPU-hours. The scheduler recorded an NVIDIA L40S allocation for each of the four jobs and 0.752639 allocated GPU-hours in results/jobs.jsonl:1–4. The diagnostic code uses CPU computation, so the allocation affects budget accounting and leaves the rarity decision unchanged."
  - "The initial one-item command failed because the diagnostic script was absent. Two later smoke submissions succeeded, including the job that wrote the saved smoke artifact."
```