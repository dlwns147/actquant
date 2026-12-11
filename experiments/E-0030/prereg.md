# Preregistration — Are incumbent precision profiles rare under placement sampling?

Complete allocations that share precision counts can have very different layer assignments. Compare the count profiles of corrected grid and the existing benchmark-free search pick with the distribution induced by the audited uniform placement generator. The result tests whether the generator undercovers profiles known to be reachable by structured searches.

- Type: diagnostic
- Target claims: C-0094 (what limits fixed-cost joint compression search)
- Code change: small
- Depends on: none
- Size: Two fixed references per cap, 20 archived allocations per cap, and 4,096 independent accepted Monte Carlo placements per cap with replacement, from separate NumPy PCG64 streams seeded 8605155 and 8605762. For a profile-rarity percentile near 10%, the binomial standard error is about 0.47 percentage points, and its worst-case value is 0.78 points. Use 10% as a descriptive reference and report uncertainty near that reference.
- Inputs: Let `S=/login2-data/leesangjun/SJ/actquant/search` and `X=/login2-data/leesangjun/SJ/actquant/rloop/experiments`. Verified present are `S/tests/rloop/e0013_frame.py`, `S/tests/rloop/e0013b_frame.py`, `S/config/qwen3.json`, `S/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv`, `X/E-0023/results/prep/cfg_grid344.json`, `X/E-0023/results/prep/cfg_grid89.json`, `X/E-0022/results/draws/cfgs_band_5.155.json`, `X/E-0022/results/draws/cfgs_band_5.762.json` and `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`.
- Start from: Reuse `components`, `memory`, and `arch_key` in `e0013_frame.py` and `BandFrame.draw` in `e0013b_frame.py`. Implement the census in a new `tests/rloop/t13_profile_diagnostic.py`. Select the unique `s0le` row by numeric `budget`.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/t13_profile_diagnostic.py --cap 5.762 --smoke --out /tmp/t13_profile_diagnostic_smoke.json"`
- Expected fields: Smoke runs the synthetic fixture, profiles corrected grid at 5.762 GiB, and verifies one accepted sample. Emit cap and actual bytes, profile counts by role, log multiplicity, architecture hash, band validity, and fixture status.
- Question: Under uniform placement in each original 0.05 GiB band, how often is a sampled allocation’s count profile at least as rare as each reference profile?

## Machine-readable predictions

```predictions
- claim: C-0094
  metric: rarity_percentile
  group: corrected_grid_5_762
  direction: below
  threshold: 0.10
  why: "Corrected grid occupies a low-mass profile at 5.762 GiB if fewer than one in ten placements in that band have a profile of equal or lower multiplicity."
- claim: C-0094
  metric: rarity_percentile
  group: s0le_5_762
  direction: below
  threshold: 0.10
  why: "The existing benchmark-free pick occupies a low-mass profile at 5.762 GiB if fewer than one in ten placements in that band have a profile of equal or lower multiplicity."
```

## Hypotheses under test & predictions

If profile weighting undercovers the particular profiles reached by structured search, both references should have low rarity percentiles at the primary 5.762 GiB cap. A mixed result limits that explanation to one reference. Common reference profiles weaken that explanation and leave both placement effects and other profiles open.

## Design

- **Manipulated variable.** None. Compare fixed reference profiles and archived uniform draws against newly simulated placements from the audited sampler.
- **Controls and baseline.** Reconstruct the same model, legal options, context length, byte model, and integer band edges as E-0022. Verify role-wise option and cost identity across layers and confirm exact bytes after accepting each sample. Corrected grid is the primary structured reference and `s0le` is a second reference. No benchmark outcomes enter the census.
- **Known-answer test.** For three binary layers with a toy band retaining counts zero and one, enumerate the four legal placements. Verify profile masses \(1/4\) and \(3/4\), and rarity percentiles \(1/4\) and \(1\), including equal-multiplicity placements. Verify exact inclusion at both band edges and rejection one byte outside.

## Metrics

- **Primary.** Estimate \(P_{\mathrm{placement}}[M(H)\leq M(h)]\) for each reference, with pointwise 95% Wilson intervals. \(M\) is the product of multinomial placement counts across roles. Compare exact integer multiplicities to handle ties.
- **Secondary.** Report each archived draw’s percentile, all reference and draw byte slack, accepted and proposed sample counts, seeds, and input hashes. Report both caps, with 5.762 GiB primary. The existing audited score comparisons supply downstream context.

## Decision rule

| Outcome | Interpretation | Claim action | Next stage |
|---|---|---|---|
| Both primary upper bounds below 10% | The generator places little mass on profiles at least as rare as either incumbent’s. | Keep C-0094 open and record the coverage observation after audit. | A, then P to seek a theory connecting a prospective proposal rule to scored decisions. |
| Both primary lower bounds at or above 10% | Scarcity of these two incumbent profiles is a weak explanation for the uniform-pool deficit. | Keep C-0094 open and retire this rationale for the proposed sampler. | A, then P if a distinct coverage mechanism is available. |
| Mixed or threshold-overlapping estimates | The result is reference-specific or imprecise at the descriptive cutoff. | Report continuous estimates and keep C-0094 open. | A. |
| Invalid input, known-answer failure, or incomplete estimates | The diagnostic is unresolved. | No status change. | A for the execution report, then D if recoverable. |

## Budget

- Max GPU-hours: 0.
- Max wall-clock: 1 hour of CPU execution, excluding queue wait.

## Pseudocode

```text
run known-answer fixtures and validate the frame and reference files
for each cap, compute exact role-profile multiplicities of references and archived draws
sample 4096 accepted placements with replacement and verify their exact bytes
compute rarity percentiles and intervals, then emit diagnostics and input hashes
```
