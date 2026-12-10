status: running        # probe p1: CPU part done; GPU part queued (detached, waiting for an empty GPU)

# Report E-0094 (pre-lock probe p1)
The prompt text names E-0086; I followed its "This call" section (E-0094 p1). The prereg is untouched. Full tables: `results/probes/p1.md`.

## Milestones
- [x] CPU items 1-3 (`code/cpu94.py`, `results/probes/p1_cpu.{json,md}`, `results/calib_candidates.json`)
- [x] GPU code written (`code/gpu94.py`, `code/lane94.sh`), finalizer written (`code/final94.py`). **Not run on a GPU**: all 8 GPUs have a compute process, so no smoke of gpu94.py exists either (a bug there would show in the first stage).
- [ ] GPU items 4-6: job `E-0094-p1gpu` (pid in jobs.jsonl) loops until a GPU has no process and < 1 GiB at two checks 300 s apart (order 7 3 0 6 5 4 2 1, skipping GPUs E-0093's lanes claimed), then runs stages A (peak), B (step rate), C (teacher-forced forward + component switch), D (8-item generation, 25 min limit) as separate processes -> `results/probes/gpu94_{A,B,C,D}.json`. Afterwards: `python3 code/final94.py` writes `results/probes/p1_gpu.md` (items 4-6, branch totals, branch that fits).

## CPU findings (formula, not yet measured)
- P = 832 (max MATH-500 prompt 814, mean 94.2); reservation 17,216 tokens. 48 calibration candidates (MATH train, levels 3-5, pool 5,586, seed 94094): 0 text overlap with MATH-500; levels 14 / 11 / 23.
- Bytes per layer at 17,216 tokens: W2 / W3 / W4 = 54.3 / 78.4 / 102.5 MB; K or V per sequence at 2 / 3 / 4 / 8 bits = 5.20 / 7.38 / 9.57 / 18.32 MB. Constant 2.33 GiB.
- Cheapest (W2 K2 V2): 4.497 GiB at B = 1, 12.513 GiB at B = 24.
- Formula tiers: T1 5.197 GiB (B = 1), T24b 14.130 GiB, T24c 12.010 GiB (B = 24).
  - **T1:** feasible K=V uniforms are all W2 (W2K4V4 is the arm-1 pick, slack 417 MiB); W3K2V2 (5.305) does not fit. Trades only as per-layer mixes, one direction from the arm-1 pick (31 layers W+1 with KV down to 2); no "less W, more KV" from W2. A pair of feasible configs with opposite W / KV spending exists (W2K4V4 vs the W+1 mix).
  - **T24b:** feasible uniforms W4K2V2 (arm-1 pick, slack 0), W3K2V2, W2K2V2. Trade from the pick only toward less W (36 layers W3 + 4 layers KV up). Pairwise exists.
  - **T24c:** the cheapest config (12.513) exceeds the tier (12.010): **no config fits by the formula; no rival is feasible, arm 6 is infeasible. Tier dropped** unless the measured overhead changes the ratio (it can only matter through 0.85 x measured peak vs measured cheapest).
  - Arm 6 at T24b: switch after 8,320 generated tokens, peak 14.130 GiB.
- Consequence if the GPU part confirms it: only T1 and T24b remain, so the registered branches (ii)-(iv) that rest on T24c have nothing to decide; the PI has to choose the decision tier(s) before lock. At T1 the arm-1 uniform is 2-bit weights everywhere, which is a different regime from the E-0089 5.155 GiB results.
- The weights resident in the engine are a dense bf16 fake-quant copy; peak - weights - formula KV is therefore reported as overhead(B) and the deployed peak = formula + overhead(B) (final94.py).

## Calls
- 2026-12-10 · exec_p1 (E-0094): wrote `code/{cpu94,gpu94,final94}.py`, `code/lane94.sh`, copied `code/{budgets89,enum89,picks89}.py` from E-0089 (unused by p1 so far); ran cpu94 on CPU; launched `E-0094-p1gpu`; files: `results/probes/*`, `results/calib_candidates.json`, `results/logs/*`, `jobs.jsonl`, `report.md`. Nothing outside experiments/E-0094 changed. GPU-h so far: 0.

## Breakdown and outputs
No score metric in a probe; per-tier / per-width tables are in `results/probes/p1.md`.

## Deviations from the prereg
- Trade definition: the prereg's "a config that spends fewer W bytes and more KV bytes, and the reverse" was implemented per-layer relative to the arm-1 pick and pairwise (both reported).
- Item 5 "one W, one K, one V component" scoring: the decode-exact simulated-cache scorer does not exist yet; stage C times the model's own KIVI-cache forward (a lower bound) and the component-switch costs.
- Item 5 generation at B = 1: derived from step rates (a real 8-item B = 1 run is about 2 h).

## Problems / what a fix round needs
- No empty GPU during this call. If gpu94.py fails, the stage log is `results/logs/E-0094-p1gpu.log`.

## Cleanup
Nothing deleted (no temp files created). Left on purpose: the running job E-0094-p1gpu and its log.
