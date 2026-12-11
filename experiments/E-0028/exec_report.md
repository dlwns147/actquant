# E-0028 exec report: packing-swap reversal screen (fix round 3, final)

E-0028 asks whether moving extreme-range keys into the answer's key-quantization block reverses which of two byte-matched allocations answers more lookups correctly. Fix round 3 reran the two swapped layouts with **destination-aware** donors: tokens picked greedily for the largest gain in the answer block's key range, in the quantizer's rotated basis. The donors were frozen across arms and layouts.

On 100 json_kv items the swap raised the answer block's key range by 1.139× on average for key_lean. The prereg requires ≥ 2×; the first ten matched items, checked before the full panel, gave 1.136×. key_lean (2-bit keys) trailed key_rich (4-bit keys) by 17–23 exact-match points in every layout. All five sanity tests passed, and the engine precheck passes.

Every number comes from `results/summary.json`, `results/rows_v3/exposure_first10.json` or `results/rows_v3/donors.jsonl`. `code/e0028_analyze.py` computes them from `results/rows_v3/` (quantized arms) and `results/rows/fp16.jsonl`.

**Question.** With the prompt fixed, does moving extreme-key-range tokens into the gold answer's key-quantization block reverse the exact-match order of key_rich and key_lean by at least 10 points on each side?

## Fix round 3 (audit issue: selection must target the answer block)
The probe is `search/tests/rloop/e0028_swap4.py` (new; copy in `code/`). Only the donor choice differs from earlier rounds.

**How donors are chosen.** For each item and layer:
1. Take the FP16 model's post-RoPE keys and rotate them by the quantizer's Hadamard basis.
2. Start from the answer block with its 8 filler slots removed. These are the slots the together swap overwrites, chosen by the same evenly spaced rule the wrapper uses.
3. Pick 8 donors greedily. Each step takes the candidate with the largest marginal gain Σ_{h,c}[max(M, x_t) − min(m, x_t)] − (M − m) in the answer block's range after that proposed swap, then folds that candidate into M and m.
4. Candidates are non-sink quantized tokens outside the gold record and outside the answer block. Ties go to the lower index (stable sort).
5. The donors are shared by all KV heads and frozen in `results/rows_v3/donors.jsonl`.

**Selector prediction.** The selector predicted an answer-block range ratio of 1.148 (together vs the filler-removed base), averaged over layers and items, from `donors.jsonl`.

**Checks in the analysis.**
- The frozen donors were used in every swapped row.
- The together swap overwrote exactly the fillers the selector assumed (layer 0, every item, both arms).
- On average 7.996 of 8 donors moved per layer. The rare unmoved donor lay inside the apart block and stayed there in the apart layout.

**Verification before the full panel.** Exposure on items 0–9, matched across arms, was 1.136 for key_lean (range 1.119–1.155) and 1.137 for key_rich. This was written to `results/rows_v3/exposure_first10.json` before items 10–99 ran.

**Reused and rebuilt outputs.**
- Native rows were reused, because the selector does not touch that path.
- `poc.md` and `figures/prediction-*.svg` were rebuilt from these results with `code/e0028_rebuild_poc.py`, which calls the engine's `rloop.viz.build`.
- Earlier rounds' swapped rows are kept for reference and are superseded: `rows/` (round 0), `rows_v1/` (absolute FP16 deviation), `rows_v2/` (own-block contribution, 1.068×).

## Setup
- **Model and data.** Qwen3-8B on fresh HELMET-format json_kv prompts of about 16,200 tokens. The seed is new, and the items are disjoint from all 360,000 HELMET json_kv UUIDs.
- **Decoding.** Greedy, ≤ 64 new tokens, one deterministic run per item.
- **Quantizer.** KIVI key quantizer with Hadamard-rotated keys, 128-token groups, and the first 128 tokens kept in FP16. The swap is applied before quantization, and the reconstructions are restored to their original indices.
- **Arms.**
  - key_rich: K4 V4, 3-bit weights plus 147 4-bit upgrades; 5.7613 GiB; config hash 74e959cf1677b689.
  - key_lean: K2 V4 with 170 upgrades; 5.7567 GiB; config hash 4711eabc98d0270f.

## Commands
- **Run chain.** Job 1720662, rc 0, 0.88 GPU-h on an L40S. The exact line is in `results/logs/fix3_chain_cmd.txt`, wrapped as `<job_command> bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "<pip wheels> && <chain>"`. The chain runs, in order:
  1. `e0028_swap4.py --arm donors --n 100`
  2. for each arm, `--sanity` followed by `e0028_check.py`
  3. both arms on items 0–9 (apart, together)
  4. `e0028_expo10.py`
  5. both arms on items 0–99
- **Analysis.** `python3 experiments/E-0028/code/e0028_analyze.py`, then `python3 experiments/E-0028/code/e0028_rebuild_poc.py`.

## Sanity tests (all passed in job 1720662)
1. **Spike.** A spike changes only its own 128-token block, and does nothing inside the sink. Passed for both arms.
2. **Within-block permutation.** It is a no-op: maximum difference 0.0.
3. **Parity with the unwrapped cache.** Maximum log-prob difference 0.0.
4. **Byte match.** The two arms are 0.0047 GiB apart (limit 0.02).
5. **FP16 exact match.** 99.0% (requires ≥ 90%).

## Results (100 items, 1 deterministic run each; EM in %, D = key_lean − key_rich in points)
| | native | apart | together |
|---|---|---|---|
| key_rich EM | 97.0 | 97.0 | 97.0 |
| key_lean EM | 80.0 | 80.0 | 74.0 |
| D | −17.0 | −17.0 | −23.0 |
| FP16 EM | 99.0 | – | – |

Simultaneous 95% intervals, from a joint item bootstrap (B = 20,000, max-|z| band, c = 2.24):
- D_apart: [−26.0, −8.0]
- D_together: [−33.0, −13.0]
- S = min(D_apart, −D_together) = −17.0

| Prereg row | Predicted | Observed |
|---|---|---|
| exposure_ratio, key_lean (win) | > 2 | **1.139** (per item 1.119–1.161; key_rich 1.139; max-channel variant 1.127) |
| reversal_S_lower95, key_lean vs key_rich (win) | > 10 | **−26.0** |
| reversal_S_upper95_if_exposed (kill) | < 10 | **inapplicable**, because exposure < 2. It is stored as NaN; the unconditional upper bound, −8.0, is only in `summary.json`. |

**Secondary results.**
- Gold-span log-probability (nats, mean; native / apart / together):
  - key_rich: −0.136 / −0.134 / −0.147
  - key_lean: −1.494 / −1.637 / −2.173
  - FP16: −0.047
- Failures (native / apart / together): key_rich 3 / 3 / 3; key_lean 20 / 20 / 26. All are wrong tokens. Mean generated tokens are 33.2–33.4.

Per-item data is in `results/per_item.csv`. Figures are `results/figures/em_by_layout.png` and `results/figures/exposure_ratio.png`.

## Deviations from the prereg
- **Items.** json_kv items were re-implemented in HELMET's format, because `helmet.py` has no generator.
- **Donor rule.** The prereg's "largest FP16 per-channel key range" selection became a destination-aware greedy rule: the marginal gain in the rotated answer-block range, computed on FP16-model keys, as requested by the audit. Candidates exclude the answer block.
- **Native rows** were reused from round 0.
- **Value bits** were fixed at 4 for both arms.
- **S bounds** use a max-|z| simultaneous bootstrap. `metrics.json` stores them as key_lean = [bound], key_rich = [0.0].
- **Kill row** is inapplicable because exposure < 2, and is stored as NaN.
- **No extension to 200 items**, because the exposure condition failed.
- **Cancelled jobs.** `jobs.jsonl` counts jobs 1717622, 1717623 and 1719712, which were cancelled while pending and never ran on a GPU.

## Compute
Measured in `results/jobs.jsonl`: 7.91 GPU-h over 12 jobs, against a budget of 10. This includes 0.57 GPU-h attributed to the three cancelled-while-pending jobs.

## Files changed outside the experiment (all new)
- `search/tests/rloop/e0028_swap.py`
- `search/tests/rloop/e0028_check.py`
- `search/tests/rloop/e0028_swap2.py`
- `search/tests/rloop/e0028_expo10.py`
- `search/tests/rloop/e0028_swap3.py`
- `search/tests/rloop/e0028_swap4.py`
