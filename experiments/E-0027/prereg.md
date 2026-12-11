# Preregistration — Does a second gold copy reverse a cache-lean vs weight-lean ranking? (E-0026 redesign)

**In plain words:** Qwen3-8B gets a 16K-token list of UUID key–value records and must output one value. The gold record appears once (early or late, with a same-length distractor in the other slot) or twice. We compare two compressed models of equal memory, one that spends its compression on the KV cache and one on the weights, on whether the full UUID is exactly right. If the cache-lean model is behind with one copy and ahead with two (or the reverse), single-source retrieval tests can misrank allocations. If the gap barely moves, redundancy does not matter for ranking at this scale. A cheap 30-item pilot first checks that both compressed models can answer at all.

- Type: discriminative
- Target claims: C-0099, C-0100, C-0101, C-0103 (problem C-0098)
- Code change: small (edit the existing new probe `tests/rloop/t14_redund.py`: parametrize weight bits and cap by `--rung A|B`, add `--plan-only`, create the output directory outside `--smoke`; add a new analysis script `tests/rloop/t14_analyze.py`)
- Depends on: none
- Size: 400 base items, each an independent random 16K prompt, run in 3 conditions (S_early, S_late, R) for 3 arms (fp16, W_lean, KVq_lean), paired across arms and conditions. The first 30 items double as the pilot and are not rerun.
  - Decision: stop the thread, or open a mechanism ticket. The smallest effect that matters is 5 points in R−S.
  - Expected noise (planning guess, not measured): per-item SD of R−S of 0.45 to 0.7, so a 95% half-width of 0.045 to 0.07 at 400 items.
  - A win therefore resolves effects of roughly 7 points or more. A kill needs SD ≤ 0.45 and a point estimate near zero. Otherwise the outcome is HOLD, and no enlargement is planned.
- Inputs (the one-item command checks the paths):
  - `/SSD/huggingface/Qwen/Qwen3-8B`
  - `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`
  - `config/qwen3.json`
  - `tests/rloop/e0013_frame.py`, `tests/rloop/e0012_shuffle.py` and `tests/rloop/t14_redund.py`
  - `/NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl` and `/NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl`
  - Built inside the experiment: `plan.json`, the per-arm row files and the analysis outputs.
- Start from: `tests/rloop/t14_redund.py` (UUID generator, three conditions, greedy decode of up to 48 tokens, teacher-forced gold-span log-probability, `build_arm`, `run_arm`). Change `memory_of` and `build_arm` to take (cap, low weight bits, high weight bits) from `--rung`. Add `--plan-only`, which writes `plan.json` and exits before any model load. Create the output directory unconditionally.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t14_redund.py --arm all --rung A --n 1 --smoke --check-inputs --plan-out /data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/plan.json --out /data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/smoke.jsonl"`
- Expected fields: `plan.json` (written before any model load) holds, per rung and arm, the K/V bits, the raised-layer indices, `arch_mem_bytes`, GiB, slack to the cap and `arch_hash`. Each row holds `arm`, `rung`, `cond`, `item_id`, `n_tok`, `slot_offsets`, `gold_lp_span`, `pred_text`, `exact`, `prefix_correct_chars`, `arch_mem_bytes`, `arch_hash`, `prompt_hash`.
- Question: at matched memory, does the cache-lean minus weight-lean exact-match gap change sign, or by more than 5 percentage points, when the gold record appears twice?

## Machine-readable predictions
`results/metrics.json` has groups `fp16`, `W_lean` and `KVq_lean` (exact match per condition) and a group `contrast`. `contrast` holds three scalars from the 10,000-draw paired item bootstrap (items resampled jointly across arms and conditions).
- **S and R:** S is the KVq_lean minus W_lean exact-match gap averaged over S_early and S_late; R is the same gap under the two-copy condition.
- **`reversal_resolved`:** 1 if the 97.5% intervals of S and R lie on opposite sides of zero, otherwise 0.
- **`interaction_dist_lo`:** the distance from zero of the 95% interval of R−S, or 0 if it contains zero.
- **`interaction_abs_hi`:** the larger absolute value of the endpoints of that interval.
```predictions
- claim: C-0099
  role: win
  metric: reversal_resolved
  group: contrast
  direction: above
  threshold: 0.5
  why: "The cache-lean minus weight-lean gap has resolved opposite signs with one gold copy and with two."
- claim: C-0099
  role: win
  metric: interaction_dist_lo
  group: contrast
  direction: above
  threshold: 0.05
  why: "The 95% interval for R minus S lies wholly outside plus or minus 5 points, so the interaction is practically important and not a rounding effect."
- claim: C-0099
  role: kill
  metric: interaction_abs_hi
  group: contrast
  direction: below
  threshold: 0.05
  why: "The whole 95% interval for R minus S lies inside plus or minus 5 points, so a practically important ranking interaction is ruled out for this pair."
```

## Hypotheses under test & predictions
| Hypothesis | Predicted if true | Predicted if false |
|---|---|---|
| C-0099 second copy reverses ranking | S and R gaps have resolved opposite signs and R−S is outside ±5 points | R−S interval inside ±5 points |
| C-0100 uniform rescue (diagnostic) | the ratio of two-copy to mean single-copy gold-span log-probability damage differs by less than 0.05 between arms | the ratio difference interval lies outside ±0.05 |
| C-0101 nearest-copy recency (diagnostic) | per compressed arm, two-copy accuracy exceeds the better single placement by at most 2 points | it exceeds it by more than 5 points with the interval excluding zero |
| C-0103 low-bit weights floor accuracy (pilot) | a lean arm at rung A has mean single-copy exact match below 0.15 or above 0.85 | both lean arms at rung A are inside 0.15 to 0.85 |

## Design
- **Manipulated:** evidence condition (S_early, S_late, R) and allocation arm.
- **Prompts:** as in the locked probe: fresh seeded synthetic UUID records, about 16K tokens, unique keys and values, a distractor of matched token length, prompts differing only in the two slots.
- **Arms:**
  - *W_lean:* K and V at 4 bits, group 128, no pruning.
  - *KVq_lean:* K and V at 2 bits, group 128, no pruning.
  - *fp16:* uncompressed reference.
  - The lean arms raise whole layers from the low to the high weight width at evenly spaced indices, as far as the cap allows, and must land within [cap − 0.05 GiB, cap].
  - Rung A: cap 5.155 GiB, weights 2→3 bit. Rung B: cap 5.762 GiB, weights 3→4 bit.
  - Per-layer costs from the executor's unsaved table: about 17 and 30 raised layers at rung A, about 8 and 21 at rung B. `plan.json` replaces these estimates.
- **Execution order** (jobs on L40S, QOS normal, one job per arm and rung):
  1. `--plan-only` on CPU writes `plan.json`. Any assertion failure is outcome I.
  2. In parallel: the fp16 job (n = 400, rows resumable) and the four lean pilot jobs (30 items, rungs A and B). The fp16 pilot rows are the first 30 items of the full fp16 run.
  3. Gate, using only single-copy accuracy and never R or the gap:
     - **G0:** fp16 pilot exact match is at least 27 of 30 in each of the three conditions, otherwise outcome I and the other jobs are cancelled.
     - **G1:** if both lean arms at rung A have mean S exact match in [0.15, 0.85], use rung A.
     - **G2:** otherwise, if both lean arms at rung B pass the same band, use rung B.
     - **G3:** otherwise outcome I, and the thread is parked with the reason "no memory-matched pair with a measurable accuracy range".
  4. The two lean arms of the chosen rung finish items 31 to 400, resuming from their pilot rows.
- **Controlled:** token length across conditions, greedy decoding, L40S for every arm, cache path identical to `e0012_shuffle.py`.
- **Strongest simple baseline:** the fp16 arm and each arm's own single-copy conditions. There is no tuning, since the arms are fixed by the plan.
- **Known-answer sanity tests (any failure gives outcome I):**
  - (a) fp16 exact match is at least 0.90 in each condition over 400 items.
  - (b) The gold recomputed from the rendered text matches on 100% of prompts.
  - (c) `plan.json` exists before any decoding and both lean arms are inside the memory band.
  - (d) The parser accepts a known UUID and rejects a corrupted one.
  - (e) fp16 log-probabilities are identical across two runs of 5 items.
  - (f) The CPU self-test of `t14_analyze.py`: on 400 synthetic items with a planted R−S of +0.10 the win rows are met, and with a planted 0.00 and per-item SD 0.4 the kill row is met.

## Metrics
- **Primary:** S, R and R−S with the paired bootstrap above. S and R use 97.5% intervals (two comparisons); R−S uses a 95% interval.
- **Secondary and diagnostic:**
  - Two-copy accuracy against each single placement per arm (C-0101).
  - fp16-referenced gold-span log-probability damage and the two-copy over mean single-copy damage ratio per arm (C-0100).
  - Failure classes per arm and condition (correct prefix then wrong, versus wrong from the first character).
  - The pilot SD of R−S and the projected 95% half-width at 400 items.
- Tokens, logits and generated text are stored per item.

## Decision rule
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Any sanity check or the pilot gate fails (G0, G3, a to f) | The setting cannot decide | none (outcome I); C-0103 proposed supported if G3 fired because of the accuracy band | D (redesign), or park the thread if G3 |
| `reversal_resolved` = 1 and `interaction_dist_lo` > 0.05 (PROMOTE) | The ranking reverses under redundancy for this pair and cap | C-0099 proposed supported for the tested pair | P: a mechanism ticket on cache versus weight error correlation across copies, plus a zero-GPU count of KILT items with two or more gold passages |
| `interaction_abs_hi` < 0.05 (KILL) | No practically important interaction for this pair | C-0099 proposed refuted for the tested pair; C-0100 and C-0101 read from the diagnostics | STOP the thread |
| Interval of R−S wholly outside ±5 points but no resolved sign reversal | The gap changes size without reversing the ranking, so single-copy ranking is still safe | C-0099 stays hypothesized; the finding is noted on C-0098 | A, then likely park |
| Anything else (HOLD) | Unresolved at 400 items | none | A: report intervals and the projected size needed; no automatic enlargement |

## Budget
- Max GPU-hours: 10 on L40S (planned about 7.5). Pilot jobs about 0.9, fp16 full run about 1.5 to 2.2, the two lean arms of the chosen rung about 2.2 each (400 items × 3 conditions × about 7 s).
- Max wall-clock: 24 h including queue waiting.

## Pseudocode
```
plan = plan_only(rungs=[A, B])              # CPU; writes plan.json; asserts the memory band
run in parallel: fp16 (n=400), lean arms at rung A and B (n=30)
rung = A if both rung-A lean arms have mean S exact match in [0.15, 0.85]
       else B if both rung-B arms do else STOP with outcome I   # never looks at R or the gap
require fp16 pilot >= 27/30 in each condition else STOP with outcome I
finish lean arms of `rung` for items 31..400 (resume from the row files)
analysis: S, R, R-S via a paired joint item bootstrap; the three contrast scalars; damage ratios; per-placement comparison
```
