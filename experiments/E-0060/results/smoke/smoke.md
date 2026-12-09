# E-0060 smoke (exec_2, 2026-12-09)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, in experiments/E-0060): `8328f4c2072d9899dec95e10079b36c5c28b5656f09bd06ba29d93ae10c23227`.
- The smoke jobs ran at rev `c3fd4862…`.
- After that, only `code/smoke_check.py` (the analysis of the smoke outputs) was added and edited. The files that ran in the smoke jobs (`score60.py`, `run_cfg.sh`, `job.sh`, `finalize.py`) are unchanged since then.

## Sanity test
1. **Prompts rebuilt byte-identical** (expected: equal input_sha256 for every stored item; tolerance 0):
   - E-0022 items: **400/400** (`results/sanity/prompt_check.json`).
   - FP16 items: **100/100** (`results/sanity/prompt_check_fp16.json`; rule: pred_helmet max_test_samples=50, no subsample).
   - The 5 configuration arch sha8 values equal the stored ones (knap7 77e4d3e6, band_5.762_00 a5de34d8, _01 7332f14b, _02 6df3d1ec, fp16 dd8734d0).
   - **PASS**
2. **Logit sanity** (replaces the registered "FP16 gold log-prob of 4 stored items within 0.1 nats"; no FP16 logits or gold log-probs are stored locally). Method:
   - Items: the 4 knap7 smoke items (one per task).
   - Value: log-softmax of the stored top-1 first token, renormalised over the ids present in both stacks' top-20 sets.
   - Expected: A100 value; tolerance 0.1 nats (`results/smoke/logit_sanity.json`).

   | task | top-1 id equal | top-1 logit A100 / gs15 | lp A100 | lp gs15 | abs diff (nats) | within 0.1 |
   |---|---|---|---|---|---|---|
   | icl_banking77 | yes | 30.625 / 30.375 | -0.0000 | -0.0000 | 0.0000 | yes |
   | json_kv | yes | 32.25 / 31.875 | -0.0003 | -0.0004 | 0.0001 | yes |
   | kilt_hotpotqa | yes | 26.375 / 25.625 | -0.578 | -0.477 | 0.101 | **no** |
   | kilt_nq | yes | 22.125 / 22.0 | -1.073 | -1.207 | 0.134 | **no** |

   - **Result: 2/4 within 0.1 nats. Top-1 is equal on 4/4.**
   - Prompts and weights configuration are identical, so the gap is numerical drift between the stacks: A100 tf4.51 vs RTX PRO 6000 tf5 with sdpa and bf16. That drift is what this experiment measures.
   - The full run was launched anyway, as the brief asks. See report.md "Deviations".

## Smoke through the production scorer
- Jobs:
  - `E-0060-smoke2-knap7`: GPU 0, knap7, 1 item per task × 4 tasks. AWQ build 398 s; items 9 s.
  - `E-0060-smoke2-fp16`: GPU 1, FP16, 1 item × 2 ICL tasks. Build 407 s.
  - Both exited 0.
  - Earlier `E-0060-smoke-knap7` failed: tf5 `run_awq` tuple bug, fixed by the shim in `code/score60.py`.
- `code/finalize.py results/smoke results/smoke/raw`: 6 pairs, written to `per_unit.jsonl`, `metrics.json` and `outputs.jsonl` (`results/smoke/finalize.log`).
- `python scripts/score.py experiments/E-0060 --results results/smoke` (`results/smoke/score_py.txt`):
  - verdict `none`;
  - problems: `["no ```predictions block with rows in prereg.md"]`;
  - lock_ok true.
  - The engineering prereg has no predictions block ("Report (engineering, no predictions block)"), so there are no win / kill rows to show. No problem was reported about per_unit.jsonl itself.
- Smoke items, A100 → gs15:

  | config / task | score | output |
  |---|---|---|
  | fp16 icl_banking77 | 1 → 1 | " 10" identical |
  | fp16 icl_clinic150 | 1 → 1 | " 149" identical |
  | knap7 icl_banking77 | 0 → 0 | " 27" identical; gen_ids identical |
  | knap7 json_kv | 1 → 1 | answer uuid identical; tokens diverge at position 38, in the continuation after the answer |
  | knap7 kilt_hotpotqa | 0 → 0 | " Istanbul" then a different stop token ("\n" vs "\n\n"); first-token margin 0.625 → 1.375 |
  | knap7 kilt_nq | 1 → 1 | same answer sentence; diverges at token 13, in the continuation |

## Known-answer contrast (`code/known_answer.py`, `results/smoke/known_answer.json`)
- Construction: the stored knap7 json_kv rows (100) used as "gs15", with 10 correct items set to 0 and the 1 wrong item set to 1.
- Expected values: diff (gs15 − a100) = (1 − 10)/100 = −0.09; a100_only 10, gs15_only 1; agreement 0.89; text identity 0.89; gen_ids identity 1.0; within False.
- Actual values: all equal. Tango 95% interval [−0.166, −0.031]; exact McNemar p = 0.0117.
- Closed-form check: Tango for b = c = 0, n = 100 gives ±0.036993, equal to z²/(n+z²).
- **PASS**
