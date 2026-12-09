# E-0058 smoke (2026-12-09, exec_1)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, in experiments/E-0058):
`8ae1cb3fc368b10c6673f9e44dfe4035178d70b66bf04c8ce3bfd346bacbac20`.
- E-0058-smoke2 (GPU 3, rc 0: sanity + smoke + aggregate + known contrast in one job) ran on code_rev
  `8ae1cb3fc368b10c`, the first 16 hex of this hash. So the smoke ran the code as it is now, launch.sh and finalize.sh
  included.
- E-0058-sanity and E-0058-smoke ran earlier on `910864fd5e22eb16`, before launch.sh / finalize.sh / known.py existed;
  the run code was the same. Their outputs were deleted and rerun as smoke2. Their logs stay in results/logs/.
- Locked inputs:
  - manifest.jsonl sha256 `be7d5fccf937b59bd2799e0ca6d422eb5e5fd6d3a564a29aa02980ac7350e10d`
  - exchange.json sha256 `06e6e3e01294f747cb8fbae891a0ac0ada731e5eec46c213f7f62ce41492c1cf`
  - Both were written before any generation. The exchange came from run E-0058-exchange2, code_rev 9f7bab5cfcd4d614.
    run58.py refuses to start if exchange.json no longer matches exchange.sha256.

## Sanity test (results/smoke/sanity.json; all_pass = true)
| test | expected | actual | tolerance | pass |
|---|---|---|---|---|
| answer-rule fixtures (E-0057's 12 text cases) | as in E-0057 (distractor → wrong_record, capitalized → malformed, …) | 12/12 | exact | yes |
| scored_text token fixtures (E-0057's 5 cases) | terminal EOS dropped; non-stop special token inside → malformed | 5/5 | exact | yes |
| count bootstrap, known answer (default_rng(58001)) | net 25 of 200; identical arms [0, 0]; net 9 | 25 [16, 35]; 0 [0, 0]; 9 [4, 15] | net exact | yes |
| decision rule on constructed cases | qualify / open at DISC 19 / DISC≤9 closes / availability closes / saturated neither / WIN / KILL / INFEASIBLE | 8/8 | exact | yes |
| fp parity with the stock model (4 prompts, 8K; weights swapped to W4 and back first) | 0 | max\|d logits\| 0.0 on 4/4; fp key / state error vs itself 0 | ≤ 1e-3 | yes |
| BF16 restore of ALL rows of all 186 linears on top of b0 vs W16 (both KIVI K2 V4; 2 prompts, 8K) | identical logits | max\|d\| 0.0 on 2/2 (b0 vs W16 for contrast: 7.22, 7.31) | exact | yes |
| structure | W4 copy = hybridq.quantize_weights(4, 128) on all 186 linears; prodW changes only rows [0, 4096) of the 18 GDN in_proj_qkv; attnQK changes only the 6 attention q_proj / k_proj; prodW_aff(8k) changes exactly the 6,250 locked rows | all true (prodW 73,728 rows changed; prodW_aff 6,250 of 6,250, none equal in W4) | exact | yes |

## Smoke through the production scorer (one complete six-arm pass at each length, GPU 3)
- s58058-1 at 32K (32,187 context tokens), then s58058-0 at 8K (7,896 tokens). All 6 arms at each length:
  fp, b0, prodW, attnQK, k8, prodW_aff.
- **Timing premise:** 16.5 s (32K) + 9.6 s (8K) = **26.1 s per (8K, 32K) prompt pair**. The limit is ≤ 144 s, so
  the premise holds.
  - This is the wall time per prompt with all arms, from the run log. It includes 5 B=1 prefills per prompt (b0 and k8
    share the W4 prefill), each in 1,024-token calls.
  - The earlier smoke (rev 910864fd) measured 16.7 s + 9.5 s.
  - Projection for the full run: 200 × 26.1 s ≈ 1.45 h, plus about 1 min of model loads, ≈ 1.5 GPU-h. The budget is
    ≤ 8 GPU-h.
- Every row is correct at both lengths (answers ' simple worm.' at 32K and ' yellow eagle.' at 8K).
  - Margins at 32K: fp 7.94, b0 3.12, k8 3.62, prodW 1.50, attnQK 1.62, prodW_aff 1.50. At 32K prodW_aff is the full
    producer set (saturated), so it equals prodW.
  - Margins at 8K: fp 8.00, b0 5.50, k8 6.19, prodW 4.12, attnQK 6.88, prodW_aff 5.06.
- per_unit.jsonl has 36 lines (2 prompts × 6 arms × 3 metrics), with by = {length, position}.
  outputs.jsonl, registered_verdict.json and summary.{json,md} are written.
- `python scripts/score.py experiments/E-0058 --results results/smoke` (results/smoke/score.json): verdict `hold`,
  problems `[]`, lock_ok true, units_short b0 / fp 1 of 200. The win row wrong_record_32k b0 vs fp has value 0.0
  (n 1 / 1), status not met. The kill row has value 0.0 and is met on 1 unit. Every row resolves. With n = 1 this
  says nothing about the result.
- aggregate.py on the smoke gives net 0 at both lengths, 8k "closes", 32k "saturated", verdict KILL. That is the n = 1
  readout only.

## Known-answer contrast (results/smoke/known/, code/known.py)
- Constructed rows for 200 manifest prompts per length:
  - 32K: fp wrong on 2 prompts; b0 wrong on the same 2 plus 25 others.
  - 8K: b0 wrong on 30; k8 rescues 20 of them; prodW_aff rescues 5, of which 3 are shared with k8; k8 is newly wrong on
    one prompt where b0 was correct.
- score.py: win row value **+0.125** = (27 − 2) / 200 (CI [0.08, 0.17]), status met. Kill row not met. Verdict
  `promote`, problems `[]`. The sign and size are what the prereg's formula predicts: 25 / 200 = 0.125, above 0.0975.
- aggregate.py, all 11 checks pass (known_checks.json):
  - 32k: net 25 [16, 35]; 8k: net 30 [21, 40].
  - Rescues: k8 20, prodW_aff 5.
  - DISC = 17 (k8-only) + 2 (aff-only) = 19 → 8k "open" (AVAIL true, DISC < 20 and > 9).
  - 32k: saturated, so neither qualifies nor closes. Verdict HOLD.
  - k8's newly wrong prompt is counted under new_errors, not as a rescue.
