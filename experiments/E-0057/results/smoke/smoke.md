# E-0057 smoke (2026-12-09)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, in experiments/E-0057):
- now: `5fb91463554e395ca6a3cb72d238a2f1f38e0f8edb74c5bd02fe66be67cf3d46`
- the sanity and smoke jobs ran on code_rev `8dc6baacf5e921a7`. That is the first 16 hex of the same hash taken without
  `launch.sh` / `finalize.sh`, which were written after the smoke. Recomputed after the smoke without those two files:
  `8dc6baacf5e921a7`, so no file that ran has changed.

Jobs (jobs.jsonl): E-0057-sanity (GPU 1, rc 0) and E-0057-smoke (GPU 6, rc 0). Logs: results/logs/.

## Sanity test (results/smoke/sanity.json; all_pass = true)
| test | expected | actual | tolerance / gate | pass |
|---|---|---|---|---|
| answer-rule fixtures (10 cases) | distractor → wrong_record; value + second record → malformed; gold + "." → correct; plus quoted / bold / case / splice / extra-text cases | all 10 as expected; " silver tiger." → malformed, subtype splice | exact | yes |
| count bootstrap, known answer | net 25 of 200 (25 extra arm wrong records) | net 25, endpoints [16, 34] → WIN | net exact; interval contains 25 | yes |
| count bootstrap, identical arms | net 0, endpoints [0, 0] | 0, [0, 0] → KILL | exact | yes |
| count bootstrap, 9 extra | net 9 | 9, [4, 15] → KILL | — | yes |
| fp parity: fp arm vs stock model, same calls (4 prompts, 8K) | 0 | max\|d logits\| = 0.0 on 4/4 | ≤ 1e-3 | yes |
| s3_dec vs E-0047 implementation (4 prompts, 8K) | state and logits identical | max\|d state\| = 0, max\|d logits\| = 0; margins, p_gold_first, snapshot relerr and first 6 generated ids identical to e47 run_arm on 4/4 | exact | yes |
| 8-bit ingestion writeback vs fp answers (20 prompts, 8K, batched as in production) | ≥ 19/20 same answer | 19/20; s57057-36: fp " weak lobster." (correct), s8 " safe ox." (wrong_record, margin −0.125) | ≥ 19/20 | yes (at the gate) |

These were measured but are not gates:
- One-shot prefill vs 64-token chunked prefill (fp, 4 prompts): max |d logits| 0.19–0.44, argmax the same on 4/4.
- The batching used for the ingestion arms, B=3 row 0 vs B=1 (FP): max |d logits| 0.22–0.28, argmax the same on 4/4.
- 8-bit ingestion: mean per-layer rounding error at the last boundary is 0.006–0.009. The accumulated drift vs the B=1 FP
  state is 0.13–0.16. This drift includes the B=3 batching numerics, which were not separated out.

## Smoke through the production scorer
- Input: 1 prompt per length (s57057-0 at 8K, 7,625 context tokens; s57057-1 at 32K, 32,278 tokens), all 6 arms.
- Run with code/run57.py → results/smoke/raw; then code/aggregate.py → results/smoke/{per_unit.jsonl, outputs.jsonl,
  registered_verdict.json, summary.md}.
- Time per prompt (all 6 arms): 15.6 s at 8K and 45.5 s at 32K.
  - Projected full run: 200 × 15.6 s ≈ 0.9 h on GPU 1 and 200 × 45.5 s ≈ 2.5 h on GPU 6, about 3.4 GPU-h in total.
  - The budget is ≤ 6 GPU-h.
- `python scripts/score.py experiments/E-0057 --results results/smoke` (output in results/smoke/score.json):
  - verdict `kill`, problems `[]`
  - win row wrong_record_32k s3_ing vs fp: value 0.0 (n 1 / 1), not met
  - kill row: value 0.0, met
  - n = 1 per arm, so the verdict means nothing; it only shows the rows resolve.
- registered_verdict.json resolves every cell: primary s3_ing@32k has net 0 and endpoints [0, 0].

## Known-answer contrast
- results/smoke/known/per_unit.jsonl is a constructed set of 200 prompts.
  - fp is wrong on 2 prompts.
  - s3_ing is wrong on the same 2 plus 25 others.
  - So the registered difference is (27 − 2) / 200 = +0.125, and the net count is +25.
- `score.py --results results/smoke/known`: win row value **0.125** (CI [0.08, 0.175]), status met; kill row not met;
  verdict `promote`; no problems.
- Matching sign and size: +0.125 = 25 / 200 > 0.0975.
- The aggregate.py count bootstrap on the same differences gives net 25, endpoints [16, 34], decision WIN (sanity.json, case_25).
