# E-0057 smoke (2026-12-09, re-run in exec_3 after the launch_2 fix round)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, in experiments/E-0057):
- now: `9f3782ac18686653c19fde12110f7c23b2c02242c0e9cd221a3f5456bb915b79`
- E-0057-sanity4 (GPU 1, rc 0) and E-0057-smoke4 (GPU 6, rc 0) ran on code_rev `9f3782ac18686653`. That is the first
  16 hex of this same hash, so the jobs ran the code as it is now. launch.sh, finalize.sh and run57.py are unchanged.
- Superseded: exec_2's code `6c6ed7d817be8eb0` (sanity3 / smoke3). exec_1's code was `8dc6baacf5e921a7`. Their raw
  rows were deleted before smoke4 ran. Their logs remain in results/logs/ and jobs.jsonl.

What changed in exec_3 (launch_2 issues 1 and 2; both in code/common57.py):
- `norm_answer`: only allowed punctuation and whitespace are stripped, and only at the ends. Case and internal whitespace are now
  kept. The old code also lowercased and collapsed internal whitespace.
  - So 'Silver Falcon' vs gold 'silver falcon' → malformed (this fixture said correct before).
  - New fixtures: 'Golden Tiger.' (a capitalized distractor) → malformed; 'silver  falcon' (two spaces) → malformed.
- `classify`: record values and splice words are matched without lowercasing.
- `scored_text`: a terminal EOS token (<|im_end|> 248046 / <|endoftext|> 248044 / tok.eos) is dropped. The remaining
  tokens are decoded with skip_special_tokens=False and the text before the first newline is kept. Before, every special
  token was removed.
- code/sanity.py: new test 1b, token-level scored_text fixtures (5 cases). Updated test 1: 12 cases.

## Sanity test (results/smoke/sanity.json; all_pass = true)
| test | expected | actual | tolerance / gate | pass |
|---|---|---|---|---|
| answer-rule fixtures (12 cases) | distractor → wrong_record; value + second record → malformed; gold + "." → correct; quoted / bold → correct; **capitalized gold 'Silver Falcon' → malformed; capitalized distractor 'Golden Tiger.' → malformed; 'silver  falcon' (double space) → malformed**; splice / extra-text → malformed | all 12 as expected | exact | yes |
| **new:** scored_text token fixtures (5 cases) | gold + <\|im_end\|> → ' silver falcon' correct; gold + newline token 198 → correct; distractor + <\|im_end\|> → wrong_record; ' silver' + <\|vision_start\|> (248053, not a stop) + ' falcon' + <\|im_end\|> → ' silver<\|vision_start\|> falcon' malformed; the same inside a distractor → malformed | all 5 as expected | exact | yes |
| count bootstrap, known answer | net 25 of 200 | net 25, endpoints [16, 34] → WIN | net exact; interval contains 25 | yes |
| count bootstrap, identical arms | net 0, [0, 0] | 0, [0, 0] → KILL | exact | yes |
| count bootstrap, 9 extra | net 9 | 9, [4, 15] → KILL | — | yes |
| fp parity: fp arm vs stock model, same calls (4 prompts, 8K) | 0 | max\|d logits\| = 0.0 on 4/4 | ≤ 1e-3 | yes |
| s3_dec vs E-0047 implementation (4 prompts, 8K) | identical | state and logits identical on 4/4 | exact | yes |
| **new:** B=1 ingestion path without rounding vs fp chunked prefill (4 prompts, 8K) | state identical | max\|d state\| = 0.0 on 4/4 | exact | yes |
| 8-bit ingestion writeback vs fp answers (20 prompts, 8K, **B=1** as in production) | ≥ 19/20 same answer | 19/20. The miss is s57057-36: fp " weak lobster." (correct), s8 " safe ox." (wrong_record, margin −0.125) | ≥ 19/20 | yes (at the gate) |

These were measured but are not gates:
- One-shot prefill vs 64-token chunked prefill (fp, 4 prompts): max |d logits| 0.19–0.44, with the same argmax on 4/4.
- B=3 row 0 vs B=1 (FP): max |d logits| 0.22–0.28, same argmax on 4/4. No arm uses B=3 any more.
- 8-bit ingestion at B=1: the mean per-layer rounding error at the last boundary is 0.006–0.009. The accumulated drift
  vs the FP state is 0.13–0.16. This is the same range exec_1 measured at B=3, so batching did not cause that drift.

## Smoke through the production scorer
- Input: 1 prompt per length, all 6 arms: s57057-0 at 8K (7,625 context tokens) and s57057-1 at 32K (32,278 tokens).
- Steps: code/run57.py → results/smoke/raw, then code/aggregate.py → results/smoke/{per_unit.jsonl (36 lines),
  outputs.jsonl, registered_verdict.json, summary.md}.
- smoke4 (exec_3 code) gives the same ftype, answer text, stop token and margin as smoke3 for all 12 rows. On these two
  prompts no answer was capitalized and none had an internal special token, so the rule changes did not change any row.
  Answers: fp and kv2 correct at both lengths; s3_dec wrong_record at 8K (' "proud owl".') and malformed at 32K; the
  three ingestion arms are malformed at both lengths. The scored `answer` field holds no special-token text in any row.
- Time per prompt (all 6 arms, B=1 everywhere): **23.9 s at 8K, 74.1 s at 32K** in smoke4 (74.6 s in smoke3). exec_1's B=3 timings were 15.6 s and 45.5 s.
- **Runtime projection:**
  - 8K job: 200 × 23.9 s ≈ 1.33 h on GPU 1.
  - 32K job: 200 × 74.6 s ≈ 4.14 h on GPU 6.
  - Total: about **5.5 GPU-h**, against a budget of ≤ 6 GPU-h. That leaves about 0.5 GPU-h of headroom.
  - This is based on one prompt per length. Generation length varies by arm and prompt (2–64 tokens here), and 32K
    contexts range from 31,941 to 32,629 tokens. So the real total can differ by some percent.
- `python scripts/score.py experiments/E-0057 --results results/smoke` (output in results/smoke/score.json):
  - **overall verdict `hold`**, problems `[]`
  - units_short: wrong_record_32k/s3_ing 1 and fp 1, of 200 required
  - win row wrong_record_32k s3_ing vs fp: value 0.0 (n 1 / 1), status not met
  - kill row: value 0.0, status **met**
  - The overall verdict is HOLD, not KILL, because the kill row is met on only 1 of the 200 required pairs.
    (exec_1's smoke.md wrongly said kill; its score.json also said hold.)
  - This only shows that every row resolves; with n = 1 it says nothing about the result.
- registered_verdict.json (aggregate.py's own count bootstrap, not score.py) resolves every cell. Primary s3_ing@32k:
  net 0, endpoints [0, 0], cell decision KILL at n = 1. This is a per-cell readout; the scorer's verdict is the hold above.

## Known-answer contrast (re-checked on the current code)
- results/smoke/known/per_unit.jsonl is a constructed set of 200 prompts.
  - fp is wrong on 2 prompts.
  - s3_ing is wrong on the same 2 plus 25 others.
  - So the registered difference is (27 − 2) / 200 = +0.125, with net count +25.
- `score.py --results results/smoke/known`: win row value **0.125** (CI [0.08, 0.175]), status met; kill row not met;
  verdict `promote`; no problems.
- The sign and size match the formula: +0.125 = 25 / 200, which is above 0.0975.
- aggregate.py's count bootstrap on the same differences gives net 25, endpoints [16, 34], WIN (sanity.json case_25).
