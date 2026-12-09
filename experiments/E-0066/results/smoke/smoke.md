# E-0066 smoke (exec_1, 2026-12-09)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0066): 039f1d5f2c58fa74fa17b1b46e5be73eb62a21922613d9a3688b92c77bc7e111
(the GPU smoke runs used code rev 5a120088847b9bf0; the only later changes: score66.py renames the non-thinking cap
failure type cap_after_think -> cap_nothink, and code/launch.sh, finalize.sh, sanity66.py added; finalize66.py re-scored the smoke
raw ids with the current score66.py, so every number below is from the current scoring code.)

## Runs (all rc 0; jobs.jsonl E-0066-smoke-* and E-0066-sanity-*)
2 GSM8K TRAIN items (ids 51, 156) x 7 configs (4B bf16 sample / greedy, 2B bf16 sample / greedy, 2B w3 / kv2 / rtn8
sample) x {nothink max_new 1024, think max_new 2048}, bs 2, GPUs 0 1 3 4 6.

## Sanity test: truncation identity (results/smoke/sanity.json, code/sanity66.py)
Claim needed by the protocol: a cap c run equals the first c tokens of a longer run (lower caps are read from the 32K run).
- 2B bf16 sample, think, max_new 1024 vs the first 1024 tokens of max_new 2048: expected 0 differing positions, actual 0
  and 0 (items 51, 156); tolerance 0. ftype / answer at cap 1024 identical (cap_open_think, None).
- 2B kv2 sample (KIVI after every forward): expected 0, actual 0 and 0; tolerance 0.
- Prompts: think ends `<|im_start|>assistant\n<think>\n`; nothink ends `<think>\n\n</think>\n\n` (empty think block in
  the prompt; the nothink scorer prepends a virtual </think>). PASS.

## Production scorer on the smoke (results/smoke/{per_unit.jsonl, metrics.json, tables.md})
`python code/finalize66.py results/smoke --caps 512,1024,2048 --boot 2000`: 29 groups, per_unit.jsonl rows
{metric in correct / hit_cap / loop, group, unit, value, by {model, cell, decoder, mode, cap}}.
Non-thinking 1024: 2B bf16 sample 2/2, greedy 2/2, kv2 2/2, rtn8 1/2 (1 cap), w3 0/2 (2 caps, 1 loop); 4B 2/2 both.
Think caps 512 / 1024 / 2048: every config capped on both items (one 4B greedy item closed </think> at 1874 but hit the cap).

`python scripts/score.py experiments/E-0066 --results results/smoke` (results/smoke/score.txt): verdict "none", problems
["no ```predictions block with rows in prereg.md"] (feasibility prereg without win / kill rows: no row to show), lock_ok true,
prereg sha 6961a640...

## Known-answer contrast
2B w3 vs 2B bf16 sample, nothink 1024, items 51 and 156: w3 correct 0/2, bf16 2/2 -> registered paired gap
(acc_arm - acc_bf16 over the same items) must be (0 - 2) / 2 = -1.000 with both items ref-only correct. finalize: gap
-1.000, SE 0.000, CI [-1.000, -1.000], arm-only / ref-only 0 / 2. Sign and size as the formula predicts.

## Timing at bs 2 (not the production bs): ~27-37 ms per decode step (2 co-tenant jobs per GPU).
