# E-0056 smoke (exec_1, 2026-12-09, gs15 container 163f1ef530de, GPU 2; re-run exec_2 as E-0056-smoke3)

**exec_2 fix round (launch_1.md issue 1).** code/common.py:replay_status now compares gold only through the wrong-character
position w, inclusive (chars after w, incl. the former overrun check at the gold endpoint, are never compared): 'ok' once
the replay reaches w and matches through it, 'short' while it is short of w and still matches. New fixtures
(common.replay_status_fixtures, run by code/gate.py, check `replay_status_fixtures`: 12/12 ok): gold 'abc', w at 'b':
replay 'abd' -> ok; 'abcxyz' -> ok; 'ab' -> ok; 'ax' -> bad (mismatch at w); 'xb' -> bad (before w); 'a' -> short, then
'ab' -> ok and 'abq' -> ok; nothing emitted -> bad; ended short -> bad; offset value start (w 2): 'Xab' ok, 'Xac' bad.
**E-0056-smoke3** (GPU 2, rc 0, 228 s) on the new tree: per-event arm outcomes identical to smoke2 on the same 5 events
(no smoke replay token ran past w), gate passed. heads.json unchanged (sha256 ea64604b…, same file).
**Current code hash: `645454149c11a6bf853186426bbd306d86a3380ac1704200274cec12a4042c35`** (printed at smoke3's start =
gate.json code_hash). The exec_1 text below refers to smoke2 / hash 2a8cd528… (superseded); every number in it is
unchanged in smoke3.


Run ids: **E-0056-heads2** (FP16 head scoring + selection + R draws + FP16 sanity; rc 0, 200 s) and **E-0056-smoke2**
(final smoke on the final tree; rc 0, 228 s). E-0056-smoke (rc 0) ran the same python code before launch / finalize /
gate scripts were added; its outputs were replaced by smoke2 (identical arm outcomes on the same 5 events).
E-0056-heads (first launch) was killed by me at model load: a relative --out path breaks after tf5_init's chdir.

**Code hash** (`find code -type f | sort | xargs sha256sum | sha256sum`, inside experiments/E-0056, no __pycache__):
`2a8cd528472f46029dff1550703cffa597d367d26f5f8fe9c8d1ec91b111ab99` = the hash smoke2 printed at its start
(gate.json `tree.ok`). launch.sh refuses any other tree.

**Heads freeze**: results/heads/heads.json sha256 `ea64604be76cb5297266b5b33cbb6302199965631e031268fe8d77ec6dae71ea`
(heads.sha256), written before any seed-56056 verdict prompt was generated; gen.py / arms.py refuse a heads.json with
another hash, and every gen row carries the hash.

## Sanity tests (expected / actual / tolerance)
| test | expected | actual | tolerance | ok |
|---|---|---|---|---|
| FP16 model (torch.float16, sdpa), 20 prompts of seed 56002 → divergence events | 0 | 0 (20/20 correct) | exact | yes |
| r0 reproduces the generated (wrong) token | ≥ 0.99 | 5/5 = 1.00 | ≥ 0.99 | yes |
| qkS with every head selected (per-head RowRestore over 36×32 q heads + 36×8 groups) == full_qk (whole-matrix copy) | identical | 5/5 same argmax + recovery; max abs logit diff 0.0 | exact | yes |
| re-quantize the scaled FP16 W_q / W_k (FP16 master × the allocation's qkv AWQ scales) with the build's q_config == model weights | max abs diff 0 | 0.0 (allocs 0 and 5) | exact | yes |
| freshness: 1,000 verdict prompts (seed 56056) vs E-0022 / E-0029 hash files, E-0044 gen rows + prompt scan, E-0056 head + sanity prompts | 0 overlap | 0 hash, 0 key overlap; 1,000 distinct | exact | yes |
| full_qk recovery within 0.10 of E-0044's 0.627 | needs the full run | smoke 3/5 = 0.60 (descriptive only) | — | recorded |
| E-0044's r2 (model rebuilt with 16-bit q/k: other qkv scale lookup) | descriptive | smoke 3/5 = 0.60, same per-event outcomes as full_qk; its W_q/W_k differ from the same-basis FP16 rows in 24 (alloc 0) / 26 (alloc 5) layers, max abs 3.30 / 5.16 | — | recorded |

Head selection (FP16): 50 prompts of seed 56001, all 50 answered correctly, 1,447 copied decode steps. S (capped) =
L22H23, L24H22, L29H11, L22H22, L13H13, L29H12, L13H15, L23H4, L29H15, L28H23, L24H21, L24H23, L33H28, L29H13, L29H14,
L29H9 (scores 0.952 … 0.559; 17th 0.449). G = 8 KV groups: (13,3) (22,5) (23,1) (24,5) (28,5) (29,2) (29,3) (33,7).
The cap changed nothing (uncapped top 16 identical, 0 replaced). R / R_q: 1,000 per-prompt draws, all feasible.

## Production scorer on the smoke (5 events: alloc 0 items 3, 5, 6; alloc 5 items 4, 7)
`python scripts/score.py experiments/E-0056 --results results/smoke` (results/smoke/score_smoke.json): verdict hold
(units 5 < 250), `problems: []`, lock_ok true (prereg sha256 c8d5958e…); every win / kill row has a value:
qkS−kcG 0.0, qkS−qkR 0.2, qkS 0.2, qkS−kG 0.0 (win rows); qkS−qkR 0.2, qkS−kcG 0.0 (kill rows). Notes: qkR all 0.
Recovery per arm (n 5): r0 0, qkS 0.2, kG 0.2, kcG 0.2, kR 0, qkR 0, full_qk 0.6. registered_verdict.json: HOLD.

## Known-answer contrast (results/smoke/known_answer/)
- Exact McNemar: (b, c) = (10, 2) → p = 158/4096 = 0.03857; (6, 0) → 0.03125; (5, 0) → 0.0625; (3, 3) → 1: all exact.
- Tango 95% score interval vs an independent computation (numerically maximised restricted likelihood + grid scan of
  |Z| ≤ 1.96, step 1e-4): (90, 0, n 300) [0.2509, 0.3541] vs grid [0.251, 0.3541]; (30, 10, 300) [0.0266, 0.1103] vs
  [0.0267, 0.1102]; (12, 5, 40) [−0.0286, 0.3661] vs [−0.0286, 0.3661]; (0, 0, 50) [−0.0713, 0.0713]; mirror
  (5, 12, 40) exact; (3, 0, 10) [−0.0608, 0.6032] vs [−0.0607, 0.6032]. All within 2e-4.
- Fixture A (300 fake events through aggregate.py and score.py): qkS 0.60, kcG 0.30, qkR 0.20, kG 0.50, kR 0.20, full_qk
  0.70. Registered difference qkS − kcG = +0.30 (b 90, c 0) — sign and size as constructed; aggregate: WIN with both
  levels (WIN-KVgroup, WIN-query); stage attribution of qkS: 180/180 rescues unique-P → "pre-compression margin score".
  score.py: promote, qkS−kcG 0.30, qkS−qkR 0.40, qkS 0.60, qkS−kG 0.10, kill rows not met, problems [].
- Fixture B: kcG 0.60, the other arms 0.30. qkS − kcG = −0.30; aggregate: KILL (KILL-random: CI upper of the 0 diffs
  0.0127 < 0.05; KILL-cache); stage attribution "none" (non-crossing rescues). score.py: kill (qkS−kcG −0.30 met).

Gate (results/smoke/gate.json, smoke3, hash 645454149c11…): passed = true on every check above + replay_status_fixtures 12/12.
