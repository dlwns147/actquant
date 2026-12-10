status: running        # phase A running (3 detached lanes); phase B picked + smoked, NOT launched (no prereg.lock; GPU-h over cap, see Problems)

# Report E-0090

## Milestones
- [x] code written: code/{env.sh, prep90.py, hybrid90.py, e61.py (verbatim E-0084 copy: per-layer KV bits), job.sh, smoke_a.sh, smoke_b.sh,
      launch_a.sh, launch_b.sh, finalize90.py, finalize.sh, known_answer.py, calib90.py, picks90.py}
- [x] items: 200 MATH test L3-5, random.Random(90090) over 2,842 eligible (MATH-500 texts and E-0078 / E-0085 / E-0087 / E-0089 items
      excluded by index and text); L3 67 / L4 54 / L5 79; 7 subjects (results/items/info.json). Longest prompt p = 1414 tokens.
- [x] sanity test: code/known_answer.py ALL OK (Sess90 == e61.Sess61 bit for bit; prog switch; payload formula vs hand values)
- [x] smoke through the production scorer: phase A 2 items x 4 arms, phase B 2 items x 8 picks (cap 2048); per_unit.jsonl, metrics.json,
      score.py run (results/smoke/smoke.md). Final code hash 19d6fd985aef6af8c94996f6008674eb22e26d8231dd40e37a8141838ec2188c
      (phase A launched at rev 1f7ba1a38df35e80; the runner hybrid90.py is byte-identical in both, sha256 b295921b7f2f490f).
- [x] phase A launched 2026-12-10 09:37 UTC (`bash code/launch_a.sh`): E-0090-A-g0 (GPU 0, pid 496920), E-0090-A-g3 (GPU 3, pid 496939),
      E-0090-A-g7 (GPU 7, pid 496958), host 163f1ef530de. Arms fp / kv4 / kv3 / kv2 x 4 shards of 50 items, cap 32768, B = 50,
      shard-major across lanes (complete paired shards first); each unit <= 2 h timeout; each lane runs finalize.sh under flock at its end.
      At 10:10 UTC: fp s0 step 14000 (6 of 50 unfinished), kv4 s0 step 12000 (19), kv3 s0 step 10000 (26). Projected ~1.1 h per unit,
      lanes of 6 / 5 / 5 units -> lanes end about 16:30-17:30 UTC; ~18 GPU-h.
- [x] phase B: tiers, calibration, picks with configs and slack (below); each pick smoked on 2 items. NOT launched (no prereg.lock).
- [ ] done (results/per_unit.jsonl complete; finalize.done)

## Phase B tiers and picks (results/picks/picks.json, picks90.log, calib.json, sensitivity.txt)
Memory = KV payload by E-0084's formula (KIVI groups of 32 with fp16 scale + zero, last 32 tokens BF16) per full-attention layer
(8 layers: 3, 7, ..., 31; 4 KV heads x 256), batch 1, at peak length p + L = 1414 + 32768; W4 AWQ-only weights and PACE48 state equal
across quantized arms. Payload-controlled, not a measured peak. Uniform: KV4 10.03, KV3 8.027, KV2 6.03 KiB/token; FP 32.
T_3 = 8.0267 KiB/token, T_2.5 = 7.0278 KiB/token.

| arm | tier | K bits (layers 3..31) | V bits (layers 3..31) | prog | KiB/token | slack (KiB/token) | sum of single dJ |
|---|---|---|---|---|---|---|---|
| sens3 (1, KVTuner-style proxy) | T_3 | 2 2 4 4 4 2 4 2 | 2 4 4 2 2 2 4 4 | - | 8.027 | 0.0000 | .00088 |
| mix3 (2, E-0084 rule scaled) | T_3 | 2 2 2 2 4 4 4 4 | 2 2 2 2 4 4 4 4 | - | 8.027 | 0.0000 | .00161 |
| prog3 (3, progressive) | T_3 | 4 (all) | 4 (all) | KV4 -> KV2 at s = 25,920 | 8.021 | 0.0056 | - |
| knap3 (4, knapsack on JSD) | T_3 | 3 3 3 3 3 3 3 3 | 2 4 3 3 3 2 4 3 | - | 8.027 | 0.0000 | .00037 |
| sens25 | T_2.5 | 2 (all) | 2 4 4 2 2 2 4 4 | - | 7.028 | 0.0000 | .00192 |
| mix25 (= E-0084 a2mix: KV4 on 27, 31) | T_2.5 | 2 2 2 2 2 2 4 4 | 2 2 2 2 2 2 4 4 | - | 7.028 | 0.0000 | .00217 |
| prog25 | T_2.5 | 4 (all) | 4 (all) | KV4 -> KV2 at s = 22,496 | 7.019 | 0.0084 | - |
| knap25 | T_2.5 | 2 2 3 3 3 2 3 2 | 2 3 3 2 2 2 3 3 | - | 7.028 | 0.0000 | .00134 |

No pick equals another arm or a uniform arm; none infeasible. So phase B = 8 distinct arms (+ uniform KV3 / KV2 reused as comparators).
Calibration (arms 1 and 4; code/calib90.py, job E-0090-B-calib-r2, 440 s on GPU 7): W4 AWQ-only + PACE48, KIVI KV4 everywhere except one
half (layer, K|V) at 2 or 3 bits; token-averaged JSD to the FP model (BF16 W / KV, FP32 state) on wikitext-2-raw TRAIN, 8 x 2048 tokens,
teacher-forced in 128-token calls with the KIVI rule after every call (JSD over tokens 128-2047). J: all-KV4 .01721, uniform KV3 .01797,
uniform KV2 .02332. Single-change dJ range: K2 +.00009 .. +.00033; V2 +.00003 .. +.00171 (largest: V of layers 31, 27); K3 / V3 -.00010 ..
+.00009 (several negative: at this sample size the 3-bit dJ is at noise level; recorded, not corrected).

Ready launch command (do not run before the lock and a GPU-h decision): `bash experiments/E-0090/code/launch_b.sh` — refuses without
prereg.lock; one job per GPU 0 / 3 / 7, each waits for its phase-A lane's end line in jobs.jsonl (file check, no pid), then chains its
phase-B units (8 arms x 4 shards, shard-major), then finalize.sh. finalize90.py then writes the per-tier Use tables (Bonferroni per tier).

## Against published work

## Calls
- 2026-12-10 exec_1 · items drawn; runner / finalize / known-answer / calibration / picks code; phase-A smoke (4 arms) and phase-B
  smoke (8 picks); phase A launched on GPUs 0, 3, 7; phase-B calibration run (GPU 7, co-located with phase A) and picks; launch_b.sh ready,
  not launched. Files changed: only under experiments/E-0090/ (code/*, results/{items,picks,smoke,logs}/*, jobs.jsonl, report.md);
  raw rows outside the project root at /SSD/actquant_rloop/E-0090/{raw,raw_smoke}.

## Breakdown and outputs
Phase A is running; finalize.sh (run by each lane at its end, also runnable by hand on partial rows) writes results/tables.md (per arm:
bits per layer, payload / slack, accuracy, finish rate, accuracy given finish (post-treatment), cap rate 16K / 32K, tokens mean /
median, s/item, failure types, loops, margin / entropy / log-prob signals; per level; per subject; paired differences vs FP / KV3 / KV2
with bootstrap 95% and sign test; per-tier Use tables), results/examples.md (a win, a capped loss, a wrong answer per arm, quoted tails
with signals), per_unit.jsonl (by level / subject), outputs.jsonl.
Smoke only so far (cap 2048, not results): 23 of 24 rows cap_open_think; mix3 answered smoke|351 correctly in 2026 tokens.

## Deviations from the prereg
- Smoke cap 2048 (run cap 32768); in the phase-B smoke prog s = 1024 so the switch is exercised. Not in the run.
- Interpretations the prereg leaves open (PI to confirm before the lock): (a) arm 2 "scaled to the tier" = KV4 (K and V) on the LAST m
  full-attention layers, KV2 elsewhere, m the largest count at or under the tier (E-0084 protected the last two; m = 4 at T_3, 2 at T_2.5).
  (b) arm 1 greedy rule = halves ranked by dJ at 2 bits, all start at 2 bits, each half in rank order gets the highest of {4, 3} that fits.
  (c) "E-0062-style short calibration" = wikitext-2 train, 8 x 2048, 128-token calls (as above); arm 4 knapsack minimizes the sum of the
  same single-change dJ (exact DP). (d) prog: all rows of a batch switch at generated token s (prompt reservation p = 1414).
  (e) Use rule pairs: each phase-B arm of a tier vs every arm with payload at or under that tier (uniform KV3 / KV2 and phase-B arms,
  each unordered pair once), Bonferroni over that list per tier.
- Batch 50 per HF generate call (E-0087 used 40 per benchmark); per-item seeds make the sampled stream batch-independent; the batch
  composition (shard) is the same for every arm.

## Problems / what a fix round needs
- **GPU-h**: phase A ~18 GPU-h (measured pace ~1.1 h per 50-item unit at 32K; an HF batch runs until its longest item ends). Phase B as
  registered = 8 distinct arms x 200 items = 32 units ~ 35 GPU-h. Total ~53 GPU-h > the 36 GPU-h cap. launch_b.sh runs all 8; the PI must
  either raise the cap (~+17 GPU-h) or register fewer phase-B arms / items before the lock. Nothing of phase B was launched.
- The 3-bit single-change dJ values are at noise level (some negative), so the arm 1 / arm 4 orderings among 3-bit choices rest on noise
  at 8 x 2048 tokens; the 2-bit V sensitivities (layers 31, 27) dominate. More calibration text would change the picks only within the
  calibration rule; not done (it would be a prereg change).
- Phase-A unit time with co-located work rose ~1.6x vs E-0087 while the calibration / smoke ran on the same GPUs; the 2 h per-unit
  timeout leaves ~0.8 h margin. A unit that times out scores its shard as missing (finalize reports SHORT); re-running launch_a.sh is
  refused, but the per-unit commands in jobs.jsonl skip finished units and can be re-run on a free lane.

## Cleanup
- Deleted: nothing created needed deletion (the failed first calibration wrote no file; no caches, envs or copies made).
- Left on purpose: /SSD/actquant_rloop/E-0090/raw_smoke (~1.5 MB; smoke rows cited in smoke.md), /SSD/actquant_rloop/E-0090/raw (phase-A
  rows being written; ~0.5 MB per item expected, ~0.4 GB for phase A), results/smoke/picks/ (smoke specs + calib smoke, cited),
  results/logs/* (all jobs), results/picks/* (picks and calibration used by launch_b.sh).
