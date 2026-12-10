status: partial (phase B stopped, Q-028)        # phase A (fp, kv4, kv3, kv2 x 200) finalized; phase B stopped by the PI (D-058), no comparison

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

## Phase B cost rule applied (fixed before any phase-B accuracy)
Union cost > 45 GPU-h (phase A ~18 + phase B ~35). Every pick is kept; common paired n = 150 (first 150 of the frozen item order = 3 shards of 50).
Arithmetic: cap 27 GPU-h for phase B / (8 arms x ~1.1 GPU-h per 50 items) = 153 items -> rounded down to the shard size = 150.
Phase B = 8 arms x 3 shards = 24 units x ~1.1 h = ~26.4 GPU-h (<= 27). finalize90.py (NB = 150) compares phase-A arms on the same 150 items for the
phase-B families and reports phase A on all 200 separately.
Launch: `bash code/launch_b.sh` (now GPUs 1, 2, 4 only; unit u -> lane u mod 3, 8 units per lane, <= 2 h each, then finalize under flock).
Run ids E-0090-B2-g1 (pid 511899), -g2 (511918), -g4 (511937), host 163f1ef530de, launched 10:02:25 UTC. Each waits for the `end` line of
E-0089-B-g<gpu> in E-0089/jobs.jsonl and <1 GB used on its GPU. Expected: E-0089 ends ~11:30-12:00 UTC; phase-B lanes then ~8.8 h -> end ~20:30-21:00 UTC.
Correction: an earlier launch (E-0090-B-g1,2,4,5,6 at 10:01:29, 5 lanes incl. GPUs 5, 6 that belong to E-0091) was stopped 10:02 by exact pid while
still in its wait loop (no unit had started; cancelled end lines in jobs.jsonl); launch_b.sh was changed to GPUs 1, 2, 4 and run id B2.

## Against published work

## Calls
- 2026-12-10 exec_1 · items drawn; runner / finalize / known-answer / calibration / picks code; phase-A smoke (4 arms) and phase-B
  smoke (8 picks); phase A launched on GPUs 0, 3, 7; phase-B calibration run (GPU 7, co-located with phase A) and picks; launch_b.sh ready,
  not launched. Files changed: only under experiments/E-0090/ (code/*, results/{items,picks,smoke,logs}/*, jobs.jsonl, report.md);
  raw rows outside the project root at /SSD/actquant_rloop/E-0090/{raw,raw_smoke}.
- 2026-12-10 exec_2 (fix round) · fixed n = 150 for phase B (arithmetic above); stopped the stale 5-lane launch (pids 511123/142/161/180/199 and their sleeps); launch_b.sh edited (GPUS=(1 2 4), run ids E-0090-B2-g*); launched 3 lanes. Files changed: code/launch_b.sh, jobs.jsonl, report.md, results/logs/E-0090-B-g{1,2,4,5,6}.log (stale, wrote only wait output), results/logs/E-0090-B2-g*.log.


## Finalize (exec_3, phase A only, Q-028 / Q-033; 0 GPU-h)
- Phase A: lanes E-0090-A-g0 / g3 / g7 ended rc 0 (jobs.jsonl); all 4 arms x 200 items present. finalize.sh had exited rc 4 only because the
  stopped phase-B arms are short; results/tables.md, examples.md, metrics.json, outputs.jsonl, per_unit.jsonl (common 150) and per_unit_A200.jsonl
  (phase A, 200) are from that run. `finalize.done` NOT written (phase B incomplete). New script code/phaseA_report.py -> results/phaseA_tables.md
  (phase A on 200: arm table, paired differences with bootstrap 95% and sign test, failure split by level and by output-length bin, per subject, 3 examples per arm).
- verdict.json: NOT written. The prereg is a measurement with no win / kill rule, and its Use rule needs the phase-B arms. No blind audit packet.
- Phase B arms, stopped (D-058, Q-028), partial n = 50 of 150 (first shard only), NO comparison made on them:
  mix25 (acc 76.0 on 50), mix3 (78.0), prog3 (74.0), sens3 (82.0). Their rows in results/tables.md are partial and not evidence; the Use-rule tables there (tier T_3, T_2.5) are void.
- Phase A, 200 items, cap 32K, capped = 0 (no-rotation hybrid KV, payload KiB/token by formula, not a measured peak):

| arm | acc | finish | cap 32K | tokens mean / median | KV KiB/token | acc vs fp [95% CI] (only-arm / only-fp) |
|---|---|---|---|---|---|---|
| fp | 87.0 | 90.5 | 9.5% | 12522 / 9190 | 32.0 | - |
| kv4 | 65.5 | 67.0 | 32.0% | 18800 / 17267 | 10.02 | -21.5 [-28.0, -15.0] 5/48 |
| kv3 | 62.5 | 65.0 | 35.0% | 19046 / 18518 | 8.03 | -24.5 [-31.0, -18.0] 3/52 |
| kv2 | 48.5 | 50.0 | 49.5% | 21668 / 32391 | 6.03 | -38.5 [-45.5, -31.5] 3/80 |

  kv3 vs kv4 -3.0 [-9.0, +2.5] 14/20 p=0.39 (not distinguishable); kv2 vs kv4 -17.0 [-23.5, -10.5]; kv2 vs kv3 -14.0 [-20.0, -8.5].
- Where it holds / fails (breakdown, results/phaseA_tables.md): the loss is almost all non-finishing, not wrong answers. Accuracy given finish is 96-98% in every arm
  (post-treatment, labelled); wrong boxed answers 7 / 3 / 5 / 3 (fp / kv4 / kv3 / kv2); no-answer rows 19 / 66 / 70 / 100. Per level, cap 32K: L3 4 / 18 / 24 / 31%, L4 11 / 24 / 31 / 43%,
  L5 13 / 49 / 47 / 70% (fp / kv4 / kv3 / kv2); L5 accuracy 85 / 49 / 53 / 30. By output-length bin, rows that finish are right at 88-100% in every arm and every bin up to 32K
  (so within a finished output there is no visible quality drop); the arms differ in how many rows reach the cap (19 / 64 / 70 / 99 of 200). Subjects: intermediate_algebra
  71 / 42 / 37 / 8, precalculus 71 / 47 / 47 / 35, geometry 90 / 75 / 50 / 40 (n 17-38 each, wide intervals); prealgebra 91 / 89 / 89 / 83 (n 35). The kv3 < kv4 order is not
  supported in aggregate (p 0.39); it holds in geometry (50 vs 75, n 20) and not in number_theory (59 vs 50, n 22).
- Failure types in the examples: capped rows end in loops of one token or phrase ("Wait." x many, "pc,pc,...", "。 。 。"), seen in kv4 / kv3 too, with median margin 4.5-7.5 (fp finished rows 4.75-8.1):
  the signal margins do not separate a looping row from a finishing row. Real examples are in results/phaseA_tables.md (3 per arm). NB: in that file the bracket tag for the fp rows
  reads "arm wrong/capped, fp correct"; for fp it means fp correct and all three quantized arms wrong (first two), or fp wrong and a quantized arm right (third).
- Caveat: no rotation (Hadamard) in these arms; this is the reference the PI named in Q-033, not a KIVI+Hadamard result.

## Calls (exec_3)
- 2026-12-10 exec_3 (phase A finalize) · read finalize outputs, wrote code/phaseA_report.py and results/phaseA_tables.md, updated report.md. Files changed: code/phaseA_report.py (new), results/phaseA_tables.md (new), report.md. Deleted results/.finlock (empty lock file).

## Cleanup (exec_3)
- Deleted: results/.finlock (0 B). Left on purpose: /SSD/actquant_rloop/E-0090/raw (431 MB, rows behind the tables and the examples; phase-B partial shards included), raw_smoke (1.3 MB, cited in smoke.md), all logs. No background processes of this experiment are running.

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
- (resolved in exec_2) GPU-h: phase B cut to n = 150 (~26.4 GPU-h). Zombie bash entries from the stopped jobs remain (PID 1 never reaps); harmless.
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
