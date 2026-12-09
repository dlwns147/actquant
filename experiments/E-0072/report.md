status: done        # both chains done (rc 0), finalize.sh ok; 0 GPU-h used in this call

# Report E-0072 (feasibility check for C-0155: 6/7-bit fixed-width GDN state, RTN vs Weyl, dynamic vs anchored scale)

## Milestones
- [x] code written: code/{arms72.py, calib.py, run72.py, analysis.py, sanity.py, errcheck.py, env.sh, job.sh,
      smoke.sh, launch.sh, finalize.sh}. Code hash (after the run72.py fix) 91b42338ce8eb497802a51e2292ae625e0775ba283f5ade8289cfbf776b3ffab
      (first smoke at 892de0e0...; see smoke.md)
- [x] sanity test: ALL PASS (results/smoke/smoke.md, sanity.json)
- [x] smoke through the production path (2 dev items, cap 1024, rtn6 + weyl6a + production calib): per_unit.jsonl and
      metrics.json written; score.py runs (lock_ok, verdict "none": the prereg has no predictions block, as a
      feasibility check). See results/smoke/smoke.md.
- [x] full run launched on gs15 GPU 2 (host 163f1ef530de), 100 E-0067 dev ids, cap 8192, bs 100:
      E-0072-chain-a (pid 346408, 17:27: calib -> rtn6a, weyl6a, rtn6), RUNNING at hand-over (calib done, rtn6a generating);
      E-0072-chain-b (pid 346426) FAILED rc 1 at start (run72.py loaded the not-yet-written anchor for weyl6) -> fixed,
      re-smoked (E-0072-smoke2), relaunched as E-0072-chain-b2 (pid 347798: weyl6, rtn7, weyl7), RUNNING.
      Expected: ~1 h per arm with the two chains sharing the GPU -> ~3 h wall, ~3-4 GPU-h (cap 6).
- [x] done (finalize.sh ok, results/finalize.done lists chain-a, chain-b2): when both chain-a and chain-b2 have an end line in jobs.jsonl, run `bash code/finalize.sh`
      (writes results/per_unit.jsonl, metrics.json [conditions a/b/c, clip, scale_drift, throughput], table.md,
      verdict.json, finalize.done), then fill "Breakdown and outputs" and the three conditions.

## What runs (prereg items 1-4)
- Arms (state only; W / KV / conv state BF16; Qwen3.5-4B; thinking; E-0064 sampler and scorer; cap 8192, re-read at 4096):
  rtn6, weyl6, rtn7, weyl7 (E-0064 per-store dynamic scale: fp32 scale + int16 zero per 128 values; Weyl phase entirely
  float64), rtn6a, weyl6a (anchored per-(layer, value head) scale / zero from calib.py: min / max of every stored fp
  state over 32 WikiText-2 test windows x 1024 tokens, 64-token prefill then one token per step; clipped codes counted
  per layer / head / store-index bucket).
- Comparators reused unchanged from E-0067 results/raw (same 100 ids, sampler, scorer, cap): fp, pace48 (6.4375 b),
  gga+pw-rtn (GGA@44+PW-S8; 4.747 b measured old state, 5.78 b with the PW queue by formula).
- Bytes (measured, packed at store 64): rtn6 / weyl6 6.375 (+32 b counter per sequence for Weyl) b/value; rtn7 / weyl7
  7.375; rtn6a / weyl6a 6.000 (+ counter) + 4,608 model-wide bytes of per-head constants.
- Recorded per item and arm (results/raw/<arm>.jsonl): generated ids, answer, failure type, tokens, cap / stop,
  repeat ratio (all and last 1,024), entropy, top-1 prob, margin median / mean, low-margin fraction, log-prob sum;
  per-token margin / entropy traces in <arm>.traces.npz; info.json: bytes, clip counts, per-head dynamic scale at
  store indices 0..8191 (drift), step clock every 512 steps (throughput / 16K projection).
- Loop: capped AND 8-gram repeat ratio of the last 1,024 ids >= 0.5 (analysis.py).

## Smoke findings (facts; full numbers pending)
- weyl6a (anchored, Weyl) produced incoherent text from the first tokens on both smoke items and stopped early (209 / 111
  tokens; margin median 0.78 vs fp 6.94). Clip rate 4.2e-7 of writes.
- On real prompt-end states (errcheck.py): relative state error rtn6 0.050, weyl6 0.071, rtn6a 0.286, weyl6a 0.627
  (median over layers); the per-head min/max anchor puts ~96% of values on the zero code (anchor step ~0.0155 vs
  |state| median ~3e-4).

## Decision conditions (prereg; results/metrics.json "conditions")
(a) NOT met. weyl6a (anchored, Weyl, 6.00006 b < PACE48 6.4375 b: bytes ok) accuracy 0.00 vs fp 0.77 (8K) / 0.54 (4K): gap 0.77 / 0.54, far above 0.05.
(b) Met by the prereg's rule (>= 0.05 change in accuracy or cap rate in some cell), but every qualifying change is a change in failure type, not a gain:
    8K, dynamic->anchored: RTN acc -0.05 (0/5 discordant), cap +0.04; Weyl acc -0.06 (0/6), cap -0.64 (cap replaced by early stop in garbage text).
    8K, RTN->Weyl: dynamic acc +0.01 (4/3), cap -0.31, loop 0.03 -> 0.64; anchored acc 0.00 (0/0), cap -0.99. 4K: same signs (+0.02 / -0.19; 0.00 / -0.99).
    At 7 b dynamic: Weyl - RTN acc +0.30 (34/4), cap -0.36, loop 0.00 -> 0.53.
(c) Met. Projected 300 items at 16K (analysis.py, from the measured step clock; GPU shared by two chains): 7-arm set (rtn6, weyl6, rtn6a, weyl6a, fp, pace48, gga+pw) 42.2 GPU-h; all 9 arms 51.0 GPU-h (<= 64).
    Caveats: weyl6a stopped at ~238 tokens, so its projection uses 2,238 steps; weyl7's step-clock slope is negative (fit unreliable); fp / pace48 / gga+pw are E-0067 walls x median 16K/8K ratio (2.40).
Per the prereg's decision rule (a, b, c all required) the conditions are not all met -> C-0155 parks with these numbers (PI decides).

## Results (100 dev ids, Qwen3.5-4B, thinking, cap 8192 / re-read at 4096; full table results/table.md)
| arm | b/value | acc 8K | cap 8K | loop 8K | acc 4K | cap 4K | mean tok 8K | margin med |
|---|---|---|---|---|---|---|---|---|
| fp | 16 | 0.77 | 0.23 | 0.00 | 0.54 | 0.46 | 4278 | 6.52 |
| pace48 | 6.4375 | 0.77 | 0.22 | 0.01 | 0.45 | 0.55 | 4581 | 6.37 |
| gga+pw-rtn | 4.747 (5.78 w/ PW queue) | 0.80 | 0.19 | 0.00 | 0.58 | 0.42 | 3969 | 6.73 |
| rtn6 | 6.375 | 0.05 | 0.95 | 0.03 | 0.04 | 0.96 | 7901 | 3.42 |
| weyl6 | 6.375 (+32 b/seq) | 0.06 | 0.64 | 0.64 | 0.06 | 0.77 | 6554 | 6.57 |
| rtn7 | 7.375 | 0.09 | 0.91 | 0.00 | 0.06 | 0.94 | 7772 | 3.98 |
| weyl7 | 7.375 (+32 b/seq) | 0.39 | 0.55 | 0.53 | 0.33 | 0.66 | 5826 | 6.61 |
| rtn6a | 6.000 (+4,608 B model-wide) | 0.00 | 0.99 | 0.03 | 0.00 | 0.99 | 8127 | 1.64 |
| weyl6a | 6.000 (+32 b/seq, +4,608 B) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 238 | 0.79 |
Loop = capped and 8-gram repeat ratio of last 1,024 ids >= 0.5 (loop rate at 4K: weyl6 0.77, weyl7 0.20, others <= 0.04).
Paired discordances (only-hi / only-lo, 8K; full list incl. 4K in results/table.md): fp - rtn6 74/2, fp - weyl6 72/1, fp - rtn7 68/0, fp - weyl7 41/3,
fp - rtn6a 77/0, fp - weyl6a 77/0; pace48 - rtn6 74/2 (same width ~6.4 b); pace48 - weyl6a 77/0; gga+pw - weyl6a 80/0; weyl7 - rtn7 34/4; weyl6 - rtn6 4/3.
SE of a paired difference at n=100 is 0.02-0.055 (table.md has se_at_300).

## Clip rate and scale drift (anchored arms, info.json / metrics.json)
- Clipped writes: rtn6a 4.6e-7 of all writes, weyl6a 1.5e-6; 584 / 462 of 768 heads had >= 1 clip (per-head 95th pct 4.6e-5 / 3.4e-4). Clipping is not the failure: the min/max anchor is coarse.
- Dynamic scale, ratio of the per-store scale to its store-index-0 value, rtn6, layer 1: median ~0.86-0.91 over 8K stores, 5th-95th pct range 0.2 .. 2.4; layers 4-256: 5th pct 0.03-0.16, 95th pct 5.7-8.7. Anchored step / dynamic step median ratio ~20 (5th pct ~4, 95th pct ~1000).
  Weyl6 / rtn7 / weyl7 drift in metrics.json["scale_drift"].
- Errcheck (smoke, prompt-end states, median relative state error): rtn6 0.050, weyl6 0.071, rtn6a 0.286, weyl6a 0.627.

## Bytes and throughput
Bytes per value as in the table (scales included; the anchored arms add 4,608 model-wide bytes, not per sequence). Throughput (bs 100, two chains sharing GPU 2, so slower than alone): tok/s rtn6 273, weyl6 233, rtn7 287, weyl7 255, rtn6a 226, weyl6a 23 (stopped early; step ~0.45 s). Peak memory ~40 GiB per chain. E-0067 arms: fp 489, pace48 427 tok/s (shared with 4 other jobs). GPU-h at 16K, 300 items per arm: rtn6 5.65, weyl6 5.45, rtn7 5.52, weyl7 3.28 (unreliable fit), rtn6a 8.91, weyl6a 7.12 (2,238 steps), fp 1.75, pace48 2.14.

## Calls
- 2026-12-09 exec_1 · wrote code, sanity, smoke (E-0072-smoke), launched E-0072-chain-a / -b; chain-b failed (anchor load), fixed run72.py, re-smoked (E-0072-smoke2), relaunched E-0072-chain-b2; handed over running · files: everything under
  experiments/E-0072/ (code/*, results/smoke/*, results/logs/*, jobs.jsonl, report.md); nothing outside it.

## Breakdown and outputs
Per-level tables (cap x arm; failure types; paired discordances): results/table.md (above summary). Per-item outputs (generated ids, answer, failure type, tokens, margin / entropy / top-1 / log-prob signals) are results/raw/<arm>.jsonl (+ .traces.npz per-token margin / entropy); results/per_unit.jsonl is the scorer input. (No separate outputs.jsonl: raw/*.jsonl is it.)
Failure types counted (8K):
- rtn6 / rtn7 / rtn6a: almost all `cap_open_think` (95 / 91 / 76; rtn6a also 23 `cap_after_think`), loop rate 0-0.03, margin median 3.4 / 4.0 / 1.6 vs fp 6.5, last-256 entropy 0.80 / 0.70 / 1.08 vs fp 0.27: the model keeps thinking without repeating, with a flatter distribution.
- weyl6 / weyl7: `cap_open_think` 56 / 46 of which loop 64 / 53 per 100 capped items (repeat ratio last 1,024 = 0.91 / 0.59), margin median 6.6, entropy 0.16 / 0.17: confident repetition; plus `stop_open_think` 23 / 5 and `cap_after_think` 8 / 9. Weyl7 gets 39 correct.
- weyl6a: no capped item; `stop_open_think` 82, `no_number` 8, `wrong_number` 10; mean 238 tokens, margin median 0.79, entropy 4.2: incoherent text from the first tokens.
- fp / pace48 / gga+pw: 22 / 21 / 19 `cap_open_think`, no loops.
By cap: at 4K the weyl7 loop rate is 0.20 (53 at 8K): its capped items at 4K are mostly still-reasoning, repeating only later. rtn arms' cap rate is ~0.95 at both caps.
Examples (id; tokens; signals):
- win, weyl7 id 51 (correct, 4,300 tok, margin median 3.6, last-256 entropy 0.28): "...192 - 32 = 160 square feet ... \boxed{160}".
- win, rtn6 id 510 (correct, 950 tok, margin 6.5, entropy 0.17): "... 6 pies x $30/pie = $180 ... \boxed{180}" (one of rtn6's 5 correct).
- loss, weyl7 id 156 and weyl6 id 51 (capped, 8,192 tok, repeat ratio last 1,024 = 1.00, margin median 9.9 / 7.6, entropy 0.01 / 0.02): output ends in "*   *   *   *   ..." repeated.
- loss, rtn7 id 51 (capped, 8,192 tok, repeat 0.04, margin 3.5, entropy 0.75): still enumerating cases ("... either $16-4=12$ and $12-6=6$, or"), no loop (weyl7 answered the same item correctly).
- loss, weyl6a id 51 (stop_open_think, 625 tok, margin 0.69, entropy 6.0): "Hereical way:  y of  on it, Let == a can1)  ). To, it to the step x so using 2's ..."; id 156 (111 tok, margin 0.75): "Here. 1 is given: \"cost\" <think>\".l\",Iers\" To,, we!..."
Where claims fail: Weyl's loop rate is not a 6-bit-only effect (weyl7 0.53 at 8K); the anchor result (0.00) is for one anchor rule (min/max) and says nothing about a clipping anchor.

## Deviations from the prereg
- Anchor rule not fixed by the prereg: used per-(layer, head) min / max over the calibration states (no percentile /
  clipping knob). With it, clipping is ~0 and resolution is coarse (smoke). A clipping anchor would be a different arm.
- Calibration window length (1,024 tokens, 64-token prefill, teacher-forced steps) not fixed by the prereg.
- The two chains share GPU 2 (each ~40 GiB): wall times and the GPU-h projection include that sharing (E-0067's
  reused walls also ran with other jobs on the server).
- The prereg has no predictions block: score.py reports verdict "none" (expected for a feasibility check).

## Problems / what a fix round needs
- chain-b failed on the anchor load (fixed, relaunched as chain-b2; see smoke.md). The run72.py fix was edited while
  chain-a was running: chain-a's later commands (weyl6a, rtn6) start the edited file. The edit only skips the anchor load
  for dynamic arms; weyl6a still loads it; rtn6 never used it. Same quantization code for all arms.
- If a chain dies: rerun only the missing arms with `bash code/job.sh <new run id> 2 "cd \$E72/code && python run72.py
  --arm <arm> --model \$M4B --anchor $E72/results/anchor.pt --bs 100 --max_new_tokens 8192 --out $E72/results/raw/<arm>.jsonl"`
  and add the run id to finalize.sh's grep.

## Calls (cont.)
- 2026-12-09 exec_2 · ran finalize.sh, read table / metrics / outputs, filled the report; 0 GPU-h · files changed: results/{analysis.log,per_unit.jsonl,metrics.json,table.md,score.out,finalize.done}, verdict.json, report.md; nothing outside the folder.

## Cleanup
- Deleted: nothing created by this call was unneeded (no temp files, caches or environments made; the smoke outputs are
  cited by smoke.md and this report).
- Left on purpose: results/smoke/* (smoke evidence: raw outputs ~few MB, anchor.pt / anchor.json, errcheck.json,
  sanity.json, per_unit.jsonl, metrics.json, table.md); results/logs/* (job logs incl. the failed chain-b);
  results/anchor.pt + results/raw/* (written by the running chains, needed by finalize).
- exec_2: deleted nothing (no temp files made; results/raw 30 MB, anchor.pt and logs kept: cited by the report / finalize).
