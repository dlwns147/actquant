status: running        # full run detached (E-0072-chain-a, E-0072-chain-b2); finalize.sh pending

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
- [ ] done: when both chain-a and chain-b2 have an end line in jobs.jsonl, run `bash code/finalize.sh`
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

## Decision conditions (prereg) — pending the full run
(a) weyl6a within 0.05 of fp on dev with fewer bytes than PACE48 (6.4375): bytes condition met (6.00006); accuracy pending.
(b) both 2x2 terms >= 0.05 in accuracy or cap rate in some cell: pending.
(c) 300 x arms at 16K <= 64 GPU-h: pending (analysis.py projects from the step clock).
finalize.sh writes them to results/metrics.json ("conditions") and results/table.md.

## Calls
- 2026-12-09 exec_1 · wrote code, sanity, smoke (E-0072-smoke), launched E-0072-chain-a / -b; chain-b failed (anchor load), fixed run72.py, re-smoked (E-0072-smoke2), relaunched E-0072-chain-b2; handed over running · files: everything under
  experiments/E-0072/ (code/*, results/smoke/*, results/logs/*, jobs.jsonl, report.md); nothing outside it.

## Breakdown and outputs
Pending finalize (results/table.md: per cap {8K, 4K} x arm: acc, cap rate, loop rate, tokens, margin, failure types;
paired discordances).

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

## Cleanup
- Deleted: nothing created by this call was unneeded (no temp files, caches or environments made; the smoke outputs are
  cited by smoke.md and this report).
- Left on purpose: results/smoke/* (smoke evidence: raw outputs ~few MB, anchor.pt / anchor.json, errcheck.json,
  sanity.json, per_unit.jsonl, metrics.json, table.md); results/logs/* (job logs incl. the failed chain-b);
  results/anchor.pt + results/raw/* (written by the running chains, needed by finalize).
