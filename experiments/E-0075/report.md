status: done        # full pipeline detached (E-0075-pipe, pid 382689, GPU 2); finalize.sh runs at its end

# Report E-0075 — feasibility check for C-0158 (second-order loss-weighted state-error model vs GGA's diagonal cost)

**State at the end of exec_1 (2026-12-09 ~20:10).** Code written, sanity tests pass, smoke passed through every
stage (scorer, allocator, replay, analysis, score.py). One detached job runs the whole check on GPU 2:
**E-0075-pipe** (pid 382689, started 1796846403; log results/logs/E-0075-pipe.log).
- It runs score_sim (split A), then alloc, then replay (split B), then finalize.sh.
- Measured walls: score_sim 73 s per item, so about 61 min for 50 items. Replay is ≤ 61 configs × 50 items at
  0.8-0.9 s per step for 250 rows: ≈ 13 batches × 1024 steps ≈ 3-3.2 h.
- **Expected end ≈ 4.2 h after the start (about 00:15 on 12-10); ≈ 4.3 GPU-h including the smoke, under the 6 GPU-h cap.**

The four decision conditions are **not evaluated yet**: no scores exist on the full split A, and the replay has not
run. finalize.sh writes them to results/metrics.json → `items.conditions` (a-d).

**Next call:**
1. Check that jobs.jsonl has the E-0075-pipe end line (rc 0) and that results/finalize.done exists.
2. Read results/metrics.json, results/alloc.json and results/table.md, and fill the sections below. No new code is needed.
3. If rc ≠ 0, the step that failed is the last log written: results/logs/{score,alloc,replay,analyze}.log.

## What runs (implementation of prereg items 1-4)
- **Data.** E-0067's 100 BF16 fp dev traces (GSM8K TRAIN, Qwen3.5-4B, thinking), split 50 / 50 by item: numpy
  permutation, seed 75000 (`common.split`). A = scoring, B = held-out replay. The window is the prompt (full
  precision) plus fp's first W = 1024 generated tokens, teacher-forced.
- **Item 1** (`score_sim.py`, split A). One BF16 forward + backward per item, with loss = the summed CE of the generated
  tokens. It uses GGA's Recorder on the GDN op output (g_t = dL/do_t) and GGA's `_normalised_inputs`. Then, per GDN
  layer in fp32:
  - the exact recurrence;
  - GGA's writeback adjoints G^wb_n (Eq. 6) at every n;
  - for 17 options at once, each head's isolated quantized recurrence under the GGA preset: rounded at the prompt end
    and after every decoded token. The options are RTN / Weyl × {2,4,6,8} b × PW-S8 off / on, plus fp16.

  Recorded per [layer, option, head]:
  - D = Σ_p g_p·(õ_p − o_p): the first-order loss change, with all cross terms.
  - The same quantity through the adjoint, Σ_n ⟨G_n, e_n⟩. Check: equal to 2e-6 relative.
  - within = Σ_n ⟨G_n, e_n⟩².
  - diag = Σ_n Σ_ij (G_n ⊙ e_n)²: GGA's Eq. 8 form.
  - error energy; bias (Σe / Σ|e|); error autocovariance at lags 1-64; the lag profile of the G-weighted cross-time
    products.
  - GGA's own Eq. 8 on the exact states every 8th token (`diagfp`).

  The scores:
  - **Score_full = ½E[D²]**
  - **Score_diag = ½E[diag]**
  - Score_within = ½E[within]
  - **Score_tau** = E[‖e‖²/N] · min(τ_h, W), with τ_h from E-0067's probe (results/tf/all/tf_fp.npz).
- **Item 2** (`alloc.py`). Each score is allocated with GGA's two-stage rule on the 16-option menu:
  - Costs are in units of 1/32 b: 32 b per head, +33 with PW (1.03125 b).
  - Preliminary DP at 4 b × 768. The 32 largest residual costs become fp16 pivots. The rest are re-allocated at
    GGA@44's B_int = 2816 b.
  - Every allocation has nominal 4.333 b/value, the same as the locked GGA@44 (4.747 b with scales).

  Disputes are counted for full vs diag, full vs tau, full vs within, and each score vs the locked GGA@44 plan.
  Exchanges: at heads where the full and diag allocations differ, x = diag's option and y = full's option. Up to 30
  are drawn uniformly (seed 75001); the cap is set by the GPU budget.
- **Item 3** (`replay.py`, split B). Each row is (item, config). A config is GGA@44's locked allocation with a single
  head changed to x or y (`Mix`, a StatefulMethod), or fp (used for the stop weights). For each row, fp's first 1024
  tokens are teacher-forced, and the CE of each forced token and fp's p(</think>) + p(<|im_end|>) are recorded.
  `analyze.py` then computes, per exchange:
  - dL_whole = Σ_t (CE_y − CE_x);
  - dL_stop = the same, weighted by fp's stop probability.

  From those:
  - sign accuracy of full, diag and tau (and within, diagfp). It is reported for all exchanges, for those where the
    raw signs of full and diag disagree, and for equal vs unequal bytes;
  - a bootstrap over the B items (2,000 draws) for the accuracy differences full − diag and full − tau;
  - the cross-time share of the predicted full − diag difference: |Δ(full − within)| / (|Δ(full − within)| + |Δ(within − diag)|).
- **Item 4.**
  - The cost of this check comes from jobs.jsonl.
  - The verdict projection uses E-0067's bs-100 s/step: GGA 0.359, GGA+PW 0.684, linear in the pick's PW share. The
    setup is 3 picks × 300 items × 16,384 steps (3 batches). It is a lower bound: attention growth past 8K is not
    included.
- **Scale-feedback gain (E-0072): not included.** E-0072's chains ended, but E-0072 is not finalized (its
  report says `status: running`, no metrics.json), so the prereg's "if E-0072 has finished" is not met.

## Decision conditions (to be filled from results/metrics.json `items.conditions`)
- (a) disputes ≥ 5% of heads and change the locked pick: pending
- (b) full sign accuracy − diag ≥ 0.15 with lower 95% > 0, and > tau: pending
- (c) predicted gain not entirely within-write (cross-time share; I read > 0.05 as "not entirely", my threshold): pending
- (d) verdict ≤ 40 GPU-h: pending (projection basis above; with no PW in the full pick the three picks cost about
  3 × 4.9 = 14.7 GPU-h; with every head PW the full pick alone is 9.3)

## Milestones
- [x] code written: code/{common.py, score_sim.py, alloc.py, replay.py, analyze.py, test75.py, env.sh, pipeline.sh,
  launch.sh, finalize.sh}. It reuses E-0067's env, statecodecs.fit_codes and the GGA plan, the StateQuant clone's
  GGA Recorder / adjoint path, E-0064's items / make_cache, and E-0067's tau probe.
- [x] sanity test: ALL_PASS. fit_multi ≡ fit_codes for all 16 options, the Weyl phase is exact, and the PW
  exact-queue identity holds (results/smoke/smoke.md).
- [x] smoke through every stage. 2 A items / 2 B items at W 64, including a known-answer config identical to the base,
  which gave dL = 0.0000 exactly. score.py: verdict "none" (the prereg has no predictions block), lock_ok true.
- [x] full run launched: E-0075-pipe (jobs.jsonl).
- [ ] done: finalize.sh → results/{per_unit.jsonl, metrics.json, outputs.jsonl, table.md, finalize.done}, verdict.json.

Code hash: **bbcd573ece8ad6d38f9effcfcec36cb8674a48c118d1c83ff828f4065bb6f5e5** (launched code; smoke ran on the same .py files).

## First full-run readings (score.log, items 51 and 206, W 1024)
D vs adjoint sum: max relative difference 2.3e-6 / 2.2e-6. Readout vs op: 1.7e-3. Peak memory 23.7 GiB. 73 s per item.

## Breakdown and outputs
Pending the end of E-0075-pipe. results/table.md lists one row per exchange: options, locked option, τ, the predicted
differences under full / diag / tau, and measured dL whole (SE) / stop. results/outputs.jsonl has dL per item.
Smoke-only (2 items, W 64; not results): full vs diag allocations differed on 70% of heads and full vs locked on 84%.
Smoke error energy per write (mean over heads): rtn2 2.7, weyl2 19.1. Weyl at 2 b has about 7× the error energy of
RTN at 2 b, because of the ±1 / ±3 level spacing.

## Deviations from the prereg
- PW-S8 queue kept exact (fp32) instead of FP8 E4M3 in both scoring and replay (StateQuant `PureWrite(queue='fp32')`).
  This is needed so that the readout equals the op's own exact update of the stored logical state (no output
  correction). The bytes are counted as FP8 (33/32 b).
- Replay is capped at 30 disputed exchanges, drawn uniformly at random, rather than all disputes (GPU budget, one GPU).
- Window = the first 1,024 generated tokens of each fp trace (not the whole trace, which averages 4,278 tokens).
  "Stop-position-weighted" = weighted by fp's own probability of </think> or <|im_end|> at each position, because
  fp's actual stop positions mostly lie beyond 1,024.
- Disputes for item 3 come from the allocation differences (diag's option vs full's option at a head). The predicted
  sign is the raw score difference, with no byte adjustment. Accuracy is also reported on the subset where the raw
  signs of full and diag disagree, and split by equal vs unequal bytes.
- Only GPU 2 was used. GPUs 1, 6 and 7 were idle at the start but taken by other users before the launch.

## Problems / what a fix round needs
None so far. Risk: if the full split-A allocation for full vs diag differs on few heads, fewer than 30 exchanges are
replayed (the shorter list is used).

## Calls
- 2026-12-09 exec_1:
  - Wrote the code, ran the sanity tests and the smoke (W 64), and launched E-0075-pipe on GPU 2. Handed over while
    it was running.
  - Files: experiments/E-0075/{report.md, jobs.jsonl, code/*, results/smoke/*, results/logs/*}. Nothing outside
    experiments/E-0075 was changed.

## Cleanup
- Deleted: code/__pycache__ (a few KB) and results/smoke/tput/ (the throughput test's npz, 224 KB; its log tput_bs250.log is kept).
- Killed my own pids 381841 / 381842, the throughput test that started on GPU 1, which another user's process had
  taken in the meantime.
- Kept for the audit: results/smoke/ (score npz, replay npz, logs, smoke.md, per_unit.jsonl, metrics.json).
- Kept because the running job writes to them: results/score, results/replay and results/logs.

## Result (PI, 23:25; finalize ran in the pipe; results/metrics.json items.conditions)
(a) disputes: 45% of heads, 69% of them change the locked pick -> met. (c) cross-time share of the predicted
difference 0.87 -> met. (d) 16.6 GPU-h -> met. (b) held-out sign accuracy on disputed exchanges, full minus diagonal:
-0.03 [-0.17, +0.23] (whole-trace loss), +0.10 [-0.10, +0.23] (stop-weighted); full minus tau rule -0.07 / +0.13 ->
NOT met. -> C-0158 parks: the cross-time / bias terms change which heads the model would pay for, but do not predict
held-out loss changes better than GGA's diagonal cost or a per-head tau rule.
