status: running        # running | smoke_pending | done | failed | infeasible | blocked

# Report E-0050

Full run in progress on gs15 (RTXPro6000, tf5 image, sdpa in every arm).
- Run ids: E-0050-full-s0 … E-0050-full-s7, on gs15 GPUs 0-7, one shard per GPU, items i % 8.
  - s0 first computes the DIR calibration and the DP. s1 first computes the ACC calibration.
  - The other shards run their FP traces, then wait for results/calib/alloc50.json.
- Prereg sanity passed: gga4 − uni4 = −0.01161 vs E-0049's −0.01166 (|Δ| 0.00006, tolerance 0.002).
- Smoke passed through score.py (problems [], lock_ok).
- When all 8 shards end, the PI check runs: `NSH=8 bash experiments/E-0050/code/finalize.sh`, then
  `python scripts/score.py experiments/E-0050 --out experiments/E-0050/verdict.json`, then `bash tools/gs15/clean.sh E-0050`.

## Milestones
- [x] code written. All files are new, in experiments/E-0050/code/:
  - common50.py:
    - verdict items: the 300 MATH-500 items not in E-0049's 200
    - q_step: E-0049's quantizer arithmetic, also returning the code step; checked identical to q_state
    - lost / reversed categories (`cats`)
    - arm tables
    - M1 / M2 writeback edits (class Mech, mech_quant)
  - calib50.py: DIR and ACC scores, then E-0049's DP with E-0049's pivots → results/calib/alloc50.json
  - run50.py: phases sanity / trace / tf / mech / gen
  - finalize50.py, finalize.sh, launch.sh, gs15_inputs.txt
  - Reused unchanged (read-only): E-0049 code/common49.py (model, quantizer q_state, writeback patch, data), E-0049 results/calib (alloc.json: GGA cost, gga4/gga6 allocations, pivots; w.pt), E-0049 results/trace (sanity), search_tf5/model/hybrid
  - No file outside experiments/E-0050 was changed.
- [x] sanity test passed (E-0050-sanity2-s0..s6, all EXIT 0): −0.01161 vs −0.01166, within 0.002. See "Sanity".
- [x] smoke through the production scorer (E-0050-smoke3; results/smoke/smoke.md):
  - score.py: problems [], lock_ok, every win / kill row shows a value
  - per_unit.jsonl: 79 rows
- [x] full run launched (E-0050-full-s0..s7, jobs.jsonl), and every shard was seen running:
  - s0 was in the DIR calibration (segment 30/32)
  - s1 was in the ACC calibration (segment 4/32)
  - s2-s6 were writing FP traces
  - s7 had loaded the model
- Code hashes (`find code -type f | sort | xargs sha256sum | sha256sum`):
  - smoke3: a3c57ff54fd72364…
  - full-s0: 2585b784685bd7f2…
  - full-s1..s7: b46704f1fca25cfc…
  - Only files no job imports changed between them: finalize50.py (unit ids, re-run on the smoke outputs), finalize.sh, launch_rest.sh.
  - common50.py, calib50.py and run50.py are byte-identical to the smoke3 code.
- [ ] done

## What the arms are (facts of the implementation; every arm is one batch row of the same input)
- uniform = uni4 / uni6: every head at 4 / 6 bits, no pivots. This is E-0049's uniform arm, and the sanity contrast uses it.
- GGA = gga4 / gga6: E-0049's faithful allocation, read from E-0049 alloc.json and not recomputed.
- DIR = dir4 / dir6 and ACC = acc4 / acc6: E-0049's two-stage DP, unchanged.
  - Same menu ({2,4,6,8} @4, {4,6,8} @6), same 32 FP16 pivots (E-0049's GGA preliminary step), same B_int (2816 / 4352).
  - So GGA, DIR and ACC have exactly equal state code bytes.
  - Check: the DP copy, run on E-0049's GGA cost, reproduces E-0049's gga4 / gga6 allocation with 0 mismatching heads.
- DIR score, no gradients:
  - Data: 32 WikiText-2 train prefixes of 1024 tokens (E-0049's segment starts). The FP model continues each one greedily for 1024 tokens (unlabeled free-running decode; EOS suppressed).
  - On those decode steps, with FP activations fixed, each layer's state runs under writeback with every head at b ∈ {2,4,6,8}, starting from Q(S_fp).
  - Per element: u = S_cand − S_prev, r = Q(S_cand) − S_prev.
    - reversed: u·r < 0
    - lost: not reversed, |u| < step/2, and |r| < |u|/2
  - Score: DIR(h,b) = Σ_i ω_dec(h,i) · share over (t, j) of (lost or reversed), where ω_dec(h,i) = mean_t (A_tᵀq_t)_i² on the decode steps.
- ACC score (rival R2):
  - Data: E-0049's GGA calibration segments (32 × 2048 WikiText-2 train, CE-sum loss) and GGA's adjoint G^wb_t.
  - Each layer's state runs under writeback at b from t = 1024.
  - Score: ACC(h,b) = mean over the 128 stride-8 positions ≥ 1024 of ½‖G^wb_t ⊙ (S^b_t − S^fp_t)‖² (accumulated deviation, no direction term).
- Mechanism:
  - Heads: the 64 heads with the largest |dir4 − gga4| bit gap. Ties are broken by the normalized cost gap, then by head id.
  - Items: the first 100 verdict items. Rows: base / M1 / M2, all at uni4. Teacher-forced on the first 1024 decode tokens of each item's FP trace (`--mech_len 1024`).
  - M1: zero the error of the lost / reversed elements, then rescale the remaining error to the original norm.
  - M2: shrink the error by (1 − α) on an element set. α·‖e_m‖ equals M1's change norm on the same writeback. Elements whose category would change are excluded, so every element keeps its category and the counts are exact.
  - Feasible set F: (head, step) pairs where both edits are feasible on the base row's realized writeback. The base row is never edited.
  - An edit is applied only on F, and only where both edited rows' own edits are feasible, so M1 and M2 are edited on the same pairs.
  - Verification shares go to metrics.json `mech_verification`.

## Sanity (prereg: gga4 − uni4 on E-0049's 200 items and archived traces, within 0.002 of −0.0117)
Runs E-0050-sanity2-s0..s6 (rows [uni4, gga4], E-0049's alloc), results/sanity/shard*.jsonl.

| quantity | E-0050 | E-0049 |
|---|---|---|
| gga4 − uni4 trace NLL, all positions (n 200) | **−0.01161** (SE 0.00058) | −0.01166 (SE 0.00058) |
| [0,256) | +0.00364 | +0.00365 |
| [256,1024) | −0.00443 | −0.00452 |
| [1024,2048) (n 199) | −0.02103 | −0.02105 |

- |Δ| to −0.01166 is 0.00006, inside the 0.002 tolerance: **pass**.
- Per item and arm, |NLL(E-0050) − NLL(E-0049)| has mean 0.00007 and max 0.0057.
  - Rows differ only in batch composition (2 rows here, 10 in E-0049). That changes bf16 matmuls slightly.
- The 4-bit position profile repeats: GGA is worse than uniform in the first 256 decode steps and better later.

## Runs
- smoke: E-0050-smoke3 (EXIT 0). E-0050-smoke and the first sanity launch failed: ModuleNotFoundError from the import order; fixed. E-0050-smoke2 ran the pre-fix mechanism.
- sanity: E-0050-sanity2-s0..s6 (gs15 GPUs 7, 1-6)
- full:
  - E-0050-full-s0 (GPU 0): DIR calibration + dp, then shard 0/8
  - E-0050-full-s1 (GPU 1): ACC calibration, then shard 1/8
  - E-0050-full-s2..s7 (GPUs 2-7): shard k/8
  - s1-s7 were launched by the time-limited helper code/launch_rest.sh (kit.sh bg, `process/helpers/E-0050-launch_rest.log`). It waited for each sanity container to exit, then launched the shard on that GPU. It ended after the last launch (all on the planned GPUs; no "-g<gpu>" fallback was used).
- Each shard runs, in order:
  - trace: FP thinking traces, 2048 tokens
  - tf: 9 rows fp, uni4, gga4, dir4, acc4, uni6, gga6, dir6, acc6
  - mech: its share of the first 100 verdict items
  - gen: 9 rows × 4 items per batch, thinking on, 4096-token cap
- Expected time per shard, from smoke timings: trace ≈ 5 min, calib wait ≈ 15 min, tf ≈ 31 min, mech ≈ 17 min, gen ≈ 75 min (36 rows per step, not measured at that batch size).
  - That is ≈ 2.3 h per shard, ≈ 18 GPU-h for 8 shards.
  - With the sanity (7 shards × ~18 min ≈ 2.1 GPU-h) and the smokes (< 0.1 GPU-h), the total estimate is ≈ 20-21 GPU-h of the 24 budgeted.
  - The gen batch time is the uncertain part: if a shard's gen runs > 2× slower than estimated, the budget is exceeded. The PI can read the `gen` lines in the logs.

## Calls
- 2026-12-09 exec_1: wrote the code, ran 3 smokes (the last passed through score.py) and the sanity (passed), then launched the 8 full shards on gs15. The last 7 were launched by a time-limited helper.
  - Files changed: experiments/E-0050/{report.md, jobs.jsonl, code/*, results/smoke/*, results/sanity/*, results/logs/*}. Pulled mid-run (partial, superseded by finalize): results/{calib,trace}/.
  - Nothing outside the experiment was changed, apart from the helper's log process/helpers/E-0050-launch_rest.log and its line in process/helpers.txt (both written by kit.sh bg).

## Breakdown and outputs
Pending finalize.

Smoke readings: 2 items, 192-token traces, mini calibration (2 segments × 128 decode steps). They carry no meaning for the hypothesis, and are shown only so the mechanism's scale is visible.
- In the mechanism on the 64 heads at 4 bits:
  - 72% of base-row elements per step are lost or reversed: 41% lost, 31% reversed.
  - The feasible set F covers 16% of (head, step) pairs.
  - Edits are applied on 75% of F.
  - M2's α averages 1.25, so the error sign flips on the edited elements. Its magnitude is still reduced. M2 edits 39% of elements.
- The mini-calibration DIR@4 allocation was extreme: INT2/4/6/8/FP16 = 486/2/74/174/32.

## Deviations from the prereg (and fill-ins where it is silent)
1. Mechanism prefix: "decode prefixes" has no length in the prereg. The run uses the first 1024 decode tokens of each item's FP trace (`--mech_len 1024`), for cost: 192 tokens took 15 s / item in the smoke.
   - Position-bin rows of the mechanism therefore cover [0,256) and [256,1024) only.
2. Mechanism feasibility: the edits apply only on the feasible pairs (F ∩ both rows feasible), not on every (head, step). In the smoke, M2 could not absorb M1's budget with categories held fixed on most pairs. The estimand NLL(M1) − NLL(M2) is therefore an effect of edits on that subset.
   - metrics.json `mech_verification` will report the shares: F, applied, norm, counts, budget.
3. Update categories are operational definitions (common50.cats):
   - reversed: u·r < 0
   - lost: not reversed, |u| < step/2 and |r| < |u|/2
   - u and r are measured against the previous stored state, which includes the decay term. With per-step refitted scales, small grid drifts count as reversals.
4. DIR data: an FP greedy continuation (EOS suppressed) of the 32 WikiText-2 prefixes. ACC data: GGA's own WikiText-2 calibration segments, so the R2 rival differs from GGA only in accumulated vs snapshot residual.
   - Both scores use fixed FP activations within each layer, as GGA does.
   - Writeback runs from token 1024; ACC uses stride-8 positions.
   - ACC is not bitwise deterministic (backward atomics): the smoke2 and smoke3 mini-calibrations gave acc4 histograms that differ by 1-2 heads.
5. Uniform arm = E-0049's uni4 / uni6, with no pivots. It is equal to GGA / DIR / ACC under the paper's nominal accounting (pivots replace INT8 heads). In raw code bytes GGA / DIR / ACC store 32 FP16 heads more.
   - GGA, DIR and ACC have exactly equal bytes with one another. No registered row uses uniform.
6. Greedy generation:
   - an fp row is added as a reference; it is not an arm
   - an answer counts only after `</think>`, so a cap hit inside thinking is a length_cap
   - 4 items × 9 arms per generate call, left-padded. All arms of an item are in the same call. Padding is masked at the GDN input (modeling_qwen3_5 apply_mask_to_padding_states).
7. greedy_acc_4bit_upper95 and mech_m1_minus_m2_upper95 use mean + 1.96 × paired SE (normal approximation), as E-0049 did.
8. Model: Qwen3.5-4B only. The sdpa backend is recorded in every log ("attn sdpa").

## Problems / what a fix round needs
- None blocking at launch.
- Risk: the 4096-token gen at 36 rows per batch was not timed in the smoke, which ran 18 rows × 160 steps. If shards run long, the 24 GPU-h budget can be exceeded (estimate ≈ 20-21).
- The first launch (E-0050-smoke, E-0050-sanity-s0..s6) failed on an import order. jobs.jsonl has their end lines.
- One launch was refused because another user had taken GPU 0 (E-0050-sanity2-s0); it was relaunched later on GPU 7.

## Cleanup
- Deleted:
  - gs15 containers aqrl_E-0050_E-0050-{smoke, smoke2, smoke3, sanity-s0..s6, sanity2-s0..s6} (all exited)
  - the gs15 copy of results/smoke (a few MB)
  - results/tmp: the helper's ssh control socket, removed by the helper itself
- Left on purpose:
  - gs15 /SSD/actquant_rloop/E-0050 (≈0.5 GB + outputs): the 8 running shards use it. Remove it with tools/gs15/clean.sh E-0050 after finalize.sh has pulled the results.
  - gs15 /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B: shared model copy (E-0049 note), used by this run.
  - results/smoke (3.8 MB): cited by smoke.md and the audit.
  - results/sanity and results/logs: cited by this report.
  - results/calib and results/trace: partial mid-run pulls; finalize.sh re-pulls them.
