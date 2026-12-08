status: done        # running | smoke_pending | done | failed | infeasible | blocked

# Report E-0050

**Score (scripts/score.py, verdict.json): verdict `kill`, problems [], lock_ok true** (prereg sha256 b796d1a1ee6c73b8…).
Code hash after the fix round: 2a525c172c7706085682b38047a2c2b048a195a7588aa0d0ed7679f3eaf559a5.

| role | metric | group (vs) | threshold | value | bootstrap ci95 | n | status |
|---|---|---|---|---|---|---|---|
| win | trace_nll_4bit | DIR (GGA) | below −0.003 | +0.08529 | [+0.08217, +0.08849] | 300 paired | not met |
| win | trace_nll_4bit | DIR (ACC) | below 0 | +0.08625 | [+0.08302, +0.08946] | 300 paired | not met |
| win | greedy_acc_4bit | DIR (GGA) | above 0 | −0.14000 | [−0.18333, −0.10000] | 300 paired | not met |
| win | trace_nll_6bit | DIR (GGA) | below 0.0005 | +0.01434 | [+0.01361, +0.01506] | 300 paired | not met |
| win | mech_m1_minus_m2_upper95 | all | below 0 | +0.00016 | [−0.00031, +0.00064] * | 100 | not met |
| kill | greedy_acc_4bit_upper95 | DIR_vs_GGA | below 0 | −0.09855 | [−0.14188, −0.06188] * | 300 | **met** |

\* The two upper-bound rows are now written per item (fix round exec_2, see "Fix round" below). The row value is the
registered paired 95% upper bound, exactly equal to the earlier aggregate. The score.py ci95 on these two rows is the
bootstrap spread of that upper bound; it is not the interval of the difference itself.

## Fix round (exec_2, 2026-12-09): the two upper-bound rows
- Before: score.py returned `invalid`. It flagged mech_m1_minus_m2_upper95/all and greedy_acc_4bit_upper95/DIR_vs_GGA:
  each was one aggregate row with 1 unit.
- Change, in code/finalize50.py only: the new function `emit_upper_items` writes one row per item.
  - value_i = d_i + 1.96·SE(d)
  - greedy: d_i = correct(dir4) − correct(gga4), 300 items, unit `4bit:gen:<idx>`
  - mech: d_i = NLL(M1) − NLL(M2), 100 items, unit `4bit:mech:<idx>`
  - SE is the paired SE over all items.
  - So the row mean score.py computes is exactly mean(d) + 1.96 SE, the registered estimand. Each row carries `by`: the item's subject and level, state_bits 4, position_bin all.
  - The plain d_i are also written, as rows `info_greedy_acc_4bit_upper95_paired_diff`, `info_mech_m1_minus_m2_upper95_paired_diff` and `info_greedy_acc_6bit_upper95_paired_diff`. They are not registered and not scored.
  - The informational 6-bit upper bound is written the same way.
- Why not plain d_i under the registered names: score.py would then score their mean. For mech that is −0.00034, which would meet the win row "below 0", although the registered upper bound (+0.00016) does not. So plain d_i would change the decision.
- Check against the earlier aggregates (same numbers):
  - greedy_acc_4bit_upper95 = −0.09855 (before −0.09855)
  - mech upper95 = +0.00016 (before +0.00016)
  - score.py's own bootstrap (2000, seed 0) on the plain paired-difference rows:
    - greedy DIR−GGA: mean −0.14000, ci95 [−0.18000, −0.10000]. Upper end −0.100 vs the normal-approximation −0.0986.
    - mech M1−M2: mean −0.00034, ci95 [−0.00085, +0.00015]. Upper end +0.00015 vs +0.00016.
- Re-run: `python3 code/finalize50.py --res results --expect_items 300 --expect_mech 100` gives ok, 15,780 per_unit rows (was 14,383).
  - 3 aggregate rows were removed, +1,400 per-item rows were added, and 0 other rows changed value (checked by key against the previous per_unit.jsonl).
  - Then `python scripts/score.py experiments/E-0050 --out experiments/E-0050/verdict.json`.
- finalize.sh was not re-run: it pulls from gs15 via /home1 paths. The PI already pulled the results; only finalize50.py was re-run.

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
- [x] full run: 8 shards EXIT 0; PI pulled + finalized; fix round exec_2 made the two upper-bound rows per item; score.py: kill, problems [], lock_ok true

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
- 2026-12-09 exec_2 (fix round, CPU only, no new measurement):
  - finalize50.py now writes the two registered upper-bound rows per item (value d_i + 1.96·SE). Then reran finalize50.py and score.py: kill, problems [], lock_ok true. Filled in the score, the breakdown, the examples and the cleanup.
  - Files changed: experiments/E-0050/{code/finalize50.py, results/per_unit.jsonl, results/metrics.json, results/summary.md, results/outputs.jsonl (regenerated, same content), results/finalize.log, results/finalize.done (one line appended), verdict.json, report.md}.
  - Nothing outside the experiment.

## Breakdown and outputs
Sources: results/summary.md (full tables), verdict.json `checks[].by` (score.py per level), results/outputs.jsonl and results/gen/shard*.jsonl.
Model: Qwen3.5-4B only. The 300 verdict items are the MATH-500 items not in E-0049.

### Bits (4 / 6), teacher-forced trace NLL per token (FP thinking traces, 2048 tokens)
| arm | 4-bit nll | 4-bit KL to fp | 4-bit top1 = fp | 4-bit margin | 6-bit nll | 6-bit KL | 6-bit top1 = fp | 6-bit margin |
|---|---|---|---|---|---|---|---|---|
| fp | 0.1239 | 0 | 1 | 8.431 | | | | |
| uniform | 0.1582 | 0.0372 | 0.9558 | 7.847 | 0.1305 | 0.0059 | 0.9815 | 8.231 |
| GGA | 0.1471 | 0.0192 | 0.9671 | 7.726 | 0.1257 | 0.0013 | 0.9911 | 8.331 |
| DIR | 0.2324 | 0.1143 | 0.9235 | 7.165 | 0.1401 | 0.0194 | 0.9678 | 8.123 |
| ACC | 0.1462 | 0.0216 | 0.9649 | 7.734 | 0.1257 | 0.0014 | 0.9909 | 8.327 |

- DIR − GGA trace NLL is positive at both bit widths: +0.0853 at 4 bits, +0.0143 at 6 bits.
  - DIR is lower on 0/300 items at both widths.
  - DIR's state relative error is 0.287 at 4 bits (GGA 0.118) and 0.066 at 6 bits (GGA 0.024).
- ACC − GGA: −0.00096 at 4 bits, lower on 191/300 items, CI [−0.00126, −0.00066]. At 6 bits −0.00004, CI spans 0.
  - ACC's KL to fp is higher than GGA's at both widths (+0.0024 / +0.0001). NLL and KL disagree in sign.

### Position bins (paired DIR − GGA trace NLL, mean [95% CI], DIR lower on)
| bits | [0,256) | [256,1024) | [1024,2048) (n 296) |
|---|---|---|---|
| 4 | +0.0390 [+0.0368, +0.0412], 3/300 | +0.0784 [+0.0749, +0.0820], 0/300 | +0.1015 [+0.0968, +0.1061], 0/296 |
| 6 | +0.0027 [+0.0022, +0.0032], 78/300 | +0.0112 [+0.0106, +0.0119], 1/300 | +0.0199 [+0.0188, +0.0210], 3/296 |

- The gap grows with decode position in every bin at both widths.
- GGA vs uniform repeats E-0049's profile at 4 bits: worse in [0,256) (+0.0038) and better later (−0.0197 in [1024,2048)).
- The registered rows use position_bin "all". score.py's position-bin levels show n 0, because the per-bin rows are separate metrics (trace_nll_{b}bit_bin*). The bin numbers above come from summary.md.

### Subject and level (score.py per level)
- trace_nll_4bit DIR − GGA is positive with a CI above 0 at every level (1-5: +0.089 … +0.083) and in every subject.
  - Smallest: Precalculus +0.065 [0.058, 0.072]. Largest: Counting & Probability +0.106 [0.094, 0.118].
  - 6 bits: every level and subject is positive, from +0.0116 (Precalculus) to +0.0186 (Geometry).
- greedy_acc_4bit DIR − GGA by level:
  - 1: −0.231
  - 2: −0.170
  - 3: −0.141
  - 4: −0.178
  - 5: −0.051 (GGA itself 0.05 at level 5)
  - Every level's CI is below 0.
- greedy_acc_4bit DIR − GGA by subject:
  - Algebra −0.213 and Prealgebra −0.229 (CI below 0)
  - Intermediate Algebra −0.016 [−0.048, 0] (GGA only 0.02 there)
  - Counting & Probability and Geometry: CI reaches 0
- The kill row's value per level, with the global SE shift (level mean d + 1.96·SE_all, so it is not a per-level bound):
  - below 0 at levels 1-5
  - above 0 only in Intermediate Algebra (+0.025)
- mech M1 − M2 (upper-bound rows) by subject:
  - Counting & Probability −0.0023 (n 5)
  - Precalculus +0.0024 (n 12)
  - the other subjects have CIs that span 0
  - by level, all CIs span 0

### Greedy generation (thinking on, 4096-token cap)
| arm | acc @4 | cap hits @4 | think closed @4 | acc @6 | cap hits @6 | think closed @6 |
|---|---|---|---|---|---|---|
| fp | 0.210 | 237 | 70 | | | |
| uniform | 0.113 | 266 | 40 | 0.183 | 245 | 59 |
| GGA | 0.190 | 243 | 64 | 0.230 | 231 | 80 |
| DIR | 0.050 | 285 | 15 | 0.173 | 248 | 59 |
| ACC | 0.203 | 239 | 73 | 0.173 | 248 | 56 |

- Paired accuracy differences:
  - dir4 − gga4: −0.140, wins/losses 2/44, +42 cap hits
  - acc4 − gga4: +0.013 [−0.033, +0.060], 27/23
  - dir6 − gga6: −0.057 [−0.100, −0.013], 14/31
  - acc6 − gga6: −0.057 [−0.098, −0.015], 12/29
- Failure types counted in all 2,700 outputs (9 rows × 300 items):
  - correct: 458, every one with `</think>` closed
  - length_cap: 2,147. Of these, 2,089 hit the cap inside thinking and 58 hit it after `</think>`, before a boxed answer.
  - repetition: 95
  - wrong_answer: 0
  - no_answer: 0
  - So every incorrect output is a cap hit. The 4096-token cap decides accuracy: fp itself hits it on 237/300 items.
- gga4 → dir4 transitions:
  - correct → length_cap: 40
  - correct → repetition: 4
  - length_cap → repetition: 14
  - repetition → length_cap: 14
  - length_cap → correct: 2
- gga6 → dir6 transitions:
  - correct → length_cap: 30
  - length_cap → correct: 13
- On the 63 items fp solves, the arms solve:
  - 4 bits: uniform 22, GGA 36, DIR 12, ACC 35
  - 6 bits: uniform 37, GGA 44, DIR 34, ACC 36
- Mean length of correct outputs: 2,069 to 2,405 tokens in every arm (DIR4 2,126).

### Mechanism (100 items, uni4 base, edits on the 64 heads)
- M1 − M2:
  - all positions: −0.00034 [−0.00084, +0.00016], M1 lower on 52/100
  - [0,256): +0.00005
  - [256,1024): −0.00047 [−0.00110, +0.00017]
- M1 − base: −0.00015 [−0.00064, +0.00034]. M2 − base: +0.00019 [−0.00028, +0.00066].
- Verification, pooled:
  - The feasible set F is 10.5% of (head, step) pairs. Edits were applied on 65.9% of F.
  - M1 norm deviation max 0; M2 counts exact on 100%; budget within 2% on 100%.
  - Base elements: 75.3% lost or reversed (43.4% lost, 31.9% reversed). After M1: 5.2%.
  - M2: mean α 1.27; 36.6% of elements edited.

### Examples (quoted from results/gen/shard*.jsonl; signals: the same item's teacher-forced row in results/tf)
- **DIR win, idx 449** (L1 Algebra, gold 47):
  - dir4: correct, 2,688 tokens, tf nll 0.2526, KL 0.1301, top1=fp 0.916, margin 7.50. Tail: "…$$45 + 2 = 47$$ … Thus, the value of $5\star 1$ is 47.\n\n\boxed{47}".
  - gga4: length_cap at 4,096 tokens inside thinking, tf nll 0.1411, KL 0.0173, top1=fp 0.964, margin 8.49. Tail: "…I will stick with multiplication.\n\n    *   Let's check if the prompt implies a specific context. No.\n    *   Standard algebraic notation rules apply.\n    *   $".
- **DIR loss (cap), idx 47** (L5 Algebra, gold 5):
  - gga4: correct, 3,408 tokens, nll 0.1702, KL 0.0194, margin 7.65. Tail: "$$a + b + c = 7 + (-2) + 0 = 5$$\n\n\boxed{5}".
  - dir4: length_cap, nll 0.2751, KL 0.1389, top1=fp 0.908, margin 6.98. Tail: "…Roots: $x = 7, -2$.\n    *   So $a=7, b=-2$.\n    *   Horizontal asymptote: $y=0$.\n    *   $a+b". It had the answer, but was still in thinking at the cap.
- **DIR loss (repetition), idx 266** (L3 Prealgebra, gold 33/100):
  - gga4: correct, 2,638 tokens, nll 0.1824, KL 0.0216.
  - dir4: repetition, nll 0.3321, KL 0.1824, top1=fp 0.891, margin 7.11. Tail: "Let's write the response.\n    Total outcomes: 100.\n    Favorable outcomes: 33.\n    Probability: 33/100.\n\n    Let's write the response.\n    Total outcomes: 100.\n …" (loop).
- **ACC win, idx 468** (L4 Algebra, gold 8):
  - acc4: correct, 2,459 tokens, nll 0.1824, KL 0.0304, margin 7.49.
  - gga4: length_cap, nll 0.1867, KL 0.0264, margin 7.44. Tail: "…Final check on calculation.\n    *   $3.5 \times 3.5 = 12.25$.\n    *   $12.25 - 4 = 8.25".
- **ACC loss, idx 116** (L2 Algebra, gold 2):
  - acc4: length_cap after `</think>` (n_think 3,625), nll 0.1098, KL 0.0158, margin 8.06. Tail: "$$x = 2$$\n\n**Verification:**\nSubstitute $x = 2$ back … Right side: $256". Cut off during verification, before \boxed.
- **Uniform win, idx 133** (L3 Prealgebra, gold 120):
  - uni4: correct, 1,944 tokens, nll 0.1500, KL 0.0390. Tail: "The measure of the largest angle is $120^\circ$.\n\n\boxed{120}".
- **Uniform loss, idx 2** (L3 Algebra, gold 14/3):
  - uni4: length_cap, nll 0.1076, KL 0.0298, margin 10.24. Tail: "…$14/3$ is a common fraction.\n\n    The solution seems robust.\n\n    Let's consider if there is any other interpretation." The fp row also hits the cap on this item.

Smoke readings (kept from exec_1): 2 items, 192-token traces, mini calibration (2 segments × 128 decode steps). They show only the scale of the mechanism.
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
7. greedy_acc_4bit_upper95 and mech_m1_minus_m2_upper95 use mean + 1.96 × paired SE (normal approximation), as E-0049 did. Since exec_2 they are written as per-item rows d_i + 1.96·SE, whose mean is that bound.
8. Model: Qwen3.5-4B only. The sdpa backend is recorded in every log ("attn sdpa").

## Problems / what a fix round needs
- None open. exec_2 fixed the two 1-unit rows that made score.py return invalid. The 4096-token cap is hit by fp on 237/300 items, so greedy accuracy measures finishing within the cap (see Breakdown).
- Risk: the 4096-token gen at 36 rows per batch was not timed in the smoke, which ran 18 rows × 160 steps. If shards run long, the 24 GPU-h budget can be exceeded (estimate ≈ 20-21).
- The first launch (E-0050-smoke, E-0050-sanity-s0..s6) failed on an import order. jobs.jsonl has their end lines.
- One launch was refused because another user had taken GPU 0 (E-0050-sanity2-s0); it was relaunched later on GPU 7.

## Cleanup
- exec_2: deleted the scratch copy of the previous per_unit.jsonl and the score output (session scratchpad, ≈3 MB). Nothing on gs15 or /SSD was touched: the PI cleans /SSD/actquant_rloop/E-0050 after the audit.
- exec_1:
- Deleted:
  - gs15 containers aqrl_E-0050_E-0050-{smoke, smoke2, smoke3, sanity-s0..s6, sanity2-s0..s6} (all exited)
  - the gs15 copy of results/smoke (a few MB)
  - results/tmp: the helper's ssh control socket, removed by the helper itself
- Left on purpose:
  - /SSD/actquant_rloop/E-0050: the shards have ended and the PI copied the results (md5-identical). Per the brief, the PI removes it after the audit.
  - gs15 /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B: shared model copy (E-0049 note), used by this run.
  - results/smoke (3.8 MB): cited by smoke.md and the audit.
  - results/sanity and results/logs: cited by this report.
  - results/calib, trace, tf, gen, mech: the final copies from the full run, used by finalize50.py and the audit.
