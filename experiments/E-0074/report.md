status: done           # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0074 — feasibility check for C-0157 (fast- vs slow-τ head protection of the low-bit GDN state; MATH TRAIN dev only)

**Final state after exec_2 (2026-12-09): all chains done, finalize ran, status done. Earlier text below describes exec_1.**

**State at the end of exec_1 (2026-12-09).**
- Item 1 is done, and the sanity tests and smoke passed.
- The dev run (items 2-4) runs detached as 3 chains on GPUs 1, 6 and 7, started at 1796845980. They are expected to end about 3.1 h later (critical path: chain g1).
- Items 2-4 and the three decision conditions are **pending**. The next call runs `bash experiments/E-0074/code/finalize.sh`, then fills the tables below from results/{table.md, metrics.json}, then sets `status: done`.
- No MATH-500 / MATH test item was run. Dev items are MATH **train** only.

| run id | GPU | pid | steps, in order (100 dev ids, cap 8,192, bs 100, one lockstep batch each) | log |
|---|---|---|---|---|
| E-0074-chain-g1 | 1 | 379945 | gpw greedy → gpw sample | results/logs/E-0074-chain-g1.log |
| E-0074-chain-g6 | 6 | 380026 | F greedy → S greedy → F sample | results/logs/E-0074-chain-g6.log |
| E-0074-chain-g7 | 7 | 380107 | bf16 greedy → U greedy → S sample | results/logs/E-0074-chain-g7.log |

- Each chain appends its own end line to jobs.jsonl.
- Projected walls use E-0067's measured bs-100 / 8K walls on the same GPUs and stack: bf16 875 s, RTN codec about 2,940 s, GGA+PW about 5,600 s.
  - g1 about 3.1 h, g6 about 2.5 h, g7 about 1.9 h.
  - **Total about 7.4 GPU-h, plus 0.1 GPU-h of smoke, against the 8 GPU-h cap.**
- If the walls run long, kill only chain g1's sampled gpw step (its pid is the python child of 379945). Write the cut up as a deviation.

Code hash: **0363fce8f960c005d4aa10e4b47c9ce396ef155a02b4306043d4b8c86d552c90**. prereg.lock matches (score.py lock_ok true).

## Item 1 — head ranking from weights only (results/tau.json, results/plans/plans.json, results/tau_rank.log)
- Weight-only time constant: τ_w = 1 / (exp(A_log) · softplus(dt_bias)). This is the GDN decay at a neutral gate input a_t = 0, read from the safetensors of the 24 GDN layers × 32 heads.
- Spearman correlation, over the 768 heads, of τ_w with E-0067's empirical τ (1 / mean(−g_t) over fp's teacher-forced GSM8K-train decode positions): **0.949**. Within layers, the median is 0.960.

| quantile | 0 | .1 | .25 | .5 | .75 | .9 | 1 |
|---|---|---|---|---|---|---|---|
| τ_w (tokens) | 0.10 | 1.33 | 4.38 | 28.2 | 288 | 954 | 8,772 |
| τ_e (E-0067) | 0.17 | 1.37 | 4.36 | 28.4 | 739 | 2,070 | 40,537 |

- The ranks agree in the fast half. The slow tail of τ_w is compressed, because at a_t = 0 the data-dependent gate is ignored.
- **Byte budget = GGA@44 + PW-S8 as implemented in E-0067: 9,088,096 B per sequence = 5.778 b/value** (paper 5.784). Accounting per head:
  - codes: b·d_k·d_v/8;
  - fp16 row factors (d_k) and fp16 column factors (d_v);
  - U, F and S have no pivots and no queues;
  - gpw has the paper's queue bytes for all 768 heads.
- Extra bytes above a uniform 4-bit base (8,704 B/head = 4.25 b/v): 2,403,424 B. Head sets that fit:
  - 4→5 bits: 1,173 heads (more than all 768);
  - 4→6 bits: 586 heads;
  - **4→8 bits: 293 heads (run)**;
  - 4→16 bits: 99 heads.
  
  8-bit is the only listed width at which the F and S sets do not overlap (6-bit would need 586 + 586 > 768 heads).

| arm | plan | bytes | b/value | protected heads: τ_w range | τ_e median of the protected heads |
|---|---|---|---|---|---|
| U | all 5-bit, plus 6-bit on 405 heads spread evenly over the global head index (τ-blind) | 9,086,976 | 5.777 | — | — |
| F | all 4-bit, plus 8-bit on the 293 fastest by τ_w | 9,084,928 | 5.776 | 0.10 – 11.4 | 2.9 |
| S | all 4-bit, plus 8-bit on the 293 slowest by τ_w | 9,084,928 | 5.776 | 84.5 – 8,772 | 981 |
| gpw | GGA@44 + PW-S8 (RTN), E-0067's frozen plan | 9,088,096 | 5.778 | — | — |

- F and S do not overlap. Agreement of the top-293 sets with the τ_e ranking: fast 0.915, slow 0.894.
- Share of heads with τ_e ≤ 32 tokens: 98.6% of the F set, 0.7% of the S set.
- F's extra heads per layer: 11, 18, 19, 18, 18, 10, 13, 3, 6, 9, 10, 6, 6, 8, 9, 11, 14, 13, 14, 15, 21, 14, 15, 12.
- S's extra heads per layer: 20, 10, 9, 11, 12, 10, 13, 14, 14, 18, 9, 13, 17, 11, 15, 16, 16, 9, 16, 8, 6, 5, 8, 13.
- The fast and slow head lists are in results/tau.json.

## Items 2-4 — dev results (MATH train dev, 100 items, cap 8,192; full tables in results/table.md)
All numbers are from `finalize.sh` (results/{table.md, metrics.json, per_unit.jsonl, outputs.jsonl}). 

**Greedy (all 5 arms)**

| arm | b/v | acc | cap_open_think | mean tok | median margin | failure types | wall s |
|---|---|---|---|---|---|---|---|
| bf16 | 16.000 | 0.41 | 0.57 | 6488 | 9.42 | cap_open_think 57, cap_after_think 2 | 824 |
| U | 5.777 | 0.27 | 0.72 | 6927 | 8.39 | cap_open_think 72, cap_after_think 1 | 2373 |
| F | 5.776 | 0.14 | 0.85 | 7493 | 7.92 | cap_open_think 85, cap_after_think 1 | 2372 |
| S | 5.776 | 0.30 | 0.69 | 6860 | 8.97 | cap_open_think 69, cap_after_think 1 | 2372 |
| gpw | 5.778 | 0.53 | 0.46 | 5734 | 8.73 | cap_open_think 46, cap_after_think 1 | 5628 |

**Sampled (F, S, gpw only)**

| arm | acc | cap_open_think | mean tok | median margin | failure types | wall s |
|---|---|---|---|---|---|---|
| F | 0.26 | 0.73 | 7218 | 6.60 | cap_open_think 73, wrong_answer 1 | 2435 |
| S | 0.33 | 0.64 | 6710 | 6.96 | cap_open_think 64, cap_after_think 3 | 2436 |
| gpw | 0.47 | 0.48 | 6268 | 7.19 | cap_open_think 48, cap_after_think 3, wrong_answer 2 | 5629 |

**Paired discordances (only-higher / only-lower arm correct; accuracy, greedy)**
- F − gpw: −0.39 (0 / 39). F − S: −0.16 (4 / 20). F − U: −0.13 (1 / 14). S − U: +0.03 (13 / 10). gpw − U: +0.26 (26 / 0).
- bf16 − U: +0.14 (21 / 7). bf16 − F: +0.27 (30 / 3). bf16 − gpw: −0.12 (4 / 16).
- Sampled: F − gpw −0.21 (0 / 21); F − S −0.07 (4 / 11).
- cap_open_think mirrors accuracy in every pair (table.md has all rows). Nearly every non-correct item is cap_open_think. Wrong answers are rare (3 in sampled mode, 0 in greedy).

**Precision projection (95% half-width at 300 items, from the dev discordance rates)**
- Greedy: F − gpw 0.055, F − S 0.053. Sampled: F − gpw 0.046, F − S 0.043.
- A 3-point non-inferiority margin on F vs gpw is not resolved at 300 items (0.055 and 0.046 are both above 0.03). A 6-point F − S difference is resolved only barely: 0.043 is below 0.06 sampled and 0.053 is below 0.06 greedy.

**Decision conditions (prereg "Decision after it")**
| condition | greedy | sampled |
|---|---|---|
| (a) hw(F − gpw) ≤ 0.03 and hw(F − S) ≤ 0.05 | **not met** (0.055 / 0.053) | **not met** (0.046 / 0.043; the first part fails) |
| (b) \|F − S\| ≥ 0.04 acc or ≥ 0.05 cap_open_think | met (−0.16 / +0.16) | met (−0.07 / +0.09) |
| (c) 300 items × 5 arms ≤ 40 GPU-h | met: 11.3 GPU-h at 8K, ≥ 22.6 at 16K (lower bound) | met: 8.75 at 8K, ≥ 17.5 at 16K, for 3 arms only; 5 arms not measured |

Condition (a) fails in both modes, so per the prereg rule C-0157 parks with these numbers. Conditions (b) and (c) are met. (c) in sampled mode covers 3 arms.
- The discordance counts are one-sided (F never beats gpw), so the paired SE is an estimate from only a few discordant items.
- Direction of F vs S: S (slow-τ heads at 8 bits) beats F (fast-τ heads at 8 bits). That is the opposite of a fast-head-protection reading. F is also below the τ-blind U (−0.13) in greedy.
- Direction of gpw: gpw is above U by +0.26 and above bf16 by +0.12 in greedy. Its sampled accuracy (0.47) is also above F and S.

## Milestones
- [x] **Code written** (experiments/E-0074/code):
  - env.sh, tau_rank.py, mathitems.py, mathscore.py, run_dev.py, analysis.py;
  - test_e74.py, known_answer.py, job.sh, smoke.sh, launch.sh, finalize.sh.
  - Reused read-only: E-0067 statecodecs (GGACodec / fit_codes / packing / bytes_formula, make_arm for gga+pw-rtn) and gga_plan.pt; E-0064 sampler.py and scorer.py; StateQuant / hybridquant (E-0054).
- [x] **Sanity tests: ALL_PASS, 35 checks** (results/smoke/smoke.md, tests.log):
  - MATH equivalence and typing cases;
  - 100 dev golds;
  - U / F / S pack-unpack bit-exact against the fake-quant output;
  - measured bytes equal the formula;
  - state error falls with bits;
  - all arms within the budget;
  - F and S are disjoint and of equal size.
- [x] **Smoke** through the production runner: 2 items × 5 arms greedy, plus F sampled, cap 1,024. All rc 0.
  - Every row is cap_open_think at 1,024.
  - Measured packed b/v: U / F / S 5.776-5.777; gpw base 4.747, plus queues by formula, = 5.778.
  - score.py: verdict "none", lock_ok true. This feasibility prereg has no predictions block, so no win / kill rows exist.
  - **Known-answer contrast exact**: F − S +0.10 (10 / 0), hw 0.034; F − gpw +0.05 (5 / 0), hw 0.025.
- [x] **Full dev run launched** (see the table above).
- [x] done: finalize.sh, tables, conditions (exec_2).

## Implementation choices
1. **Codec for U / F / S**: E-0067's GGACodec (step_quant.fit) with RTN final codes. It uses per-head bits from the plan file, w = 1 (no calibration weights), no pivots, no PW queues, and no 2-bit heads.
   - Rounding points are as in E-0067: full precision in the prompt, rounded at the prompt end, then every decoded token.
   - F and S differ only in which heads get 8 bits.
2. **gpw** = E-0067's `make_arm("gga+pw-rtn")` with the frozen E-0067 plan, which was calibrated on WikiText-2 train, not on MATH.
3. **MATH scorer**:
   - Stop / think typing is E-0064's: the EOS must come before the cap slot, with a `</think>` before it.
   - The answer is the last brace-matched `\boxed{}` after the first `</think>`.
   - Equivalence is the Hendrycks `strip_string` normalisation, then an exact string match, otherwise an exact Fraction match when both sides are one number. math-verify is not installed, and nothing was installed.
   - The type `no_boxed` replaces `no_number`.
   - A diagnostic `gold_boxed_in_think` is recorded and never scored.
4. **Dev items**: MATH train (EleutherAI/hendrycks_math, 7 subjects, 7,500 items), downloaded to /SSD/huggingface/datasets. 100 ids drawn with numpy default_rng(74000), in results/dev_ids.json.
   - By subject: intermediate algebra 21, prealgebra 19, algebra 17, number theory 15, geometry 13, precalculus 8, counting & probability 7.
   - By level: L5 31, L4 25, L3 20, L2 21, L1 3.
5. **Greedy** = argmax with the same per-step signals recorded (raw top-1 − top-2 logit margin, entropy, top-1 probability). **Sample** = the E-0064 seeded sampler (seed 64000 + id).
6. **Recorded per item** (results/raw/<decode>/<arm>.jsonl; outputs.jsonl after finalize):
   - generated ids, tail text, answer, type, tokens, `</think>` position;
   - margin / entropy summaries;
   - per-step margin, entropy and chosen-token probability in .traces.npz.

## Deviations from the prereg
- **Sampled decoding is run for F, S and gpw only.** Running bf16 and U sampled too would make about 8.6 GPU-h, over the 8 GPU-h cap. Greedy covers all 5 arms. The F − gpw and F − S discordances exist in both modes, and U / bf16 gaps in greedy only.
- **Budget**: the matched bytes are E-0067's implemented GGA+PW, 5.778 b/v, not the paper's 5.784. All arms are at or below 5.778.
- The 16K projection is extrapolated (2 × 8K, a lower bound), not measured.

## Problems / what a fix round needs
None known. The runs use the PyTorch reference GDN kernels (no flash-linear-attention), as in E-0067. That is slow, but it matches E-0067's walls.

## Breakdown and outputs
Per-subject and per-level accuracy / cap_open_think tables for both modes are in results/table.md (n per cell is 3-31, so cells are noisy).
- **Subject, greedy**: F is at or below S in all 7 subjects except precalculus (0.00 both) and ties intermediate_algebra at about 0.05-0.10. F reaches 0.00 on counting & probability, geometry and number theory, where S gets 0.43 / 0.23 / 0.13. gpw is at or above U in every subject.
- **Level, greedy**: F is 0.00 at Level 4 (S 0.24, gpw 0.44) and 0.06 at Level 5 (S 0.16, gpw 0.23). The F gap to S is present at Level 2-4. Levels 1 (n = 3) and 5 are too small or too hard to separate arms.
- **Failure types**: almost all failures are cap_open_think (the thinking trace never closes within 8,192 tokens). There is no wrong-answer class in greedy mode. gpw closes thinking most often.
- **Signals (greedy means over 100 items)**: repeat_ratio bf16 0.29, U 0.32, F 0.44, S 0.31, gpw 0.25. Mean per-step entropy bf16 0.267, U 0.288, F 0.286, S 0.268, gpw 0.267. Median margin: bf16 9.42, gpw 8.73, S 8.97, U 8.39, F 7.92. F has the most repetition, the lowest margin and the longest traces; S and gpw are close to bf16.
- **Examples (greedy)**:
  - Win for gpw, loss for F: item 351 (algebra L4, gold −3/10). gpw answered −3/10 in 4,115 tokens (margin 10.75, repeat 0.17). F hit the 8,192 cap with an open think (margin 9.38, repeat 0.32).
  - Win for gpw, loss for F: item 839 (algebra L2, gold 8). gpw answered 8 in 1,703 tokens (margin 8.50). F hit the cap at 8,192 tokens (margin 7.88, repeat 0.45).
  - F wins over gpw: none. F − gpw has 0 items where F alone is correct (sampled: also 0).
- More per-item outputs: results/outputs.jsonl (tail text, signals, traces file pointers).

## Calls
- 2026-12-09 exec_1:
  - Read the prereg, C-0157 and the scout K1 text, plus E-0067's report and code.
  - Downloaded MATH train.
  - Wrote the code, ran item 1, the sanity tests, the smoke and the known-answer contrast.
  - Launched the 3 dev chains.
  - Files changed (all inside experiments/E-0074/):
    - report.md, jobs.jsonl;
    - code/*;
    - results/{tau.json, tau_rank.log, plans/*, dev_ids.json, logs/*, smoke/*}.
  - Outside the project: the dataset cache /SSD/huggingface/datasets/EleutherAI___hendrycks_math (9.5 MB) and hub/datasets--EleutherAI--hendrycks_math (176 KB).
  - prereg.md and prereg.lock were not touched.

- 2026-12-09 exec_2: ran `bash code/finalize.sh` (rc 0, no GPU use, 0 GPU-h), read table.md / metrics.json / outputs.jsonl, filled this report. Files changed: report.md, results/{analysis.log, score.out, table.md, metrics.json, per_unit.jsonl, outputs.jsonl, finalize.done}, verdict.json.

## Cleanup
- Deleted: nothing needed deleting. No scratch files were made, and no `__pycache__` (PYTHONDONTWRITEBYTECODE=1). The smoke jobs all ended.
- Left on purpose:
  - results/smoke/* (4.3 MB; cited by smoke.md and the audit);
  - the MATH train cache at /SSD/huggingface/datasets/EleutherAI___hendrycks_math (9.5 MB; used by the running chains through mathitems.load, and needed by any C-0157 follow-up);
  - results/plans/*.pt (U / F / S plans, used by the running chains).
- Running: chains g1, g6 and g7 (pids 379945, 380026, 380107).

- exec_2: nothing deleted. All three chains ended, no processes of this experiment remain. Kept results/raw (traces .npz) as the source of outputs.jsonl; results/plans/*.pt and the MATH cache are kept for a C-0157 follow-up.
