status: done           # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0089

Phase A is done (fp16 and W4+KV2, 200/200 items each). Phase B has 4 arms running: w4kv4, w4kv3, knap_lo, grid_lo.
The other registered cells could not be built in this call. They are listed under "Problems" with what each one needs.

**How to continue:**
1. When every `E-0089-B-g*` job has an `"event": "end", "status": "done"` line in jobs.jsonl, run
   `bash experiments/E-0089/code/finalize.sh`. It writes results/{per_unit,outputs}.jsonl, tables.md, examples.md,
   metrics.json and finalize.done.
2. Then run `python scripts/score.py experiments/E-0089 --out experiments/E-0089/verdict.json`.
3. The missing cells need PI decisions first (Problems 1-4).

## Milestones
- [x] code written: `code/` = E-0085's engine85.py, tasks85.py, finalize85.py, known_answer.py (unchanged copies), plus the
  new files env.sh, job.sh, prep89.py, run89.py, budgets89.py, picks89.py, enum89.py, arms89.py, finalize89.py,
  known_answer89.py, launch_a.sh, launch.sh, finalize.sh.
- [x] sanity test: the engine is E-0085's engine85.py, byte-identical; its sanity against stored E-0062 outputs is in
  E-0085/results/smoke. Known-answer checks pass:
  - paired diff of [0,1,0,0] vs [1,1,0,1]: expected -0.5, 0 wins, 2 losses, sign p 0.5; got exactly that.
  - mathscore failure types: 4/4 as expected.
  - Details in results/smoke/smoke.md.
- [x] smoke: 3 MATH-train items per arm through the production scorer (fp16, w4kv2, w4kv4, w4kv3, knap_lo, grid_lo,
  plus u_mid from the pre-lock draft). results/smoke/per_unit.jsonl and metrics.json are written. score.py reports
  `lock_ok: true`, and its only problem is "no predictions block" (the prereg is a measurement with no win/kill rows).
  Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`):
  `2ef749d79e4f955823e97ce09ff0975799d1a989661cdc50fca405c2659ded12`.
- [x] phase A launched and done: E-0089-A-{fp16,w4kv2}-s{0,1} on GPUs 1, 2, 4, 5, rc 0 each, 28-36 min per shard.
- [x] phase B launched (prereg.lock present and matching): E-0089-B-g6 (pid 501805), -g1 (501826), -g2 (501846),
  -g4 (501866), -g5 (501886), host 163f1ef530de. Each GPU 1/2/4/5 job waited inside itself for its phase-A log's EXIT
  line.
  - g6: knap_lo s0, then grid_lo s0
  - g1: w4kv4 s0, then knap_lo s1
  - g2: w4kv4 s1, then grid_lo s1
  - g4: w4kv3 s0
  - g5: w4kv3 s1
  - Every arm-shard has a 2 h timeout.
  - Expected wall time: about 1.5 h on g1, g2 and g6; about 45 min on g4 and g5.
- [ ] done

## Items
200 MATH test problems at levels 3-5, drawn with `random.Random(89089).sample(eligible, 200)`. Eligible = 3,042 items
with a boxed gold whose text is not in MATH-500 and whose index is not in E-0078 (120), E-0085 (100) or E-0087 (40).
- Levels: L3 70, L4 61, L5 69.
- Subjects: algebra 44, intermediate_algebra 35, prealgebra 35, precalculus 23, counting 22, geometry 21, number_theory 20.
- Sampler: thinking mode, Qwen3 sampler (T 0.6, top-k 20, top-p 0.95), cap 16,384. Each item's stream comes from
  `default_rng([89000, idx])` and is shared by all arms.
- Smoke items: MATH train, E-0074 dev_ids[10:13].
- Prompt lengths: max 499 tokens, mean 95 (p rounded up to 512).

## Tier enumeration (prereg "Tiers"; results/picks/enum.json, enum89.log)
Memory is the project formula (payload, not measured peak). The prereg text can be read two ways; I computed both:
- (A) the formula as E-0062 / E-0085 use it: n = 16,384 tokens.
- (B) the prereg's "16K generated + prompt" wording: n = 16,384 + 512.

The tables use reading A, because T_lo = 5.155 GiB is defined by E-0085's picks under A.

| tier | A: GiB | B: GiB |
|---|---|---|
| T_hi = W4+KV4 | 6.3766 | 6.3953 |
| T_mid = W4+KV3 | 6.2371 | 6.2514 |
| T_lo | 5.155 | 5.155 |

Smallest config with each weight width, all W at that width + KV2 (reading A):

| weights | KV2, no pruning | KV2, prune 64 |
|---|---|---|
| W4 | 6.098 | 5.934 |
| W3 | 5.289 | 5.126 |
| W2 | 4.481 | 4.317 |

So W4 cannot fit T_lo under any KV setting.

| tier | arm 1 uniform | 2 knapsack | 3 grid | 4 layer-wise KV | 5 weight-first | 6 progressive | W4+KV2 |
|---|---|---|---|---|---|---|---|
| T_hi | **w4kv4** (slack 0) | not built (P1) | not built (P2) | same as arm 1 (every layer already KV4) | same as arm 1 | A: distinct, s = 15,872, slack 0 / B: same as static W4+KV4 (P4) | fits, slack 285.6 MiB (A) |
| T_mid | **w4kv3** (slack 0) | not built (P1) | not built (P2) | distinct; needs a sensitivity ranking (P3) | same as arm 1 | distinct, s = 12,032 (A) / 12,416 (B); slack 0.6 / 0.9 MiB (P4) | fits, slack 142.8 MiB (A) |
| T_lo | **infeasible** (W3+KV2 = 5.289 > 5.155; the arm's set has no W2 and no pruning) | **knap_lo** = finals idx 7, 5.1550 GiB, slack 0.01 MiB (A) | **grid_lo** = row 344, 5.1533 GiB, slack 1.73 MiB (A) | infeasible (W3+KV2 > tier, no pruning) | infeasible (all-W3 + KV2 > tier) | infeasible (W4 + KV2 = 6.10 GiB) | does not fit |

Reading B changes one thing for T_lo: knap_lo and grid_lo become 9.5 MiB and 10.6 MiB **over** the tier.

Components below the tier's uniform arm (from picks89.log):

| pick | vs | fewer bits than the comparator |
|---|---|---|
| knap_lo | W4+KV2 | MLP: W3 at 72 places, W2 at 35 (gate 17, up 9, down 9). Attention: W3 at 50 places. K pruned in 34 layers (11 at 64). V pruned in 13 layers. KV bits never below 2. |
| grid_lo | W4+KV2 | W2 at 45 linears (gate 15, up 15, down 12, o 2, q 1). W3 at 97. K pruned in 25 layers (14 at 64). V pruned in 11 layers. |

## Phase A results (fp16, W4+KV2; 200 items; interim tables in results/phaseA/)

| arm | memory GiB | acc | cap rate | tokens mean / median | acc, finished in both (n=190) | median margin | mean lp | vs fp16 [95%] w/l, sign p | failure types |
|---|---|---|---|---|---|---|---|---|---|
| fp16 | – | 93.0 | 2.5% | 5936 / 4884 | 95.8 | 10.77 | -0.142 | – | correct 186, wrong 9, cap (think open) 5 |
| W4+KV2 | 6.098 | 89.5 | 3.5% | 6230 / 4762 | 93.2 | 9.00 | -0.158 | -3.5 [-7.0, -0.5] 2/9, p = .065 | correct 179, wrong 14, cap (think open) 6, cap after think 1 |

Accuracy by level and subject:

| arm | L3 | L4 | L5 | algebra | counting | geometry | int. algebra | number theory | prealgebra | precalculus |
|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 92.9 | 93.4 | 92.8 | 100 | 100 | 90 | 83 | 95 | 100 | 78 |
| W4+KV2 | 91.4 | 90.2 | 87.0 | 100 | 95 | 86 | 74 | 100 | 100 | 65 |

Seconds per item (batch 24, wall time per shard ÷ items): fp16 16.6 / 18.3, W4+KV2 19.6 / 21.6. Peak 71 GiB.

## Breakdown and outputs
Phase A (from outputs.jsonl):
- The two arms disagree on 11 items. fp16 wins 9, W4+KV2 wins 2.
- Of the 9 fp16 wins, 4 are W4+KV2 caps with the thinking still open (math|2331, 2976, 4730, 4473). The other 5 are
  wrong answers. 7 of the 9 are intermediate algebra or precalculus.
- The W4+KV2 losses use more tokens. Examples:
  - math|4768 (L3 precalculus): fp16 correct in 4,515 tokens (median margin 10.75). W4+KV2 answered 510/11 against
    gold 110 in 15,887 tokens (margin 8.62, mean lp -0.152).
  - math|1952 (L5 geometry): fp16 correct in 6,985 tokens. W4+KV2 answered 80√2 against gold 40 in 12,637 tokens.
- W4+KV2's 2 wins are fp16 caps: math|3128 (Friday, 9,637 tokens) and math|4553.

A scorer note on "wrong" answers whose final text has more than one `\boxed`: fp16 4 of 9, W4+KV2 5 of 14. Example:
math|2166, gold "-4,-2,-1,1,2,4". Both arms boxed every root separately, and the last-box rule scores only "4". Every
arm is scored the same way. The PI should decide whether this counts as a scoring artifact.

Smoke examples on MATH train (3 items, not results):
- knap_lo and grid_lo both lost smoke|7335 (L4 precalculus) with `no_boxed`. Each wrote `\boxed{(-\frac{3}{7}, \frac{10}{7})`
  with the closing brace missing, although the content was correct. knap_lo: 6,665 tokens, median margin 4.75.
  grid_lo: 13,566 tokens, margin 5.75.
- The pre-lock u_mid draft (W3 + K prune 48 / V prune 64) hit the cap on the same item, looping on
  `\boxed{1} and \boxed{1}` (margin 3.50).
- fp16 and every W4 arm were correct on 3/3.
- Median margin by arm: fp16 10.9, W4 arms 9.4-10.0, 5.155 GiB picks 6.0-6.2.

## Deviations from the prereg
1. **T_lo uses reading A** (n = 16,384, as E-0085). Under the prereg's "16K + prompt" wording, knap_lo and grid_lo are
   ~10 MiB over T_lo. They run because the prereg defines T_lo by them. The PI decides which reading holds (P5).
2. Phase A was launched before the prereg was locked, as the brief instructs. Its arms (fp16, W4+KV2), items and
   sampler did not change in the locked version.
3. The registered cells not run are listed in Problems. None was substituted. The nearest stored knapsack/grid picks
   are listed only as information.

## Problems / what a fix round needs
1. **P1: knapsack at T_hi / T_mid.** The DP-MCKP marginals behind the finals (2611101700_..._finals) are not on this
   machine, and neither /home1 nor the /NAS save tree has them. Only the finals archs.csv exists, at 10 budgets from
   4.548 to 6.368 GiB.
   - Nearest stored picks under each tier (not substituted): T_hi → idx 19 (6.368, slack 105 MiB); T_mid → idx 17
     (6.165, slack 74 MiB).
   - Fix: re-measure the marginals with `search_mckp.py` (the E-0022 / E-0062 objective, J on gov_report), then solve
     at 6.3766 and 6.2371. GPU cost is unknown: roughly 500 W evals plus several hundred KV evals.
2. **P2: grid at T_hi / T_mid.** The hard-cap grid archive (`rescored/Qwen3-8B_seed_grid512_gjsdlogkeep_reg/iter_0.stats`,
   520 rows) is not on this machine. Only rows 344 and 89 have stored archs (E-0023). E-0021's selections.csv names
   rows 387 (6.368) and 239 (6.166), but only by sha256.
   - Fix: find that stats file, or regenerate the grid and its J.
3. **P3: arm 4 at T_mid.** This needs the per-layer K/V sensitivity ranking on the E-0062 calibration set, which is a
   GPU measurement not done here. The prereg does not fix the sensitivity measure. A suggested choice is the
   attention-output error per layer at K/V 2/3/4 bits.
4. **P4: arm 6 (progressive KV).** engine85 has no one-time re-quantization of the cache at s, so this needs an engine
   change and a new smoke. Under reading A, arm 6 is a distinct cell at both T_hi and T_mid.
5. **P5:** choose reading A or B (see Deviations 1).
6. **GPU 7** has been taken by E-0090 (pid 496964, `hybrid90.py --arm kv3`) since about 09:37. My W4+KV3 smoke had
   started there and I stopped it by its exact pid (end line rc 143; re-run on GPU 6 as smoke-w4kv3b). Phase B uses
   GPUs 1, 2, 4, 5 and 6 only.
7. **T_lo has no comparator besides knapsack vs grid:** arms 1, 4, 5 and 6 and W4+KV2 are all infeasible there. The
   prereg's "Use" rule at T_lo therefore reduces to that one comparison.

GPU use so far: phase A about 2.2 GPU-h, smokes about 0.5 GPU-h. Phase B is capped at 16 GPU-h by its timeouts and
expected to need about 6. Total cap is 30.

## Calls
- 2026-12-10 exec_1:
  - Phase A: items drawn, smoked, 4 shards run to completion.
  - Phase B: tier enumeration (two readings), picks for the buildable cells, smoke of every built arm, 5 GPU jobs
    launched (4 arms).
  - Report written.
  - Files changed: all inside experiments/E-0089 (code/*, results/{items,picks,smoke,phaseA,logs}, jobs.jsonl,
    report.md, results/RAW_POINTER.md).
  - Raw rows go to /SSD/actquant_rloop/E-0089/{raw,smoke}. No project code outside E-0089 was changed.
  - Note: the brief's rules text says "E-0086". I read that as a template slip and treated E-0089 (named under
    "This call") as the experiment.

## Cleanup
- Deleted:
  - results/picks/{u_mid,knap_mid,grid_mid}.json (pre-lock picks, superseded by knap_lo / grid_lo; u_mid is not an arm
    under the locked prereg; <1 MB).
  - code/launch_b.sh (superseded by code/launch.sh).
  - The scratch copy for the phase-A interim table (deleted at the end of the call).
- Left on purpose:
  - /SSD/actquant_rloop/E-0089/raw: read by finalize.sh, still being written by phase B.
  - /SSD/actquant_rloop/E-0089/smoke: cited smoke rows, including u_mid_math.jsonl from the pre-lock draft, which is
    cited above.
  - results/phaseA/: interim tables, cited above.

## PI decision (Q-022, 10:00)
Reading A. P1-P4 not built (reported as such, reason in Q-022). Finalize when the B jobs end.
