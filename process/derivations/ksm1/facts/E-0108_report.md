status: ready          # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0108

## Milestones
- [x] code written (code/: run108.py, test108.py, oracle108.py, score108.py, joint108.py, tasks_tmpl.py, env108.sh, job108.sh, x108.sh; vllm98.py /
      gdn98k.py / state98f.py = unchanged snapshot of E-0098 exec_17's runner modules, sha256 equal to E-0098/code and the gs15 e98v_code copy)
- [x] sanity test: codec oracle on the long-prompt path (test108 + oracle108, 2 x ~7.9K-token RULER prompts + 320 forced tokens, arms K2S5 and K): PASS (below)
- [x] smoke: 2 items x 12 cells x 7 arms (168 rows), scored by the official scorer; gold check 24 / 24 items gold = 1, empty = 0
- [x] full run launched: E-0108-prod-{A0R, K, K2, S5, K3S5, K2S5} (gs15 GPUs 1, 2, 4, 5, 6, 7; all RTX PRO 6000 Blackwell)
- [x] RULER production done (7 arms x 12 cells x 50 = 4,200 rows, all rc 0, 0 preempted); joint108 run on MATH (7 arms x 400, complete) + RULER
- [ ] done (PI: per-layer allocation step is conditional, see "## exec_1" -> "Prereg condition for the allocation step")

## Against published work
<!-- PI, at close -->

## Calls
- 2026-12-13 · exec_1 · RULER 8K / 16K / 32K x 7 arms on the vLLM fake-quant runner (oracle test, smoke, production) + joint108 analysis of MATH and RULER · code/*, jobs.jsonl, results/, report.md

## Breakdown and outputs
See "## exec_1".

## Deviations from the prereg
- KV bytes: the prereg formula (bf16 window < 128 tokens, t = 128 floor(L / 128) coded) is used for every table. The runner actually holds
  128-255 tokens in bf16 (t_pack / KIVI residual: t = 128 floor((L - 128) / 128)), i.e. up to 4.2 MB more per sequence at 2-4 bit. joint108
  computes the Pareto front with both; they are reported side by side (identical fronts so far).
- RULER prefill: the whole prompt in one step in every arm (enable_chunked_prefill False, max_num_batched_tokens = max_model_len 33,792), as
  E-0106 run106's batch-1 prefill. Prompt queries attend to bf16 K / V and run the GDN in fp32; codes apply from the end of the prompt.
  With vLLM's default chunked prefill, later prompt chunks would read earlier chunks' coded KV (KV arms) / be rejected (state arms).
- RULER decoding = greedy, max_tokens = item cap, stop on <|im_end|> / eos, as run106 (not the MATH sampler).
- MATH bins: A0's generated length of the same item; "cap" = A0 did not stop within 16,384 (A0 accuracy there is 0 by construction).
- MATH rows = exec_17 production as is, including rows vLLM preempted (recompute: the request is prefilled again over prompt + generated
  tokens, so a codec arm sees those tokens once at full precision). Preempted rows: A0 113, R 0, K 2, K2 44, S5 23, K3S5 13, K2S5 65 (of 400).
  The preempted items are the long, hard ones (K3S5 0.26 on K2S5's 65 preempted items vs 0.73 on the rest). Preemption can only help a
  codec arm, so K2S5's deficit is not caused by it; magnitudes on the long bins carry this caveat.

## Problems / what a fix round needs
- RULER-hard at 8K-32K barely separates the arms: every arm is within 0.011 of A0 in every bin; all 7 arms give the same qa2 score; mk3 / vt
  are 1.00 everywhere. Only cwe at 32K moves (K2 / K2S5 0.95 vs 0.99-1.00). The RULER fronts and "best cell per budget" are differences of
  0.000-0.011 with bootstrap intervals spanning 0. They are byte orderings, not accuracy orderings. A long-input lever test needs harder cells
  (64K items, HELMET / LongBench v2; E-0106 built them) or more items.
- Not compared with E-0106's packed-engine RULER: E-0106 production was never launched, so there is no packed reference. A0 here is the
  first A0 RULER measurement on these items.

## Cleanup
- deleted: interim joint108 outputs on 6 arms (analysis/*_math6.*, *_6.*; superseded by the 7-arm runs), gs15 and local.
- left: gs15 /SSD/actquant_rloop/E-0108/oracle/dump_*.pt (oracle dumps, ~0.3 GB; not pulled; delete at close), triton / vllm caches under
  /SSD/actquant_rloop/E-0108 (reusable for the allocation step). Pulled to results/gs15/ (5.4 MB): prod / smoke rows (with gen_ids), scores,
  logs, analysis, oracle108.jsonl, gs15 jobs.jsonl.

## exec_1
status (exec_1): **ready**. RULER 8K / 16K / 32K x 7 arms is complete on the vLLM fake-quant runner, which passed the codec oracle on long prompts.
joint108 ran on the complete MATH (7 arms x 400) and RULER (7 x 600) rows.

### Headline
- **MATH: the best cell changes with length.** On the prereg-bytes Pareto front, K3S5 (KV 3 bit + GGA+PW state) is the cheapest good cell below
  8K. At 8-16K, K3S5 falls to 0.658 and the front climbs through K (0.753) and R (0.849) to A0 (0.918). The paired gaps on the front:
  K3S5 -> K +0.096 [-0.014, +0.205], K -> R +0.096 [+0.041, +0.164]. K2S5 is the cheapest cell but collapses with length (0.92 / 0.74 / 0.36):
  K3S5 - K2S5 = +0.200 [+0.110, +0.290] at 4-8K and +0.301 [+0.178, +0.438] at 8-16K. Below 4K, nothing short of A0 beats K3S5
  (A0 - K3S5 +0.039 [+0.010, +0.078]).
- **RULER-hard 8K-32K does not discriminate.** Every arm is within 0.011 of A0 in every bin; the fronts are byte orderings. K2-based cells
  lose 0.04-0.05 on cwe at 32K only. The memory side does change with length: at 16K / 32K the 4-bit-KV S5 costs more than K2 because KV dominates.
- **Prereg condition for the allocation step:** "two cells on the front differ by lever (KV vs state) at the same length". On MATH 8-16K the
  front K3S5 < K < R < A0 has a state-lever neighbour pair (K3S5 -> K, same KV bits; +0.096, CI includes 0) and a KV-lever pair (K -> R,
  +0.096, CI excludes 0). At 4-8K, K3S5 -> K is the state lever (+0.020 [-0.030, +0.080]). Read literally, the condition holds on MATH (KV and
  state levers both appear on the front at the same length). Whether the state-lever gap needs to be significant first is the PI's call. The
  allocation step was NOT started in this call.

### Codec oracle on the long-prompt path (test108 + oracle108; results/gs15/oracle/oracle108.jsonl)
2 ru_mk3@8k prompts (7,916 / 7,918 tokens, whole prompt in one step) + 320 forced greedy tokens, arms K2S5 and K:
| check | K2S5 | K |
|---|---|---|
| KV stored == e61 fq_masked / fq_asym of the raw rotated group (every 8th group dumped) | 0 / 33.5M values differ | 0 / 33.5M |
| coded group set per layer == t_pack rule (all groups recorded) | 126 = 126 expected (120 prompt + 6 decode), 0 duplicates, 8 layers | same |
| prompt groups coded at the prompt step, no continuation chunk | 120 / 120, chunked calls 0 | same |
| prompt-end state == statecodecs.fit_codes (GDN layers 0 / 11 / 23) | 0 / 3.1M differ, queue empty | - |
| decode state O' codes vs fit_codes (calls 1, 2, 3, 64, 300) | 14 / 864 heads with 1-code differences, max abs 5.5e-4 (ref max 7.0) = exec_17's known non-bitwise reduction order (13 / 1152 there) | - |
| PW queue (p, v) == fp8_vec reference | 0 / 1.77M | - |

### Smoke (results/gs15/smoke; 2 items x 12 cells x 7 arms)
168 rows, 0 preempted, prompt token counts == E-0106 n_in on every row. Official scorer: gold text 1.000 and '' 0.000 on all 24 items.
Per-cell timing: 32K, 2 items, ~3 s.

### RULER production (results/gs15/prod; run ids E-0108-prod-*; ~7.5 min per arm, 32K cell of 50 items ~70 s)
4,200 rows, all 7 arms rc 0, **0 preempted**, n_in == E-0106 on every row. Scorer gold check on all 600 items: gold 1.000, empty 0.000.
Hit cap: 141 rows (cwe / qa2 mostly; the same official caps in every arm). Generated tokens identical to A0's (whole sequence) in
R 168 / 200 per bin on average, K 157, S5 163, K3S5 155, K2 142, K2S5 141. So the codecs act, and RULER's scorer absorbs most of the changes
(rows whose score differs from A0: R 3, K 6, K2 19, S5 1, K3S5 5, K2S5 19 of 600).

### RULER (mk3, vt, cwe, qa2; bins = input length)

| bin | n (paired) | A0 | R | K | K2 | S5 | K3S5 | K2S5 |
|---|---|---|---|---|---|---|---|---|
| 8K | 200 | 0.928 / 304.4 MB | 0.930 / 119.5 MB | 0.930 / 103.8 MB | 0.929 / 88.1 MB | 0.929 / 78.3 MB | 0.930 / 62.6 MB | 0.929 / 46.8 MB |
| 16K | 200 | 0.905 / 569.0 MB | 0.905 / 189.4 MB | 0.903 / 157.1 MB | 0.899 / 124.8 MB | 0.905 / 148.2 MB | 0.903 / 115.9 MB | 0.902 / 83.6 MB |
| 32K | 200 | 0.908 / 1096.0 MB | 0.908 / 329.3 MB | 0.909 / 264.1 MB | 0.898 / 198.8 MB | 0.908 / 288.1 MB | 0.909 / 222.8 MB | 0.898 / 157.6 MB |

accuracy / mean MB per sequence (prereg bytes) over the paired items of the bin. Own-n accuracy (each arm all its rows in the bin):

| bin | A0 | R | K | K2 | S5 | K3S5 | K2S5 |
|---|---|---|---|---|---|---|---|
| 8K | 0.928 (n 200) | 0.930 (n 200) | 0.930 (n 200) | 0.929 (n 200) | 0.929 (n 200) | 0.930 (n 200) | 0.929 (n 200) |
| 16K | 0.905 (n 200) | 0.905 (n 200) | 0.903 (n 200) | 0.899 (n 200) | 0.905 (n 200) | 0.903 (n 200) | 0.901 (n 200) |
| 32K | 0.908 (n 200) | 0.908 (n 200) | 0.909 (n 200) | 0.898 (n 200) | 0.908 (n 200) | 0.909 (n 200) | 0.898 (n 200) |

| bin | Pareto front (prereg bytes, low -> high MB) | front with runner-held bytes | adjacent pairs on the front: acc(hi) - acc(lo) [95% paired bootstrap] |
|---|---|---|---|
| 8K | K2S5 < K3S5 | K2S5 < K3S5 | K3S5 - K2S5: +0.001 [+0.000, +0.002] (n 200) |
| 16K | K2S5 < K3S5 < S5 | K2S5 < K3S5 < S5 | K3S5 - K2S5: +0.002 [-0.001, +0.004] (n 200); S5 - K3S5: +0.002 [+0.000, +0.005] (n 200) |
| 32K | K2S5 < K2 < K3S5 < K | K2S5 < K2 < K3S5 < K | K2 - K2S5: +0.001 [-0.002, +0.003] (n 200); K3S5 - K2: +0.011 [-0.007, +0.029] (n 200); K - K3S5: +0.000 [+0.000, +0.001] (n 200) |

best cell (highest paired accuracy with mean MB <= budget):

| budget MB | 8K | 16K | 32K | changes with length? |
|---|---|---|---|---|
| 50 | K2S5 | - | - | no |
| 60 | K2S5 | - | - | no |
| 70 | K3S5 | - | - | no |
| 80 | K3S5 | - | - | no |
| 100 | K3S5 | K2S5 | - | yes |
| 125 | K3S5 | K3S5 | - | no |
| 150 | K3S5 | S5 | - | yes |
| 200 | K3S5 | S5 | K2 | yes |
| 250 | K3S5 | S5 | K3S5 | yes |
| 300 | K3S5 | S5 | K | yes |
| 400 | K3S5 | S5 | K | yes |
| 500 | K3S5 | S5 | K | yes |
| 750 | K3S5 | S5 | K | yes |
| 1000 | K3S5 | S5 | K | yes |
| 1500 | K3S5 | S5 | K | yes |


RULER per task (own n):

| task @ bin | A0 | R | K | K2 | S5 | K3S5 | K2S5 |
|---|---|---|---|---|---|---|---|
| ru_cwe @ 8K | 0.99 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) |
| ru_cwe @ 16K | 1.00 (50) | 1.00 (50) | 0.99 (50) | 0.98 (50) | 1.00 (50) | 0.99 (50) | 0.99 (50) |
| ru_cwe @ 32K | 0.99 (50) | 0.99 (50) | 1.00 (50) | 0.95 (50) | 0.99 (50) | 1.00 (50) | 0.95 (50) |
| ru_mk3 @ 8K | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) |
| ru_mk3 @ 16K | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) |
| ru_mk3 @ 32K | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) |
| ru_qa2 @ 8K | 0.72 (50) | 0.72 (50) | 0.72 (50) | 0.72 (50) | 0.72 (50) | 0.72 (50) | 0.72 (50) |
| ru_qa2 @ 16K | 0.62 (50) | 0.62 (50) | 0.62 (50) | 0.62 (50) | 0.62 (50) | 0.62 (50) | 0.62 (50) |
| ru_qa2 @ 32K | 0.64 (50) | 0.64 (50) | 0.64 (50) | 0.64 (50) | 0.64 (50) | 0.64 (50) | 0.64 (50) |
| ru_vt @ 8K | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) |
| ru_vt @ 16K | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) |
| ru_vt @ 32K | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) | 1.00 (50) |

Figure: results/gs15/analysis/fig_ruler_ruler7.png

### MATH (short200 + e90, cap 16,384; bins by A0 generated length)

| bin | n (paired) | A0 | R | K | K2 | S5 | K3S5 | K2S5 |
|---|---|---|---|---|---|---|---|---|
| <4K | 102 | 1.000 / 127.1 MB | 0.931 / 91.7 MB | 0.912 / 83.0 MB | 0.941 / 76.5 MB | 0.961 / 44.1 MB | 0.961 / 34.5 MB | 0.922 / 32.8 MB |
| 4-8K | 100 | 0.980 / 246.1 MB | 0.890 / 110.9 MB | 0.960 / 97.3 MB | 0.850 / 89.0 MB | 0.880 / 70.5 MB | 0.940 / 52.0 MB | 0.740 / 49.0 MB |
| 8-16K | 73 | 0.918 / 414.1 MB | 0.849 / 140.1 MB | 0.753 / 120.2 MB | 0.534 / 110.2 MB | 0.630 / 110.9 MB | 0.658 / 82.8 MB | 0.356 / 71.8 MB |
| cap | 125 | 0.000 / 591.6 MB | 0.216 / 180.1 MB | 0.192 / 152.2 MB | 0.088 / 124.2 MB | 0.168 / 138.5 MB | 0.168 / 110.3 MB | 0.152 / 79.5 MB |

accuracy / mean MB per sequence (prereg bytes) over the paired items of the bin. Own-n accuracy (each arm all its rows in the bin):

| bin | A0 | R | K | K2 | S5 | K3S5 | K2S5 |
|---|---|---|---|---|---|---|---|
| <4K | 1.000 (n 102) | 0.931 (n 102) | 0.912 (n 102) | 0.941 (n 102) | 0.961 (n 102) | 0.961 (n 102) | 0.922 (n 102) |
| 4-8K | 0.980 (n 100) | 0.890 (n 100) | 0.960 (n 100) | 0.850 (n 100) | 0.880 (n 100) | 0.940 (n 100) | 0.740 (n 100) |
| 8-16K | 0.918 (n 73) | 0.849 (n 73) | 0.753 (n 73) | 0.534 (n 73) | 0.630 (n 73) | 0.658 (n 73) | 0.356 (n 73) |
| cap | 0.000 (n 125) | 0.216 (n 125) | 0.192 (n 125) | 0.088 (n 125) | 0.168 (n 125) | 0.168 (n 125) | 0.152 (n 125) |

| bin | Pareto front (prereg bytes, low -> high MB) | front with runner-held bytes | adjacent pairs on the front: acc(hi) - acc(lo) [95% paired bootstrap] |
|---|---|---|---|
| <4K | K2S5 < K3S5 < A0 | K2S5 < K3S5 < A0 | K3S5 - K2S5: +0.039 [-0.010, +0.098] (n 102); A0 - K3S5: +0.039 [+0.010, +0.078] (n 102) |
| 4-8K | K2S5 < K3S5 < K < A0 | K2S5 < K3S5 < K < A0 | K3S5 - K2S5: +0.200 [+0.110, +0.290] (n 100); K - K3S5: +0.020 [-0.030, +0.080] (n 100); A0 - K: +0.020 [+0.000, +0.050] (n 100) |
| 8-16K | K2S5 < K3S5 < K < R < A0 | K2S5 < K3S5 < K < R < A0 | K3S5 - K2S5: +0.301 [+0.178, +0.438] (n 73); K - K3S5: +0.096 [-0.014, +0.205] (n 73); R - K: +0.096 [+0.041, +0.164] (n 73); A0 - R: +0.068 [-0.014, +0.151] (n 73) |
| cap | K2S5 < K3S5 < K < R | K2S5 < K3S5 < K < R | K3S5 - K2S5: +0.016 [-0.040, +0.072] (n 125); K - K3S5: +0.024 [-0.048, +0.096] (n 125); R - K: +0.024 [-0.040, +0.088] (n 125) |

best cell (highest paired accuracy with mean MB <= budget):

| budget MB | <4K | 4-8K | 8-16K | cap | changes with length? |
|---|---|---|---|---|---|
| 40 | K3S5 | - | - | - | no |
| 50 | K3S5 | K2S5 | - | - | yes |
| 60 | K3S5 | K3S5 | - | - | no |
| 70 | K3S5 | K3S5 | - | - | no |
| 80 | K3S5 | K3S5 | K2S5 | K2S5 | yes |
| 100 | K3S5 | K | K3S5 | K2S5 | yes |
| 125 | K3S5 | K | K | K3S5 | yes |
| 150 | A0 | K | R | K3S5 | yes |
| 200 | A0 | K | R | R | yes |
| 250 | A0 | A0 | R | R | yes |
| 300 | A0 | A0 | R | R | yes |
| 400 | A0 | A0 | R | R | yes |
| 500 | A0 | A0 | A0 | R | yes |
| 750 | A0 | A0 | A0 | R | yes |
| 1000 | A0 | A0 | A0 | R | yes |
| 1500 | A0 | A0 | A0 | R | yes |

rows per arm: A0 400, R 400, K 400, K2 400, S5 400, K3S5 400, K2S5 400

Figure: results/gs15/analysis/fig_math_math7.png (one line per bin = its Pareto front; points = all cells)

### MATH notes
- Rows: E-0098 exec_17 production (gs15 /SSD/actquant_rloop/E-0098/x17/prod, short200 + e90, cap 16,384). Scored with finalize87.score(row,
  16384, tok); per-arm, per-set accuracies equal exec_17's score98v.json (A0 0.800 / 0.535, S5 0.780 / 0.485, K3S5 0.800 / 0.505).
  Scores cached in results/gs15/analysis/math_scores.jsonl.
- Mean MB per sequence uses each arm's own generated length (L = prompt + min(generated, 16,384)): arms that loop to the cap pay more bytes.
  KV-only arms also carry the 50.3 MB fp32 state, so K2 (KV 2 bit, 110.2 MB at 8-16K) costs more than K3S5 (KV 3 bit + 9.1 MB state, 82.8 MB).
- Runner-held bytes give the same fronts in every bin (MATH and RULER).

### Commands (reproduce)
- `bash code/x108.sh push`; oracle: `x108.sh run <id> <gpu> 'python $E108C/test108.py --arm K2S5 --out $X108/oracle'` then
  `x108.sh cpu 'python .../oracle108.py <dump>'`
- RULER: `x108.sh run E-0108-prod-<arm> <gpu> 'python $E108C/run108.py --arm <arm> --out $X108/prod'`; scoring:
  `x108.sh cpu 'python .../score108.py $X108/prod --gold'`
- analysis: `x108.sh cpu 'python .../joint108.py --math /SSD/actquant_rloop/E-0098/x17/prod --out $X108/analysis --tag _math7'` and
  `... --ruler $X108/prod --tag _ruler7` (arms default = all 7).
- code hash (code/, sha256 of sorted file hashes): 1426740288b13961

## exec_2 — HELMET 16K / 32K on the vLLM fake-quant runner (7 arms, GPU 0 of gs15)

Status: **production chain running, not finished** (run id `E-0108-he-chain`, gs15:aqrl_main, GPU 0 only, one detached loop: 16K cells for A0 R K K2 S5 K3S5 K2S5, then 32K).
Started 12-13 02:27 KST (epoch 1797096469). A0 16K took 8.6 min (11 tasks, 1,015 items); 32K is about 2x longer, so about 27 min per arm
-> **expected end about 05:40 KST (12-13)**, i.e. about 3.2 h from launch (the fake-codec arms may run slower; `joint108.py --chainlog` recomputes it).
Log: gs15 /SSD/actquant_rloop/E-0108/logs/E-0108-he-chain.log (ARM / ARMDONE lines with epoch times), rows: /SSD/actquant_rloop/E-0108/he_prod/<cell>/<arm>.jsonl,
per-cell timing: he_prod/<cell>/timing_<arm>.jsonl. jobs.jsonl has launch / submitted lines for `E-0108-he-smoke` (done, rc 0) and `E-0108-he-chain`; the end line is written by the job on gs15 and copied by `x108.sh pull`.

### What changed (code/, RULER behaviour unchanged)
- `run108.py --bench helmet --lens 16k,32k`: cells he_{nq, triviaqa, hotpotqa, popqa, msmarco, trec_coarse, trec_fine, banking77, clinic150, infbench_qa, infbench_mc}@{16k,32k}
  (E-0106 items: 100 per cell; MS MARCO 39 at 16K, InfBench-MC 76 at 16K). Prompt = the item's `prompt` (no chat template, as E-0106 run106), greedy, item cap.
  Newline stop (rag / icl / rerank): vLLM allows <= 128 `stop_token_ids` and there are 201 newline tokens, so the run decodes to the item cap and the row is cut after the first
  newline token (greedy, so the same prefix as run106's stop; the scorer also takes the first line for these groups). `n_gen` / `hit_cap` are counted on the cut row.
- gs15's copy of the E-0106 items lacks he_infbench_{qa,mc}@16k (the directory is not writable from the host account): copied to /SSD/actquant_rloop/E-0108/items_extra, run108 / score108 fall back to it.
- `score108.py`: scores he_* rows with E-0106 common106.score (HELMET official metric). `joint108.py --helmet <dir> [--chainlog <log>]`: bins 16K / 32K, pooled (all items weight 1; mixed metrics)
  and pooled without the small-n tasks, per-task table with MS MARCO and InfBench-MC marked `*` (small n), per-arm wall time and expected end.

### Smoke (2 items per cell x A0, K2S5; both lengths; 44 items per arm)
- Both arms ran all 22 cells, 0 preempted, n_in equals E-0106's n_in on every row. Scorer gold check on the 44 items: gold scores 1.000 (min 1), empty text scores 0.000 (max 0).
- The two arms agree cell by cell except MS MARCO (0.27 / 0.17 and 0.20 / 0.00 at n 2: noise at this n).

### Interim (A0 only, 16K, from he_prod): accuracy per task (not saturated, unlike RULER-hard)
banking77 0.50, clinic150 0.42, hotpotqa 0.57, infbench_mc 0.45 (n 76), infbench_qa 0.28 (rougeL), msmarco 0.63 (n 39, NDCG@10), nq 0.61, popqa 0.57, trec_coarse 0.74, trec_fine 0.55, triviaqa 0.83.
62 of 1,015 rows hit the cap. No arm comparison exists yet; nothing is concluded.

### Next (not done in this call)
After the chain ends: `bash code/x108.sh cpu 'python /SSD/actquant_rloop/work/e108_code/code/score108.py /SSD/actquant_rloop/E-0108/he_prod --gold'` then
`... joint108.py --helmet /SSD/actquant_rloop/E-0108/he_prod --out /SSD/actquant_rloop/E-0108/analysis --tag _he7 --chainlog /SSD/actquant_rloop/E-0108/logs/E-0108-he-chain.log`, then `x108.sh pull`.
Interim output (A0 only): gs15 /SSD/actquant_rloop/E-0108/analysis/joint108_he_interim.md.

## exec_3 (ZebraLogic, vLLM fake quant, 7 arms, one GPU) — production chain still running
- New files (nothing existing changed): code/run108z.py (zebra.json, 100 puzzles; chat template with thinking on; T 1 / top-p .95 / top-k 20, seed 64000 + idx;
  cap 16,384 instead of the item's 32,768; one llm.generate per arm, 32 seqs), code/score108z.py (tasks99.zebra_score on the text after `</think>`:
  value, cell_acc, parsed, hit_cap, n_gen), joint108.py `--zebra <dir>` (bins by A0 generated length and by puzzle size r*c; cell_acc is the score; Pareto front,
  best cell per budget, paired bootstrap for front neighbours; also whole-puzzle value / parsed / hit-cap table).
- Smoke (E-0108-zb-smoke, GPU 5, 2 puzzles x A0 and K2S5, cap 2,048): both arms ran, all 4 rows hit the cap and score 0 (parsed False). Scorer check on all 100 items:
  gold table = 1.000 (value and cell_acc), empty text = 0.000.
- Production: run id **E-0108-zb-prod**, gs15 GPU 6 (GPUs 1/2/4/5/6/7 were all > 1 GiB at start; 6 was the first free one; first two launch attempts hit "GPU has a process"
  races and were rolled back out of jobs.jsonl). Arm order A0 R K K2 S5 K3S5 K2S5; rows gs15 /SSD/actquant_rloop/E-0108/zebra_prod/zebra/<arm>.jsonl, log
  /SSD/actquant_rloop/E-0108/logs/E-0108-zb-prod.log, end line in gs15 /SSD/actquant_rloop/E-0108/jobs.jsonl.
- Wall so far: A0 725 s generate (100 items, 1.31 M generated tokens, 0 preempted), started 02:32. Smoke showed K2S5 ~1.5x A0 per token, so I expect ~15-20 min per
  fake-quant arm and the chain to end about 04:45-05:15 KST (not measured; check the log for `[run108z] <arm>:` lines, each gives sec).
- First result (A0 only, E-0108 analysis/joint108_zebra_partial.*): cell_acc 0.619, whole puzzle 0.600, parsed 0.62, 38 / 100 hit the cap. By puzzle size (r*c): 13-20 cells
  0.961 (n 28), 21-25 0.771 (35), >= 26 0.216 (37). Bins by A0 length: 4-8K n 8, 8-16K n 54, cap n 38; no puzzle < 4K.
  Caveat: the "cap" bin is defined by A0 failing to stop, so A0 is 0.000 there by construction and the other arms' value in that bin is not comparable to A0's; the size bins have no such selection.
- Not done: the other 6 arms, and so the Pareto fronts / bootstraps / budget table (the joint108 code ran only on A0, so those parts are untested with several arms; the MATH/RULER paths share the same `analyse`).
- To finish: `bash code/x108.sh cpu 'python $E108C/score108z.py $X108/zebra_prod && python $E108C/joint108.py --zebra $X108/zebra_prod --out $X108/analysis --tag _zebra'`
  (cpu uses a plain tf5 env: give the full path /SSD/actquant_rloop/work/e108_code/code/ since E108C is not set there), then `x108.sh pull`.

## exec_5 (HELMET 64K, 7 arms; 128K deferred by the user)
- Items: E-0106 builder, CPU job E-0108-he64k128k-items2 (Slurm 1765813); all 11 `he_*@64k.json` built, same ids as 32K (n 100; MS MARCO 39; InfBench MC 76), 0 truncated, in_med 53-59K tokens, in_max <= 63.6K. Copied to gs15 `/SSD/actquant_rloop/E-0108/items_extra/` (the container does not see the E-0106 results tree). 128K files are not used.
- run108 needed no change: max_model_len 64512 (whole-prompt prefill, `enable_chunked_prefill False`, util 0.85) fits at 64K.
- Smoke (2 items x 11 cells, A0 and K2S5, `he_smoke64`): 73 s / 94 s, 0 preempted; score108 `--gold`: gold items score 1.000 (22 items), empty 0.000. Smoke accuracies are n = 2, not results.
- Production (`code/drive64.sh`, rows gs15 `/SSD/actquant_rloop/E-0108/he_prod/<cell>/<arm>.jsonl`, logs gs15 `/SSD/actquant_rloop/E-0108/logs/E-0108-he64-*.log`, end lines in gs15 jobs.jsonl -> `x108.sh pull`):
  - Running at hand-over: he64-K (GPU 2), he64-K2 (GPU 4), he64-S5-b (GPU 6), he64-K3S5 (GPU 5). The driver (log `results/drive64c.log`) still has to launch K2S5, then A0-b, R-b as GPUs free up (240 s sleep after each launch, GPU checked free twice 20 s apart).
  - Failures, all OOM at load from GPU races, none a 64K memory problem: he64-A0 (GPU 0) and he64-R (GPU 1): E-0098 x22 jobs (run98u) were launched onto the same GPUs in the same minute; he64-S5 (GPU 4): my driver launched it 2 min after K2 while K2 had not yet allocated. Relaunched as -b / S5-b; the driver now sleeps 240 s.
- Cost (K, K2 first cells): 332-343 s per 100-item RAG cell (~17K prompt tok/s, 5.6M prompt tokens), 0 preempted. Projection: ~11 cells -> ~55 min per fake-quant arm, ~1.3-1.5x for S5-type arms (smoke ratio K2S5/A0 = 1.3), A0 faster: ~7-8 GPU-h in all for the 7 arms (not measured end to end), wall ~1 h from the last launch if GPUs are free; the arms still queued (K2S5, A0, R) may start 1-2 h late if E-0098 holds GPUs.
- Not done: scoring and joint108 (need the rows). Once all 7 arms end: `x108.sh pull`, then `bash code/x108.sh cpu 'python /SSD/actquant_rloop/work/e108_code/code/score108.py $X108/he_prod && python /SSD/actquant_rloop/work/e108_code/code/joint108.py --helmet $X108/he_prod --out $X108/analysis --tag _helmet'` (joint108 bins 16K / 32K / 64K; check its --helmet signature, untested at 3 bins).
