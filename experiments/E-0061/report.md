status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0061
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

**Done (exec_6, 2026-12-09).** All registered jobs ended (gsm-a-r2, gsm-b-r2, mkniah-r3, lookup-ppl-r2 lookup rows, ppl-r3, quant w4/w3/w2-r2); `bash code/finalize.sh` ran, results/finalize.done present (run ids listed there), per_unit.jsonl / metrics.json / tables.md / outputs.jsonl / bytes.json written, score.py -> verdict.json (not opened; engineering prereg). Full tables: results/tables.md (accuracy/PPL with paired CI, failure types, depth deciles, bytes, Pareto fronts); only the readings below are added.

## Milestones
- [x] code written (code/: awqgptq61.py, e61.py, common59.py (copy), run61.py, gsm61.py, ppl61.py, sanity61.py,
      finalize61.py, launch_one.sh, launch.sh, finalize.sh, env61.sh)
- [x] step 1 weights: AWQ + GPTQ W4 / W3 / W2 g128 on all 186 decoder linears of Qwen3.5-2B incl. GDN in_proj_qkv / z / b /
      a / out_proj (adapter needed, see Deviations): saved, results/qweights/
- [x] sanity test: BF16 reproduction of E-0059 passes (MK-NIAH 1.00 = 1.00, lookup 0.99 = 0.99); unit checks pass; GSM8K
      S8EF vs E-0054 0.290 pending (it is grid cell w16_kv16_s8ef, run first in E-0061-gsm-a; finalize reports it)
- [x] smoke through the production scorer (2 items/task in w16_kv16_bf16, w4_kv4_s8ef, w2_kv2_s8ef; per_unit.jsonl written; score.py runs)
- [x] r1 full run launched (exec_2), stopped by the PI for r2 (end lines "abandoned"); partial outputs -> results/discarded_r1/
- [x] r2 weights: AWQ + GPTQ W4 / W3 / W2 g128 on 150 linears (gates BF16): jobs E-0061-quant-w{4,3,2}-r2, rc 0
- [x] r2 smoke (2 items x 4 tasks x 3 cells) through the production scorer: results/smoke/smoke.md
- [x] r2 full run launched (run ids above)
- [ ] done (results/per_unit.jsonl complete; `python scripts/score.py` output saved as verdict.json)

## Step 1 (r2): quantized weights, gates BF16 (results/qweights/w{4,3,2}_meta.json; files /SSD/actquant_rloop/E-0061/qweights/w{4,3,2}.safetensors, 2.74 GB each)
- Same quantizer, calibration and settings as r1 (below), with GDN in_proj_a / in_proj_b excluded (code/awqgptq61.py
  KEEP_BF16): no Hessian, no AWQ scale, no GPTQ; the sequential GPTQ of every later layer runs on outputs of layers whose
  gates are BF16. AWQ group on GDN layers: input_layernorm -> {in_proj_qkv, in_proj_z} (inspected module linear_attn with
  the BF16 gates inside). 150 quantized linears per width (r1: 186). Jobs E-0061-quant-w{4,3,2}-r2, rc 0; time W4 320 s,
  W3 159 s, W2 320 s (W4 and W2 shared GPU 2). RTN reference sets also keep the gates BF16 (code/e61.py KEEP_BF16).
- Resident bytes count the gates as BF16: decoder-linear params 1,371,537,408 (r1 1,372,717,056); the 1,179,648 gate params
  (18 GDN layers x 2 x 16 heads x 2048) moved to the BF16 remainder. W4 linear bytes change by ~2 MB (of 1.75 GB).
- **Reconstruction error with vs without the gates quantized** (code/compare_r1r2.py -> results/qweights/r1_vs_r2.md/.json;
  per-linear tr(ΔW H ΔWᵀ)/tr(W H Wᵀ) on each run's own calibration inputs, mean over layers; r1 = gates W-bit, r2 = gates BF16):
  | type | W4 r1 / r2 | W3 r1 / r2 | W2 r1 / r2 |
  |---|---|---|---|
  | GDN in_proj_a | 0.00149 / BF16 | 0.00717 / BF16 | 0.0527 / BF16 |
  | GDN in_proj_b | 0.00168 / BF16 | 0.00779 / BF16 | 0.0403 / BF16 |
  | GDN in_proj_qkv | 0.00169 / 0.00170 | 0.00813 / 0.00819 | 0.0551 / 0.0555 |
  | GDN in_proj_z | 0.00111 / 0.00112 | 0.00534 / 0.00539 | 0.0342 / 0.0342 |
  | GDN out_proj | 0.00715 / 0.00716 | 0.0315 / 0.0314 | 0.136 / 0.136 |
  | attn q / k / v | 0.00096 / 0.00403 / 0.00419 vs 0.00096 / 0.00404 / 0.00419 | 0.00479 / 0.0189 / 0.0187 vs 0.00473 / 0.0188 / 0.0187 | 0.0371 / 0.109 / 0.106 vs 0.0384 / 0.111 / 0.106 |
  | attn o_proj | 0.00694 / 0.00693 | 0.0320 / 0.0320 | 0.144 / 0.143 |
  | mlp gate / up / down | 0.00206 / 0.00503 / 0.00599 vs 0.00206 / 0.00504 / 0.00599 | 0.00985 / 0.0238 / 0.0274 vs 0.00985 / 0.0237 / 0.0273 | 0.0682 / 0.143 / 0.128 vs 0.0674 / 0.142 / 0.127 |
  Block-output relative MSE (quantized vs BF16 layer, same inputs), r1 / r2:
  | stat | W4 | W3 | W2 |
  |---|---|---|---|
  | median | 0.00305 / 0.00304 | 0.0149 / 0.0148 | 0.101 / 0.102 |
  | mean | 0.00376 / 0.00376 | 0.0178 / 0.0178 | 0.112 / 0.112 |
  | max (= layer 0, GDN) | 0.0120 / 0.0120 | 0.0551 / 0.0550 | 0.343 / 0.343 |
  | last layer | 0.00237 / 0.00238 | 0.0105 / 0.0106 | 0.0480 / 0.0474 |
  The gate linears' own output errors in r1 were of the same order as in_proj_qkv at every width; removing them changes the
  block-output MSE by < 1% relative at every width (the gates are 16-wide outputs; the block MSE is dominated by the other
  linears). Downstream task effect: smoke PPL W2/KV2 windows 0-1 161.7 / 167.4 (r2) vs 150.6 / 158.0 (r1); W4/KV4
  10.148 / 8.399 vs 10.148 / 8.402 (2 windows only; the full run gives the per-task picture).

## Step 1 (r1, discarded): gates quantized (results/discarded_r1/qweights/w{4,3,2}_meta.json)
- Quantizer: AWQ scale search (search_tf5 auto_scale formula: n_grid 20, s = mean|x|^ratio normalised, RTN fake quant of
  W·s, loss = MSE of the inspected module output; no clipping) followed by GPTQ (search_tf5 quant/gptq.py GPTQ_METHOD +
  Quantizer, asymmetric, group 128, percdamp 0.01, act_order False = project default) on W·diag(s) with H' = diag(1/s) H
  diag(1/s); W_eff = Q·diag(1/s). Sequential over layers (layer i calibrated on the outputs of quantized layers < i).
- Scale groups (only those that fold into a preceding op): input_layernorm -> GDN in_proj_{qkv,z,b,a} (inspect linear_attn)
  or -> q/k/v (inspect self_attn); post_attention_layernorm -> gate/up (inspect mlp); up_proj -> down_proj. GDN out_proj
  and attention o_proj: GPTQ only (no foldable producer: gated per-head norm with weights shared across heads / attention
  output x sigmoid gate).
- Calibration: pileval (mit-han-lab/pile-val-backup validation, shuffle seed 42, AWQ's default corpus), 128 x 2048 =
  262,144 tokens for GPTQ Hessians; the first 32 x 2048 = 65,536 tokens for the scale search (= AWQ's default 128 x 512
  token count). Never verdict items. Time: W4 444 s, W3 175 s, W2 444 s (W4 and W2 shared GPU 2).
- Per-linear relative output error tr(ΔW H ΔWᵀ)/tr(W H Wᵀ) on calibration inputs, mean over layers, AWQ+GPTQ vs RTN at the same bits:
  | type | W4 | W3 | W2 |
  |---|---|---|---|
  | GDN in_proj_qkv | 0.0017 vs 0.0039 | 0.0081 vs 0.0174 | 0.055 vs 0.102 |
  | GDN in_proj_z | 0.0011 vs 0.0024 | 0.0053 vs 0.0112 | 0.034 vs 0.066 |
  | GDN in_proj_b / a | 0.0017 / 0.0015 vs 0.0028 / 0.0032 | 0.0078 / 0.0072 vs 0.0128 / 0.0137 | 0.040 / 0.053 vs 0.073 / 0.104 |
  | GDN out_proj | 0.0071 vs 0.0159 | 0.031 vs 0.068 | 0.136 vs 0.290 |
  | attn q / k / v | 0.0010 / 0.0040 / 0.0042 vs 0.0022 / 0.0089 / 0.0092 | 0.0048 / 0.019 / 0.019 vs 0.010 / 0.038 / 0.036 | 0.037 / 0.109 / 0.106 vs 0.075 / 0.195 / 0.162 |
  | attn o_proj | 0.0069 vs 0.0351 | 0.032 vs 0.154 | 0.144 vs 0.578 |
  | mlp gate / up / down | 0.0021 / 0.0050 / 0.0060 vs 0.0041 / 0.0112 / 0.0109 | 0.0098 / 0.024 / 0.027 vs 0.020 / 0.049 / 0.050 | 0.068 / 0.143 / 0.128 vs 0.133 / 0.242 / 0.247 |
  Block-output relative MSE (quantized vs BF16 layer on the same inputs): largest at layer 0 in every width (W4 0.012,
  W3 0.055, W2 0.343); medians 0.0031 / 0.015 / 0.101.
- Weight-space relative error (Frobenius, all linears): AWQ+GPTQ W3 0.278 vs RTN W3 0.227; RTN W2 0.532 (GPTQ trades weight
  error for output error).

## Sanity and smoke
**r2 (exec_3, current; results/smoke/smoke.md):** smoke 2 items x 4 tasks x 3 cells (w16_kv16_bf16, w4_kv4_s8ef, w2_kv2_s8ef)
on the r2 weights, all steps rc 0. MK-NIAH bf16 2/2, W4/KV4 2/2, W2/KV2 0/2 malformed; lookup bf16 2/2, W4/KV4 2/2, W2/KV2 0/2
malformed; GSM8K 0/2 in all three (5 of 6 at the 4096 cap, 1 wrong_number); PPL bf16 9.749 / 8.080, W4/KV4 10.148 / 8.399,
W2/KV2 161.7 / 167.4. score.py on the smoke: verdict "none", problem "no ```predictions block" (engineering prereg),
lock_ok true (prereg r2 sha 72d8934b...). Known-answer contrast: PPL loss by hand +0.0394 / +2.9197 = finalize +0.039 /
+2.920; MK-NIAH W2/KV2 0/2 vs 2/2 -> -1.000. Code hash 24c5c467f3de1ced46abd0648a9d3029325e364fed100953146dfe7bc9e86abf
(without __pycache__ 77098dfe6564201d...).
Registered sanity is unchanged by r2 (BF16 cell, no quantized weights); results/sanity/ from exec_2.

**r1 (exec_2; results/discarded_r1/smoke/, results/sanity/unit.json):**
- Registered sanity: W16/KV16/BF16 on E-0059's seeds: MK-NIAH 16K 100/100 = 1.00 (E-0059 1.00), lookup 8K 99/100 = 0.99
  (E-0059 0.99; the miss is a wrong_record), tolerance 3 pp: pass. GSM8K S8EF vs 0.290 (Wilson 95% [0.231, 0.357]): pending
  in the full run (cell w16_kv16_s8ef).
- Unit checks (all bit-exact, pass): masked KIVI == fq_asym; Sess61 KIVI == search_tf5 HybridQ.quant_kv with E-0058's
  config at 4/3/2 bits (snapshot and 3 later steps); S8EF state == HybridQuant's Q(S + r) arithmetic (snapshot and 3
  steps, 18 GDN layers, snapshot rel. error 0.0124); BF16 session leaves logits identical.
- Smoke (3 cells x 2 items x 4 tasks): MK-NIAH bf16 2/2, W4/KV4 2/2, W2/KV2 0/2 (malformed: '2005. The sp',
  '100000000000'); lookup bf16 2/2, W4/KV4 2/2, W2/KV2 0/2 (malformed ' a. The valu'); GSM8K 0/2 in all three (5 of 6 at
  the 4096 cap; W2/KV2 output is digit noise); PPL windows 0-1: bf16 9.749 / 8.080, W4/KV4 10.148 / 8.402, W2/KV2 150.6 / 158.0.
- score.py on the smoke: verdict "none", problem "no ```predictions block with rows in prereg.md" (engineering prereg, no
  win / kill rows), lock_ok true.
- Known-answer contrast: synthetic 10/100 flips -> -0.100 [-0.16, -0.05]; smoke PPL loss by hand 2.8551 = finalize +2.855.
- Code hash: cc439855fb5d04406b322430b2c4b44ed4f04798616afb019bc47d4c9e478ef4

## Calls
- 2026-12-09 exec_6 (write-up, no runs): read results/tables.md, outputs.jsonl, bytes.json, r1_vs_r2; wrote the Breakdown section, status done. Changed only experiments/E-0061/report.md.
- 2026-12-09 exec_5 (fix round): E-0061-lookup-ppl-r2 (GPU 5) failed rc 1 (OOM in the WikiText PPL phase; co-tenant gsm-b-r2 held 87.7 GiB). Checked results/full/rows_lookup8k.jsonl: 1900 rows = 100 r2 items (pids s61001-*) x 19 cells, complete, not redone. ppl61.py already skips finished (cell, window) rows (71 of 152 were on disk, from r2), so it needed no change. Launched E-0061-ppl-r3 on GPU 7 (`python code/ppl61.py --cells all --windows 8 --out results/full`; jobs.jsonl launch / submitted / note `supersedes E-0061-lookup-ppl-r2` for the PPL part only; the r2 end line stays failed). r3 ran 09:00-09:03 UTC, rc 0, 81 new windows, rows_ppl.jsonl now 152 = 19 cells x 8 windows. Measured peak of the r3 process: 8.7 GiB (nvidia-smi, sampled every 5 s). code/finalize.sh: the run-id line now lists E-0061-lookup-ppl-r2 (lookup8k rows) and E-0061-ppl-r3 (ppl rows); finalize61.py reads results/full/rows_*.jsonl and needed no change. Files changed: code/launch.sh (comment only), code/finalize.sh, jobs.jsonl, report.md; new results/full/rows_ppl.jsonl, results/logs/E-0061-ppl-r3.log.
- 2026-12-09 exec_4 (fix round): E-0061-mkniah-r2 died by OOM on GPU 2 (co-tenant gsm-a, ~78 GiB peak). run61.py was already resumable on (pid, cell); results/full/rows_mkniah16k.jsonl holds only r2 rows (seed 61101, 57 items x 19 cells = 1083 rows, no duplicates, whole items only). Added to code/run61.py an optional hard cap `E61_MEM_GIB` (set_per_process_memory_fraction) and a per-item `peak_gib` log field; added E-0061-mkniah-r3 to the run ids in code/finalize.sh. Launched E-0061-mkniah-r3 (pid 165544, GPU 7, most free memory: 34 GB used by E-0055 only, E61_MEM_GIB=40), same seed/n/cells; it resumed at item 57 of 100. Measured peak 16.8 GiB allocated. ~35-40 s/item, 43 items left: ETA ~09:05 UTC. Files changed: code/run61.py, code/finalize.sh, results/full/rows_mkniah16k.jsonl (appended by the job), jobs.jsonl, results/logs/E-0061-mkniah-r3.log, report.md. Code hash changed (rev b8bfc3de527ebc23); the r2 smoke covered the earlier code, the change only adds the cap and a log field.
- 2026-12-09 · exec_2 · wrote the AWQ+GPTQ adapter and produced W4/W3/W2 weights (3 jobs), the runners, sanity, smoke,
  finalize; launched the 4 full jobs. Files: experiments/E-0061/{report.md, jobs.jsonl, code/*, results/qweights/*,
  results/sanity/*, results/smoke/*, results/seeds.json, results/logs/*}; outside the project root:
  /SSD/actquant_rloop/E-0061/qweights/w{4,3,2}.safetensors. No file outside E-0061 edited (search_tf5, E-0054/58/59 read only).

- 2026-12-09 · exec_3 · fix round for prereg r2: gates in_proj_a / in_proj_b kept BF16 in awqgptq61.py and e61.py;
  r1 outputs moved to results/discarded_r1/ (full/, smoke/, logs/, qweights/ metas) and the r1 weights to
  /SSD/actquant_rloop/E-0061/qweights/discarded_r1/; re-quantized W4 / W3 / W2 (3 jobs); r1-vs-r2 reconstruction table;
  PPL OOM fix (lazy weight sets, sliced CE); re-smoke; relaunched 4 full jobs (-r2). Files: experiments/E-0061/{report.md,
  jobs.jsonl, code/awqgptq61.py, code/e61.py, code/ppl61.py, code/launch.sh, code/finalize.sh, code/smoke61.sh (new),
  code/compare_r1r2.py (new), results/qweights/{w4,w3,w2}_meta.json, results/qweights/r1_vs_r2.{md,json},
  results/smoke/*, results/logs/E-0061-*-r2.log, results/discarded_r1/*}; outside the project root:
  /SSD/actquant_rloop/E-0061/qweights/w{4,3,2}.safetensors (new) and discarded_r1/ (moved r1 files). No kit file,
  search_tf5 or other experiment edited.

## Breakdown and outputs
All numbers from results/tables.md and results/outputs.jsonl (7752 rows: 19 cells x (100 + 100 + 200 units) + 152 PPL windows). Units: MK-NIAH 16K n=100, lookup 8K n=100, GSM8K n=200, PPL 8 windows. Loss = cell - BF16 reference (paired bootstrap 95% CI in tables.md).

**Per task x cell (value; loss vs BF16 in tables.md).** BF16 ref: MK 1.00, lookup 1.00, GSM8K 0.365, PPL 9.549.
| cell | MK-NIAH | lookup | GSM8K | PPL |
|---|---|---|---|---|
| w16 kv16 S8EF | 1.00 | 1.00 | 0.330 | 9.561 |
| w16 kv4 / kv3 / kv2 | 1.00 / 1.00 / 0.99 | 1.00 / 1.00 / 0.99 | 0.315 / 0.310 / 0.155 | 9.565 / 9.579 / 9.935 |
| w4 kv16 / kv4 / kv3 / kv2 | 1.00 / 1.00 / 1.00 / 1.00 | 0.99 / 0.99 / 0.99 / 0.96 | 0.295 / 0.330 / 0.270 / 0.180 | 9.908 / 9.914 / 9.939 / 10.328 |
| w3 kv16 / kv4 / kv3 / kv2 | 0.97 / 0.97 / 0.98 / 0.95 | 0.87 / 0.87 / 0.82 / 0.65 | 0.010 / 0.065 / 0.045 / 0.020 | 12.23 / 12.23 / 12.26 / 12.82 |
| w2 kv16 / kv4 / kv3 / kv2 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0.015 / 0.005 / 0.005 / 0.000 | 159 / 159 / 161 / 176 |
| rtn3 kv16 | 0.80 | 0.30 | 0.020 | 26.44 |
| rtn4 kv16 | 1.00 | 1.00 | 0.195 | 10.64 |
Sanity read-outs: chunked BF16 PPL 9.5485 vs E-0054 9.5487 (rel -1.9e-5); GSM8K S8EF 0.33 inside E-0054's Wilson interval [0.231, 0.356] (E-0054 0.29).

**Factor reading.**
- KV bits (weights BF16): MK / lookup / PPL move only at KV2 (-0.01 / -0.01 / +0.040 NLL-PPL units in tables.md); KV4 and KV3 are inside noise on retrieval. GSM8K: KV2 -0.21 [-0.285, -0.135]; KV4 / KV3 CIs include 0.
- Weight bits (KV16): W4 changes MK 0.00, lookup -0.01, PPL +0.037, GSM8K -0.07 [-0.15, +0.005]; W3 breaks lookup (-0.13 [-0.19, -0.07]) and GSM8K (0.01) with MK -0.03; W2 is 0 on both retrieval tasks, ~0 on GSM8K, PPL 159.
- Interaction (W x KV): at W4, KV2 costs lookup -0.04 more than KV16 and PPL +0.04; at W3, KV2 takes lookup from 0.87 to 0.65 (KV4 0.87, KV3 0.82); at W2 KV bits make no difference (all 0).
- Quantizer: AWQ+GPTQ vs RTN at equal bytes (neighbour pairs in tables.md): W3 0.87 / 0.97 (lookup / MK) vs RTN3 0.30 / 0.80; PPL 12.23 vs 26.44; W4 vs RTN4: retrieval equal (1.00), GSM8K 0.295 vs 0.195, PPL 9.91 vs 10.64.
- Depth deciles (tables.md): W3 lookup failures are spread over deciles d4-d9 (w3 kv16: d4 0.76/17, d6 0.62/8, d9 0.69/13) and, at KV2, also d0-d3 (0.40, 0.58, 0.75, 0.64); MK-NIAH failures at W3 are 2-5 items with no depth pattern (d2 0.89/9, d7 0.86/7, d9 0.86-0.93/14). RTN3 lookup drops in every decile except d0 (0.80/5). W2: 0 in every decile.
- Failure types (task x cell, n units): MK W3: 2-5 wrong_record, 0 malformed; RTN3 MK: 19 wrong_record + 1 malformed. Lookup **W3 kv16: 12 wrong_record + 1 malformed + 87 correct; W3 kv2: 19 wrong_record + 16 malformed + 65 correct; RTN3: 13 wrong_record + 57 malformed + 30 correct.** So W3 AWQ+GPTQ fails mostly by retrieving another record (wrong_record) while RTN3 fails mostly by not producing a well-formed answer (malformed); at W3 KV2 malformed rises from 1 to 16.
- W2 malformed (all 400 retrieval units, every cell): output is not an answer. Samples (answer given / gold, margin of first answer token): MK `'1913, 1914, 1916, 1918, 1918, '` / 6379973 (-1.88); MK `'100000000000000000000000000000'` / 6163319 (-3.13); lookup `' 100% of the value of the reco'` / loyal wolf (-6.47); lookup `' 1000000. The value of record '` / shiny buffalo (-4.25); lookup `' the value of the 130th engine'` / small jelly (-1.63). Digit strings or template fragments; the first-token margin is negative (gold is not the top token).

**GSM8K outputs (4096-token cap; `cap` = cap hit and no \boxed in the text; hit_budget = 4096 tokens, a \boxed answer may exist earlier).** Per cell: finished (<4096) n (correct) | cap-hit with a box n (correct) | cap, no box n | median repeat ratio (finished / cap-box / cap-no-box) | cap-no-box with repeat ratio > 0.5.
| cell | finished (corr) | cap+box (corr) | cap no box | repeat ratio | cap no box rep>0.5 |
|---|---|---|---|---|---|
| bf16 ref | 38 (34) | 84 (39) | 78 | 0.08 / 0.11 / 0.12 | 0 |
| w16 kv16 S8EF | 34 (30) | 79 (36) | 87 | 0.07 / 0.10 / 0.12 | 0 |
| w16 kv4 | 34 (33) | 77 (30) | 89 | 0.07 / 0.11 / 0.11 | 0 |
| w16 kv3 | 23 (23) | 91 (39) | 86 | 0.07 / 0.10 / 0.12 | 0 |
| w16 kv2 | 6 (6) | 52 (25) | 142 | 0.08 / 0.12 / 0.15 | 6 |
| w4 kv16 | 39 (36) | 45 (23) | 116 | 0.08 / 0.13 / 0.14 | 0 |
| w4 kv4 | 31 (29) | 66 (37) | 103 | 0.09 / 0.12 / 0.14 | 0 |
| w4 kv3 | 33 (31) | 50 (23) | 117 | 0.09 / 0.12 / 0.14 | 0 |
| w4 kv2 | 14 (14) | 46 (22) | 140 | 0.09 / 0.14 / 0.18 | 8 |
| rtn4 kv16 | 13 (12) | 60 (27) | 127 | 0.11 / 0.17 / 0.17 | 3 |
| w3 kv16 | 2 (1) | 12 (1) | 186 | 0.02 / 0.78 / 0.73 | 172 |
| w3 kv4 | 1 (0) | 25 (13) | 174 | 0.10 / 0.71 / 0.74 | 156 |
| w3 kv3 | 0 (0) | 20 (9) | 180 | - / 0.75 / 0.72 | 165 |
| w3 kv2 | 0 (0) | 8 (4) | 192 | - / 0.73 / 0.83 | 183 |
| rtn3 kv16 | 0 (0) | 35 (4) | 165 | - / 0.91 / 0.95 | 154 |
| w2 kv16 / kv4 / kv3 / kv2 | 20 / 14 / 24 / 15 (all 0) | 3 / 1 / 1 / 0 (3 / 1 / 1 / 0) | 177 / 185 / 175 / 185 | cap-no-box 0.39 / 0.33 / 0.36 / 0.37 | 69 / 52 / 64 / 71 |
- Accuracy among completed generations (finished, <4096 tokens): bf16 34/38 = 0.89, w4 kv16 36/39 = 0.92, w4 kv4 29/31, w16 kv4 33/34, w16 kv3 23/23, w16 kv2 6/6, w4 kv2 14/14; i.e. in every cell with >=6 finished items the finished generations are 0.89-1.00 correct. The loss in GSM8K accuracy at KV2 / W3 is mostly a loss of finishing (finished count 38 -> 6 at w16 kv2, -> 0-2 at W3), not wrong finished answers.
- What the BF16 capped outputs look like (78 no-box cap, 84 more with a box): not loops. Repeat ratio 0.05-0.12, the text is still reasoning; the model keeps re-reading the problem ("Is there another interpretation?", "The wording ... is ambiguous", "What if the 30 comic books already account for the 15 lbs?"). Example unit 42 (gold 26, extracted 8): tail `...The wording "cut each pie into 8 pieces and set the five pies out" is ambiguous. It could mean "She cut each pie into 8 pieces, and she set the [cut] pies`. Unit 4 (gold 20, correct, hit the cap after answering): tail `... Is "final meal" the 3rd meal? The question asks: "How many cups of feed ... final meal of the day if the size of Wendi's flock is 20 chickens`. Unit 36 finished (2227 tokens, \boxed{75.00}, gold 75, ftype wrong_number: the string `75.00` is not normalised to 75; first-answer token `7`, logprob -4e-5, margin 11.75).
- W3 / RTN3 capped outputs are loops: repeat ratio 0.72-0.95, e.g. w3 kv16 unit 11 tail `3 $\times$68 = 196. Wait, 3 $\times$68 = 204. Wait, 3 $\times$68 = 196. Wait, ...`; unit 3 tail `"3 sprints 3 times a week." Okay, I will interpret ... as "3 sprints 3 times a week." Wait, "3 sprints 3 times a week`. This is a different failure from BF16's long-but-on-track outputs (repeat ratio 0.1). W4 / KV3-4 cells sit with BF16 (repeat 0.12-0.14, 0 loops among cap-no-box); at KV2 (w16, w4) cap-no-box starts looping (6 / 8 of 142 / 140).
- W2 GSM8K: output is digit / whitespace noise (repeat 0.04-0.79); e.g. w2 kv16 unit 3 tail `11 1 1 1 1 8 1 2 250 11 11 1 1 1 "1" 4.300 ...` (answer 1, gold 540), unit 4 tail `0 00 000 0000 10 00 3000 0 1 0 000 ...` (answer 0, gold 20). The 3 correct at w2 kv16 are boxed numerals by chance in noisy text.
- Note on ftype `correct` in tables.md: it includes capped outputs whose last \boxed value is right (BF16: 39 of 73 correct are cap-hit). So 'accuracy' at 4096 counts answers given before the cap.

**Failure-type counts for GSM8K (tables.md, ftype):** BF16 correct 73 / wrong_number 49 / cap 78; w4 kv16 59 / 25 / 116; w3 kv16 2 / 12 / 186; w2 kv16 3 / 17 / 177 (+3 no_answer); rtn3 4 / 29 / 165 (+2 no_answer); rtn4 39 / 34 / 127.

**Per-bit reconstruction error (AWQ+GPTQ, per-linear tr(dW H dW^T)/tr(W H W^T), mean over layers; full table with r1 vs r2 in the Step 1 section above, results/qweights/r1_vs_r2.md):** GDN in_proj_qkv 0.0017 / 0.0082 / 0.0555 (W4 / W3 / W2); in_proj_z 0.0011 / 0.0054 / 0.0342; out_proj 0.0072 / 0.0314 / 0.136; attn q / k / v 0.00096 / 0.0040 / 0.0042 (W4), 0.0047 / 0.019 / 0.019 (W3), 0.038 / 0.111 / 0.106 (W2); o_proj 0.0069 / 0.032 / 0.143; mlp gate / up / down 0.0021 / 0.0050 / 0.0060 (W4), 0.0099 / 0.024 / 0.027 (W3), 0.067 / 0.142 / 0.127 (W2). Block-output relative MSE (median / mean / max): W4 0.0030 / 0.0038 / 0.012, W3 0.0148 / 0.0178 / 0.055, W2 0.102 / 0.112 / 0.343. Error ratio per bit: about x4.8 from W4 to W3 and x6.8 from W3 to W2 in the linears; block MSE x4.9 and x6.4.

**Bytes per cell (results/bytes.json, packing-formula; GB, total excl. the fp32 EF residual, which adds 0.019 / 0.151 / 1.208 GB at 1x32K / 8x32K / 64x4K).** Weights: BF16 3.764, W4 1.749, W3 1.578, W2 1.406. KV (1x32K / 8x32K / 64x4K): KV16 0.403 / 3.221 / 3.221, KV4 0.126 / 1.009 / 1.024, KV3 0.101 / 0.808 / 0.824, KV2 0.076 / 0.607 / 0.624. State 0.006 / 0.044 / 0.354 (BF16 state 0.010 / 0.081 / 0.646). Totals 1x32K: bf16 4.176, w4 kv4 1.881, w3 kv3 1.684, w2 kv2 1.488; 8x32K: 7.066 / 2.802 / 2.430 / 2.057; 64x4K: 7.631 / 3.127 / 2.756 / 2.385. Full per-cell table, Pareto fronts and <=5% equal-memory neighbours: results/tables.md. Facts from the neighbours: at 8x32K w16_kv4 (4.817) and w3_kv16 (4.843) are within 0.6% memory: GSM8K 0.315 vs 0.010, lookup 1.00 vs 0.87, PPL 9.565 vs 12.23; w16_kv3 (4.616) vs w2_kv16 (4.672): 1.00 vs 0 on retrieval.

## Deviations from the prereg
1. Weight quantizer adapter (prereg allows it: "fix the minimal adapter in E-0061/code"). search_tf5/awqgptq.py has no
   Qwen3.5 path: its AWQ (auto_scale_block) dispatches on Llama/Qwen2/... layer classes and has no GDN / gated-attention
   branch; its GPTQ.run assumes one causal mask for all layers. It also runs AWQ *or* GPTQ, not both in one pass. The
   adapter (code/awqgptq61.py) reuses the project's scale-search formula, pseudo-quantizer and GPTQ_METHOD unchanged and
   chains them (AWQ scaling, then GPTQ). No AWQ clipping. GDN out_proj and attention o_proj get no AWQ scale (not foldable).
2. Cache-quantization timing (prereg silent): one rule for all tasks — KV and state quantized after every forward call.
   Long-context tasks: BF16 chunked prefill (1024-token calls, as E-0059), then the snapshot (S8EF store with r = 0, KIVI),
   then every question / decode token. GSM8K: model.generate's single padded prefill call, then every step (= E-0054's
   store-time hook semantics); K-group min/max skip left-pad positions. PPL: 1024-token teacher-forced calls on the cache
   with the session after each call (the E-0054 PPL protocol is one cache-free forward, which cannot carry a quantized
   cache); the BF16 cell's chunked PPL is compared with E-0054's 9.549 at finalize.
3. GSM8K harness: the E-0054 settings (subset, prompt, thinking, sampling, 4096 cap, extraction) but our own cache session
   instead of hybridquant's hooks (so KV uses the E-0058 KIVI G=R=32 rule in every task), batch 200 instead of 8 (sampling
   streams differ from E-0054; the comparison is statistical, as registered).
4. MK-NIAH / lookup: cells sharing a weight set share one BF16 prefill (the session acts only from the snapshot on), so
   seconds per item are the cell's answer phase plus its share of the prefill (rows carry sec_prefill_shared and n_cells_shared).
5. Bytes: the S8EF error-feedback residual is a full-size fp32 buffer in the E-0054 implementation (4 bytes per state
   value, more than the BF16 state); bytes.json lists it separately and the totals are given with and without it.
6. (r2) The two RTN g128 reference cells (rtn3 / rtn4) also keep in_proj_a / in_proj_b BF16, so they differ from the
   AWQ+GPTQ cells only in the quantizer (prereg r2 names the BF16 gates for the quantized weights; it does not single out
   the RTN cells). In a deployed fold of the AWQ scale into input_layernorm, the BF16 gate columns would be multiplied by
   1/s in BF16; the simulation leaves them untouched (exact up to BF16 rounding).
None of these changes what the (absent) win / kill rows compare.

## Problems / what a fix round needs
- (r1, fixed in r2) E-0061-lookup-ppl died in ppl61.py with CUDA OOM (F.cross_entropy on 1024 x 248K fp32 logits while the
  GSM8K bs-200 job held 75 GB of GPU 5 and the PPL process held all six weight sets): end line rc 1 at 1796800671, lookup
  rows had completed. r2 ppl61.py holds one weight set at a time and computes CE in 256-row slices; values identical
  (BF16 smoke PPL equals r1's to 4 decimals).
- launch.sh header now says 4 jobs (was "5").

## Cleanup
**exec_6:** created nothing outside report.md (analysis ran from stdin, no files). Confirmed: finalize.sh deleted the r1 weights (/SSD/actquant_rloop/E-0061/qweights now holds only w2/w3/w4.safetensors, 7.7 GB total for the folder; discarded_r1/ is gone). Left on purpose: r2 weights (audit / later experiments), results/discarded_r1 (11 MB, read by r1_vs_r2), logs, rows. No background process.

**exec_5:** deleted the 5-second nvidia-smi sampling file for r3's peak (/SSD/actquant_rloop/E-0061/ppl_mem.txt, <1 MB). Left on purpose: r2 weights (read by the running GSM8K jobs), all logs and rows. No background process of mine remains (ppl-r3 and mkniah-r3 have ended).

**exec_3:** deleted nothing of value: r1 outputs kept on purpose in results/discarded_r1/ (11 MB: the r1-vs-r2 table reads its
w*_meta.json; partial rows of the stopped jobs, as the brief asks) and the r1 weights in
/SSD/actquant_rloop/E-0061/qweights/discarded_r1/ (7.7 GB; deleted by code/finalize.sh after a successful finalize, as the
brief asks). The smoke driver log moved into results/smoke/. r2 weights (7.7 GB) are read by the running jobs.
No background process of mine besides the 4 registered jobs.

**exec_2:**
- Deleted: scratch quantization smoke (/tmp/claude-0/.../scratchpad/qw, 437 MB), GSM8K timing probe rows (212 KB), an
  inspection script, the synthetic known-answer folder.
- Left on purpose: /SSD/actquant_rloop/E-0061/qweights (7.7 GB; the running jobs read it and the audit / next experiments
  need the weights); results/sanity, results/smoke (cited); logs.
- PI 22:45: /SSD/actquant_rloop/E-0061/qweights (2B W2-W4, 7.7 GB) deleted (disk 98%; regenerable by code/awqgptq61.py; no open experiment reads it).
