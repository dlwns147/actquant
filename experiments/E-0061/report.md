status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0061
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

**Running (exec_5, 2026-12-09 09:05 UTC).** Done: E-0061-mkniah-r3 (rc 0, 100 items x 19 cells), E-0061-ppl-r3 (GPU 7, rc 0, 152 = 19 cells x 8 windows, peak 8.7 GiB), lookup 8K rows from E-0061-lookup-ppl-r2 (1900 = 100 items x 19 cells; that run's PPL part failed by OOM and is superseded by ppl-r3). Still running:
| run id | GPU | pid | what | progress at 09:05 | ETA (UTC) |
|---|---|---|---|---|---|
| E-0061-gsm-a-r2 | 2 | 161621 | GSM8K 200, 10 cells | 1400 / 2000 rows | ~09:30 |
| E-0061-gsm-b-r2 | 5 | 161637 | GSM8K 200, 9 cells | 1000 / 1800 rows | ~09:40 |
Registered jobs now: gsm-a-r2, gsm-b-r2, mkniah-r3 (supersedes mkniah-r2), lookup-ppl-r2 (lookup rows), ppl-r3 (ppl rows); quant w4/w3/w2-r2 done.
**Next (PI or next call):** when the gsm-a-r2 and gsm-b-r2 end lines are in jobs.jsonl: `bash code/finalize.sh` (merges the GSM8K
row files, writes results/per_unit.jsonl, metrics.json, tables.md, outputs.jsonl, bytes.json, results/finalize.done,
deletes the r1 weights /SSD/actquant_rloop/E-0061/qweights/discarded_r1 (7.7 GB), then score.py -> verdict.json). It
exits non-zero without finalize.done if any cell is short of its registered units.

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
Pending the full run (finalize writes tables.md: per task x cell accuracy / PPL with paired loss vs BF16, failure types,
depth deciles, bytes per regime, Pareto fronts, equal-memory neighbours; outputs.jsonl has per-unit answers and signals).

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
