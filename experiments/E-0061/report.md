status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0061
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

**Running (exec_2, 2026-12-09 06:14 UTC):** 4 detached jobs on gs15 GPUs 2 and 5, code rev cc439855fb5d0440.
| run id | GPU | pid | what | projected end (UTC) |
|---|---|---|---|---|
| E-0061-gsm-a | 2 | 144380 | GSM8K 200, 10 cells: w16_kv16_s8ef (sanity cell, first), w16_kv16_bf16, w16_kv{4,3,2}, w4_kv{16,4,3,2}, rtn4_kv16 | ~08:30-09:00 |
| E-0061-gsm-b | 5 | 144396 | GSM8K 200, 9 cells: w3_kv{16,4,3,2}, w2_kv{16,4,3,2}, rtn3_kv16 | ~08:15-08:45 |
| E-0061-mkniah | 2 | 144412 | MK-NIAH 16K, 100 items (seed 61101), all 19 cells | ~07:25 (~40 s/item) |
| E-0061-lookup-ppl | 5 | 144428 | lookup 8K, 100 items (seed 61001), all 19 cells; then WikiText 32K PPL, 8 windows, all 19 cells | ~07:25 |
GSM8K pace: 133 ms/step at bs 200 on a free GPU (4096 steps/cell -> ~9-10 min); the GPUs are shared by 2 jobs each, so the
range above is a projection. Estimated GPU time ~6 GPU-h (budget 16). Logs: results/logs/<run id>.log; rows: results/full/.
**Next (PI or next call):** when all four end lines are in jobs.jsonl: `bash code/finalize.sh` (merges the two GSM8K row
files, writes results/per_unit.jsonl, metrics.json, tables.md, outputs.jsonl, bytes.json, results/finalize.done, then
score.py -> verdict.json). It exits non-zero without finalize.done if any cell is short of its registered units.

## Milestones
- [x] code written (code/: awqgptq61.py, e61.py, common59.py (copy), run61.py, gsm61.py, ppl61.py, sanity61.py,
      finalize61.py, launch_one.sh, launch.sh, finalize.sh, env61.sh)
- [x] step 1 weights: AWQ + GPTQ W4 / W3 / W2 g128 on all 186 decoder linears of Qwen3.5-2B incl. GDN in_proj_qkv / z / b /
      a / out_proj (adapter needed, see Deviations): saved, results/qweights/
- [x] sanity test: BF16 reproduction of E-0059 passes (MK-NIAH 1.00 = 1.00, lookup 0.99 = 0.99); unit checks pass; GSM8K
      S8EF vs E-0054 0.290 pending (it is grid cell w16_kv16_s8ef, run first in E-0061-gsm-a; finalize reports it)
- [x] smoke through the production scorer (2 items/task in w16_kv16_bf16, w4_kv4_s8ef, w2_kv2_s8ef; per_unit.jsonl written; score.py runs)
- [x] full run launched (run ids above, jobs.jsonl)
- [ ] done (results/per_unit.jsonl complete; `python scripts/score.py` output saved as verdict.json)

## Step 1: quantized weights (results/qweights/w{4,3,2}_meta.json; files at /SSD/actquant_rloop/E-0061/qweights, 2.75 GB each)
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

## Sanity and smoke (details: results/smoke/smoke.md, results/sanity/unit.json)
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
- 2026-12-09 · exec_2 · wrote the AWQ+GPTQ adapter and produced W4/W3/W2 weights (3 jobs), the runners, sanity, smoke,
  finalize; launched the 4 full jobs. Files: experiments/E-0061/{report.md, jobs.jsonl, code/*, results/qweights/*,
  results/sanity/*, results/smoke/*, results/seeds.json, results/logs/*}; outside the project root:
  /SSD/actquant_rloop/E-0061/qweights/w{4,3,2}.safetensors. No file outside E-0061 edited (search_tf5, E-0054/58/59 read only).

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
None of these changes what the (absent) win / kill rows compare.

## Problems / what a fix round needs
- launch.sh's header comment says "5 detached jobs"; it launches 4 (GSM8K split in two + MK-NIAH + lookup-then-PPL), as listed above.

## Cleanup
- Deleted: scratch quantization smoke (/tmp/claude-0/.../scratchpad/qw, 437 MB), GSM8K timing probe rows (212 KB), an
  inspection script, the synthetic known-answer folder.
- Left on purpose: /SSD/actquant_rloop/E-0061/qweights (7.7 GB; the running jobs read it and the audit / next experiments
  need the weights); results/sanity, results/smoke (cited); logs.
