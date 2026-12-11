The file asks me to re-emit the prereg block unchanged, except for fields it lists as missing. It lists no missing fields, only two logical conflicts in the prediction rows, so I've reproduced the block as written. The conflicts are below the block.

~~~prereg
# Preregistration — ThinK x K-quantization coupling probe (noise deletion vs transferred-query mask vs no coupling)

**In plain words:** We emulate, layer by layer, how Qwen3-8B's cached keys are pruned (ThinK) and quantized (rotated KIVI) and measure attention-output error for queries that come after the prompt. We test two things. First, does pruning lower error at 2-bit keys only when the final mask is applied, which would make pruning depth and key bits substitutes? Second, does a mask built from query statistics pooled on other documents beat the mask fitted on the last 32 prompt queries? If neither holds, the two axes behave independently at these settings and the thread closes.

- Type: discriminative
- Target claims: C-0120, C-0121, C-0122
- Code change: small (new probe adapted from an existing one)
- Depends on: none
- Size: 16 gov_report documents (8,192-token context) × 36 layers × 8 KV heads; 64 continuation and 64 copy query positions per document. The probe is split 8 / 8: depths and query moments come from documents 0-7, evaluation is on documents 8-15. Noise is estimated by a paired document bootstrap (expected a few percent per ratio [SPEC]), so the 10% layer threshold is about 2 SE. The layer-count thresholds (≥ 12 win, ≤ 3 kill of 36) are far apart. Win 1.15 and kill 1.03 on the mask ratio are separated by about 3 SE.
- Inputs:
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv` (s0le arch at 5.155, used for weights only)
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/` (AWQ table)
  - `/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json`
  - container-local `/SSD/huggingface/Qwen/Qwen3-8B` (the path `tests/rot_layer_probe.py` uses; availability confirmed at the smoke test)
  - HF dataset `launch/gov_report` test split, as in `tests/rot_layer_probe.py`
- Start from: `tests/rot_layer_probe.py` (evaluator setup, rotation enable, post-o_proj error). New file `tests/rloop/thinkq_probe.py` that:
  1. loads the 5.155 s0le arch (budget_idx 3);
  2. builds `doc[:8192] + doc[8192:8256]` (continuation) and `doc[:8192] + doc[2048:2112]` (copy);
  3. emulates K exactly as `KIVIFakeCache._update_prefill` (mask, rotated `fake_quant` with sink alignment and tail as in the code, mask again) and V in FP16;
  4. adds a `mask_off` variant (reuse the dequantized keys, skip the final mask);
  5. builds the transferred mask from per-layer per-KV-head query second moments pooled on documents 0-7 (positions 8192-8256 of both sequences), combined with the new document's key second moments;
  6. evaluates attention causally over the available prefix for positions 8192-8256;
  7. also records a same-query oracle mask as an ungated ceiling.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/thinkq_probe.py --n_doc 1 --layers 0 17 35 --parity --out save/rloop/T18_thinkq_onecheck.npz"`
- Expected fields: per (doc, layer, query_set ∈ {cont, copy}, kbits ∈ {2, 3, 4, 16}, p ∈ {0, 16, 32, 48, 64}, mask ∈ {window, transferred, oracle}, final_mask ∈ {on, off}): `err` (squared post-o_proj output error vs unpruned FP16 K/V), `sig` (reference output energy); plus sanity scalars `sanity_fp_p0_err` and `parity_mask_match`, `parity_key_maxabs`, `parity_out_relerr`.
- Question: Does pruning lower 2-bit key attention error through the final mask, and does a transferred-query mask beat the prompt-tail mask?

## Machine-readable predictions
```predictions
- claim: C-0120
  role: win
  metric: n_layers_strict
  group: k2_g128
  direction: above
  threshold: 11.5
  why: "At least 12 of 36 layers gain at least 10% at 2 bits from a frozen prune depth, with no 4-bit gain and no gain when the final mask is off, so noise deletion is a real bits-dependent coupling."
- claim: C-0120
  role: kill
  metric: n_layers_strict
  group: k2_g128
  direction: below
  threshold: 3.5
  why: "Three or fewer layers show the strict effect, so noise deletion is too small to matter."
- claim: C-0121
  role: win
  metric: mask_gain_ratio_p64_pooled
  group: transferred_vs_window
  direction: above
  threshold: 1.15
  why: "The prompt-tail mask costs at least 15% more held-out error than a mask built from transferred query statistics."
- claim: C-0121
  role: win
  metric: mask_gain_ratio_p64_cont
  group: transferred_vs_window
  direction: above
  threshold: 1.08
  why: "The gain is not confined to teacher-forced copying (a gain only on copying is a diagnostic, given G-0004)."
- claim: C-0121
  role: kill
  metric: mask_gain_ratio_p64_pooled
  group: transferred_vs_window
  direction: below
  threshold: 1.03
  why: "The prompt-tail mask is already as good as a transferred mask, so mask transfer is not a hidden pruning cost."
- claim: C-0122
  role: win
  metric: n_layers_strict
  group: k2_g128
  direction: below
  threshold: 3.5
  why: "No strict bits-dependent pruning benefit."
- claim: C-0122
  role: kill
  metric: mask_gain_ratio_p64_pooled
  group: transferred_vs_window
  direction: above
  threshold: 1.15
  why: "A large mask-transfer gap is a coupling the independence view denies."
- claim: C-0120
  metric: n_layers_prune_helps_k3
  group: k3_g128
  direction: above
  threshold: 0
  why: "Shown, not used for the verdict: the 3-bit count is the relevance check, because s0le uses mostly 3-4 bit keys at the target budgets."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0120 noise deletion | ≥ 12 strict layers at K2 | ≤ 3 strict layers |
| C-0121 transferred mask | pooled ratio ≥ 1.15 and continuation ratio ≥ 1.08 | pooled ratio ≤ 1.03 |
| C-0122 no coupling | ≤ 3 strict layers and ratio ≤ 1.03 | either of the above |

## Design
- **Manipulated variable:** per layer, K bits {2, 3, 4, 16} (group 128) × prune depth {0, 16, 32, 48, 64} × mask source {prompt-tail window, transferred moments, oracle (ungated)} × final mask {on, off}.
- **Controlled variables:** upstream stream fixed to the s0le 5.155 arch; V in FP16; Hadamard rotation on; sink 8 (rounded to one group after masking, as the code does); bf16 model with float32 error math; the same FP16 reference for all arms.
- **Depth selection:** one nonzero depth per layer, chosen at 2 bits on documents 0-7 as argmin of pooled continuation and copy error, then frozen and applied at 4 bits and with the final mask off.
- **Strongest simple baseline:** the same layer and bits at p = 0 (for C-0120), and the prompt-tail mask at the same depth and bits (for C-0121).
- **Strict layer:** the 2-bit error at the frozen depth is ≤ 0.90 of the p = 0 error; the 4-bit error is not below the p = 0 error; and the 2-bit error with the final mask off is above 0.90 of the p = 0 error.
- **Model / data:** Qwen3-8B, 16 gov_report test documents with at least 8,256 tokens (shuffle seed 1). No verdict items are used.
- **Seeds / independent items:** 16 documents (8 calibration, 8 evaluation); no other randomness; 1,000 paired document bootstrap resamples for stability of the counts.
- **Known-answer / sanity tests:**
  - (a) kbits = 16, p = 0 gives err ≤ 1e-6 × sig.
  - (b) Parity on one real prefix against `Qwen3Attention` + `KIVIFakeCache`: identical keep mask, stored key max-abs difference ≤ 1e-3, first-decode-query post-o_proj relative error ≤ 1e-3.
  - (c) A planted check: adding synthetic noise only on pruned channels leaves the final-mask-on error unchanged and changes the mask-off error.
  - Any failure gives outcome I (inconclusive).

## Metrics
- **Primary:** `n_layers_strict` per K bits group; `mask_gain_ratio_p64_pooled` and `mask_gain_ratio_p64_cont`, defined as the median over layers of err(window mask) / err(transferred mask) at p = 64 and 2-bit keys on documents 8-15.
- **Secondary:** the same ratios at 4 bits; the ratio for copy queries alone; the oracle ceiling ratio; Kendall tau between the orderings of the (bits, prune) options under a shared byte cap for the two masks; the analytic noise-floor count versus the measured best p (Spearman); the 3-bit strict count.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| C-0120 win, C-0121 kill | Bits and prune are substitutes through the final mask; the prompt-tail mask is fine | C-0120 supported (at the gate), C-0122 refuted | P: bit-conditioned prune projection, first tested against knapsack and grid on fresh items |
| C-0121 win (either C-0120 outcome) with option ordering changed under the byte cap | Prompt-tail pricing hides a pruning cost | C-0121 supported (at the gate), C-0122 refuted | P: transferred-query pricing of prune depth, first PoC on the fresh six-task verdict with locked picks |
| C-0121 win with no ordering change | Attention-level gain only | none (stay hypothesized) | P: decide whether a search move is worth testing |
| Both kills | No coupling at the tested settings | C-0120, C-0121 refuted; C-0122 stays hypothesized | STOP this thread; tell main that prune can be priced separately at attention level |
| Between thresholds, or a sanity failure | Inconclusive | none | D: redesign (16K context, more documents) |

## Budget
- Max GPU-hours: 3 (L40S, QOS normal; expected about 1.5, as the final-mask-off variant reuses dequantized keys)
- Max wall-clock: 6 h including queue

## Pseudocode
```
ev = LlamaEvaluator(... as rot_layer_probe ...); KR.enable_kv_rotation('kv')
mod = ev.sample(s0le_arch[budget=5.155]); mod.config.use_cache=False
parity_check(one real prefix vs Qwen3Attention+KIVIFakeCache)      # sanity (b)
pass 1 (docs 0-7): collect per-layer per-KV-head query second moments M_q from positions 8192-8256
for doc in docs(16, len>=8256, seed=1):
  for qset, seq in [('cont', doc[:8192]+doc[8192:8256]), ('copy', doc[:8192]+doc[2048:2112])]:
    hook(layer l, q, k, v):
      K, V = k[:,:,:8192], v[:,:,:8192]; Qh = q[:,:,8192:8256]; Qw = q[:,:,8160:8192]
      Oref = attn_causal(Qh, K, V)
      for b in [2,3,4,16]; for p in [0,16,32,48,64]:
        for src in ['window','transferred','oracle']:
          m = think_mask(K, scores(src), p)
          Kd = fake_quant_rot(m*K, g=128, bits=b, sink=8)
          for fm in ['on','off']:
            Kq = m*Kd if fm=='on' else Kd
            err[...] = ||o_proj(attn_causal(Qh,Kq,V)) - o_proj(Oref)||^2
compute n_layers_strict (depth from docs 0-7), mask_gain ratios (docs 8-15), bootstrap, sanity (a)-(c)
```
~~~

**Conflicts the engine will likely reject (not changed above):**

1. **prereg 1, `n_layers_strict` on `k2_g128`:** C-0120's win row requires `above 11.5`, and C-0122's win row requires `below 3.5`. No value satisfies both. The C-0122 win row is the cause, because "no strict benefit" is already the C-0120 kill row.
2. **`mask_gain_ratio_p64_pooled`:** C-0121's win row (`above 1.15`) is met by every value that also meets C-0122's kill row (`above 1.15`). So PROMOTE can't be reached without also killing C-0122.

Both fixes change the design's prediction rows, which the file says not to do. I need your decision before I change them. The smallest options I'd suggest:
- Drop C-0122's `win` row for `n_layers_strict` and keep its `kill` row. Its kill row on the pooled ratio could also be changed to a different threshold, such as `above 1.20`, to separate it from C-0121's win.
- Or confirm that the engine accepts this block as is, in which case no change is needed.