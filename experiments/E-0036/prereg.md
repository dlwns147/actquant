# Preregistration — Final-mask noise deletion as an allocation choice (C-0123)

**In plain words:** We replay Qwen3-8B's real decode cache (pruned, rotated, quantized keys, plus recent full-precision keys) and measure attention-output error. We freeze, per layer, the best joint choice of key bits and prune depth under a per-layer byte cap on documents 0-7. We compare it with a simple policy that takes depth from 4-bit calibration. We then score both on documents 8-15, with the final mask on and off.

- Type: discriminative
- Target claims: C-0123
- Code change: new (adapted from `tests/rot_layer_probe.py`)
- Depends on: none
- Size: 16 gov_report documents (at least 8,256 tokens, shuffle seed 1), 36 layers, 64 continuation queries each, scored one by one with causal access. Choices are frozen on 8 documents and scored on 8. Per-layer error noise is expected at a few percent [SPEC], so the 10% win and 3% kill thresholds are separated by roughly 2 SE of a pooled cell. A 1,000-resample paired document bootstrap gives the interval.
- Inputs (existence NOT verified from this shell; the one-item run lists each first, and a miss means outcome I):
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv`
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`
  - `/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json`
  - container-local `/SSD/huggingface/Qwen/Qwen3-8B`
  - HF dataset `launch/gov_report`, test split
  - the repository's modeled cache-byte function in `model/KIVICache.py`
- Start from: `tests/rot_layer_probe.py`; new file `tests/rloop/thinkq_noise_probe.py`. It replays `KIVIFakeCache` (old-key slice for moments, sink alignment, full-precision recent keys and values, per-query causal access).
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/thinkq_noise_probe.py --n_doc 1 --layers 0 17 35 --parity --out save/rloop/T18_noise_onecheck.npz"`
- Expected fields: per (doc, layer, kbits ∈ {2,3,4,16}, p ∈ {0,16,32,48,64}, final_mask ∈ {on, off}): `err`, `sig`, `bytes`; plus `sanity_fp_p0_err`, `parity_mask_match`, `parity_key_maxabs`, `parity_out_relerr` at the first and final scored positions.
- Question (one sentence): Does a frozen joint bit-and-depth choice beat a depth-from-4-bit policy at the same byte cap, and lose that advantage when the final mask is off?

## Machine-readable predictions
```predictions
- claim: C-0123
  role: win
  metric: joint_gain_mask_on
  group: joint_vs_simple
  direction: above
  threshold: 0.10
  why: "The joint choice lowers held-out error by at least 10% against the depth-from-4-bit policy at the same byte cap."
- claim: C-0123
  role: win
  metric: joint_gain_mask_off
  group: joint_vs_simple
  direction: below
  threshold: 0.05
  why: "With the final mask off for both choices the advantage largely disappears, which ties the gain to noise deletion."
- claim: C-0123
  role: kill
  metric: joint_gain_mask_on
  group: joint_vs_simple
  direction: below
  threshold: 0.03
  why: "The joint choice gains under 3%, so noise deletion does not change the equal-memory allocation."
```

## Hypotheses under test & predictions
| Hypothesis | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0123 noise deletion | joint gain at least 10% with mask on, under 5% with mask off | joint gain under 3% with mask on |

## Design
- Manipulated: key bits {2,3,4,16} × depth {0,16,32,48,64} × final mask {on, off}.
- Controlled: s0le 5.155 weights, FP16 V, Hadamard rotation, sink 8, the ThinK last-32-query mask, one FP16 reference, per-layer byte cap declared before any error is measured (the bytes of the 3-bit, depth-0 option).
- Baseline: the simple policy (depth ranked on 4-bit calibration, then best feasible precision at that depth). Both choices are frozen on documents 0-7.
- Sanity tests (any failure gives outcome I): (a) 16-bit, p = 0 gives err ≤ 1e-6 × sig; (b) parity against the real cache at first and final scored positions (identical mask, key max-abs ≤ 1e-3, output relative error ≤ 1e-3); (c) planted noise on pruned channels only leaves mask-on error unchanged and changes mask-off error.

## Metrics
- Primary: `joint_gain_mask_on`, `joint_gain_mask_off` (fractional error reduction, pooled over layers on documents 8-15).
- Secondary: the strict-layer count at 2, 3 and 4 bits (2-bit gain of at least 10%, no 4-bit gain, gain lost with mask off), reported as secondary.

## Decision rule
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Mask-on gain ≥ 0.10 and mask-off gain < 0.05 | Noise deletion drives a better allocation | C-0123 supported (at the gate) | P: bit-conditioned prune rule versus knapsack and grid on fresh items |
| Mask-on gain ≥ 0.10 and mask-off gain ≥ 0.05 | Real gain, different mechanism | none | P: new mechanism hypothesis |
| Mask-on gain < 0.03 | No allocation effect | C-0123 refuted | Read with the other probe; if both miss, close these follow-ups |
| Between, or a sanity failure | Inconclusive | none | D: more documents or 16K context |

## Budget
- Max GPU-hours: 3 (L40S; expected about 1.5). Max wall-clock: 6 h including queue.

## Pseudocode
```
ev = LlamaEvaluator(... as rot_layer_probe ...); enable KV rotation
mod = ev.sample(s0le_arch[budget=5.155])
parity_check(first and final scored positions vs Qwen3Attention+KIVIFakeCache)
for doc in docs(16, len>=8256, seed=1):
  for each layer hook(q, k, v):
    for b, p, fm: replay cache = masked+rotated-quantized old keys + FP recent keys/values
      for t in 8192..8255: err[...] += ||o_proj(attn_t(cache)) - o_proj(attn_t(FP16))||^2
fit joint and simple choices on docs 0-7 under the common cap; freeze
score on docs 8-15 with mask on and off; bootstrap; sanity (a)-(c)
```
