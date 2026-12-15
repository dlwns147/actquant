### 1.1 Main goal
(G-31, 2026-12-11) Weights are fixed first at the best available quantizer (our AWQ W4, awqclipstd on Qwen3.5; the AWQ table on dense), as a deployment does; given those weights, find novel, theory-grounded methods that allocate the runtime memory that grows with batch x length: (a) dynamic KV allocation / quantization (per layer, per head, per token or over generation time) and (b) joint KV + recurrent-state optimization on hybrid linear-attention + full-attention models. Success = better long-generation benchmark results than the strongest published KV / state methods at equal measured runtime memory (§7). W / KV joint allocation is no longer the target (earlier verdicts E-0085..E-0094 stay as record).
**Deliverable components** (kit 616e7e0; status and evidence in RESEARCH.md Now):
- D1 (G-31 b): a joint KV + recurrent-state allocation method for the hybrid (Qwen3.5-4B, W4 fixed) — acceptance: paired win in accuracy at
  equal measured runtime memory over the best static KV x state cell and the strongest published KV / state methods (KIVI g128, GGA+PW,
  PM-KVQ) on the Suite v1 long-output bench, no loss on long input — missing: the method (the E-0108 grid shows the best cell changes with
  output length: K3S5 below 8K, R at 8-16K) and its test — in progress.
- D2 (G-31 a): dynamic KV allocation / quantization on a dense model — acceptance: same rule on dense — missing: everything — open (paused by
  D-089 scope).
- D3 (D-087): a packed engine that measures the runtime memory of every D1 arm at serving throughput — acceptance: codec oracle pass and
  >= 6,000 generated tok/s per RTX PRO 6000 for every joint arm — missing: state arms at 3.5-3.8K (engine98u) — in progress.

### 1.2 Areas
- Hybrid (T-4, first): W {2,3,4} b and attention-layer KV {2,3,4} b like the Transformer menu; recurrent-state width left to evidence, sub-4-bit state studied (G-8, G-9, G-10, G-18). Development model Qwen3.5-2B, verdicts on Qwen3.5-4B (G-6). Baselines are the strongest published hybrid / SSM quantization and allocation methods, not knapsack / grid (G-6). Per-component standard quantizers follow the literature (G-8, G-13); weights use a calibrated quantizer (AWQ/GPTQ; W2 via AWQ asym + clipping or AutoRound), RTN only as a reference (G-12, G-19, G-20). Analytic state-error model as an allocation metric (G-17); memory model over W / KV / state by seqlen and batch (G-11, G-14); progressive KV on a hybrid (G-16).
- Dense W+KV joint allocation, in parallel with T-4: latest KV-cache research enters as search methods / metrics (G-15, G-16, G-22).
- Transformer: per-benchmark score T-1 first, search methods built on the chosen score afterwards; knapsack and grid are the Transformer baselines (G-5, G-6, G-7).
- Long reasoning (Q-019): primary regime is long input (>= 16K, G-25) and long output, batch as a memory axis (G-23, G-24, G-28); long-input / long-output tasks chosen per G-26, G-27.
### 1.3 How work is chosen
