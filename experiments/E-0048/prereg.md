# E-0048 — Engineering: KIVI packed-decode kernel parity with fake quant, and efficiency (D-031)

- Id: E-0048
- Type: engineering. No research claim; decides whether packed (real low-bit) decode can stand in for fake-quant
  decode in experiments and long-context runs.
- Gap: on Qwen2.5 the KIVI packed GEMV decode differed from the fake-quant decode (user report; the user remembers an
  unstable attention map and an attempted fix that stored and subtracted the attention-map mean). 11-27 Qwen2.5 runs
  also died with 'CUDA error: unrecognized error code' (PROJECT.md 11-27 04:05). Packed decode is the memory-saving
  path for long context (D-028/029) and has never been validated on sm_120.
- Code change: new. In /login2-data/leesangjun/SJ/actquant/search_tf5 only (quant/kivi_utils/csrc, gemv.py, matmul.py,
  new_pack.py, model/tf5/ call sites); search/ untouched; the 4.x path keeps working (dispatch as in E-0045).
- Diagnosis first: on identical inputs, compare per layer and head the packed path against fake quant: dequantized
  K / V, attention logits (Q K^T scale), softmax weights, outputs; find where they diverge (logit range / overflow in
  fp16 accumulation, softmax without max-subtraction, group / residual boundary, packing order, scale / zero-point
  dtype, bf16 vs fp16). Qwen2.5 has q/k/v biases and large attention logits: test the hypothesis of numerically
  unstable softmax directly (logit magnitudes, exp overflow). The fix is the numerically correct one (e.g. a
  max-subtracted / online softmax with fp32 accumulation in the kernel); a mean-subtraction like the user's earlier
  attempt is acceptable only if it is mathematically exact for softmax and is shown to remove the divergence.
- Units: 32 prompts x 64 greedy decode steps (wikitext2 + synthetic json_kv, 2K and 16K contexts) per model and
  configuration; models Qwen2.5-7B-Instruct, Qwen3-8B, Llama-3.1-8B-Instruct; configurations: K/V 2-bit and 4-bit,
  group 32 / 128, residual 128, with and without sink 8 and ThinK.
- Recorded: per step: top-1 token both paths, log-prob of the fake-quant top-1 under both, max |Δ logit|, attention
  logit max per layer; per run: tokens/s, peak memory, kernel times.
- Acceptance (each model, each configuration, same GPU and backend): teacher-forced next-token top-1 agreement
  packed vs fake quant >= 99.5% and mean |Δ log p(top-1)| <= 0.01; greedy 64-token outputs identical on >= 95% of
  prompts; no NaN / inf / CUDA error; packed decode tokens/s >= the current kernel's on L40S at 16K (efficiency),
  and runs on sm_120 (gs15) at 16K-128K with linear memory (with E-0045's attention policy).
- Budget: <= 16 GPU-h (gs15 free GPUs and Slurm L40S); executor Opus, <= $15 per call.
- Where: gs15 (actquant:tf5-gs15 image, tools/gs15) and Slurm L40S (tf5 tar) — same GPU type inside every comparison.
- Actions: accepted -> packed decode is allowed in experiments and in E-0045's long-context runs; not accepted ->
  experiments use fake quant (memory-limited lengths recorded), report names the remaining divergence.
