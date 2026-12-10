# E-0092 — fast real generation for quantized evaluation: a vLLM fake-quant KV path (engineering feasibility)
kind: feasibility / engineering (no win / kill predictions). User 2026-12-10 (D-053): long output must be fast, without
reducing generation. Where: separate venv on /SSD (vLLM is not installed; the project torch 2.11 / transformers 5.26
env stays untouched); GPU time only for validation, co-located under a memory cap; <= 8 GPU-h.

## Why
Every long-generation arm costs ~4 GPU-h per 200 MATH items in the HF engine (E-0087: 66-75 GPU-s per item for the
hybrid at 32K; E-0085: 90-300 tok/s per GPU). vLLM has no int2 / int3 KIVI KV, no per-layer KV bits, no progressive KV
and no hybrid state codec, so it cannot run our arms as they are. Fake quantization inside vLLM (quantize-dequantize K
and V as KIVI does, per layer, before they are written to the paged cache; FP residual window; same group sizes) keeps
real free-running generation and vLLM's batching. Memory is not saved (that stays the packed-kernel path, E-0080).

## Steps
1. venv under /SSD/actquant_rloop/venv_vllm (uv), a vLLM release that supports Qwen3-8B and, if any, Qwen3.5 hybrid;
   W4: load the project AWQ / AWQ-only weights through vLLM's AWQ path, or apply them as dequantized BF16 weights.
2. KV hook: per-layer K / V bits {16, 4, 3, 2}, KIVI layout (K per-channel groups over tokens with an FP residual
   window that is quantized when a group fills; V per-token groups), matching the project KIVI code numerically.
3. Agreement checks vs the project HF engine on the same weights, prompts and greedy decoding: (a) one-step logits on
   50 fixed prefixes per arm (max abs / KL); (b) greedy continuations of 512 tokens on 20 MATH prompts: first-divergence
   position distribution for BF16 (engine-only differences) and for each KV arm; (c) sampled MATH thinking 16K on the
   E-0085 100 items for W4+KV2 (dense): accuracy and cap rate vs E-0085's rows.
4. Throughput: generated tokens / GPU-s at the batch sizes that fit, vs the HF engine on the same items.

## Use
Adopted as the evaluation engine for later runs (dense first) if: (a) KL at one step for each KV arm within 2x of the
BF16 engine difference, (b) BF16 first-divergence no earlier than the HF engine's own seed-to-seed run-to-run noise
allows, (c) W4+KV2 accuracy within the E-0085 paired interval, and speed-up >= 3x. Otherwise the report says which
part failed. Hybrid support is a separate step after dense.

## Revision after review 1 (replaces Steps 3-4 and Use where they differ)
- Codec correctness (issue 1): the project HF KIVI codec is the numerical reference. Identical K / V inputs go through
  prefill and incremental decode in both; at one token before, at and after each K and V transition (residual flush,
  V pop), for a group spanning two pages and a mixed-bit layer map, the logical K / V slots read by attention are
  compared. Gate per arm: equal at storage precision (bitwise equal codes and scales, dequantized max abs <= 1 BF16 ulp).
  The replay runs two interleaved requests with staggered flushes under the timed configuration (same batching and
  page-sharing policy); at each rewrite both requests' attention-visible slots match their own HF references,
  including the request whose cache must stay unchanged.
- Engine controls (issue 2): one frozen effective W4 weight set loaded by both engines (checked: same dequantized
  tensors). On the same forced token histories (FP traces, 50 prefixes, half of them past >= 2 flushes): per-token
  KL(HF || vLLM) over the vocabulary, mean per prefix, for KV16 (engine control), codec enabled, and a deliberately
  wrong codec (hook off on a KV2 arm). Pass: codec-enabled KL <= max(2 x KV16 control, KV16 control + 1e-3) and the
  wrong codec separated from it (its KL >= 10 x the codec-enabled KL); the KL ceiling applies to every enabled arm on its
  own (above it = fail, even with an exact replay); the direct cache check only resolves the 10x separation criterion.
  Greedy first-divergence positions and the top-2 margin there are reported, not gated.
- Long generation (issue 3): E-0085's 100 MATH ids, its prompt template, sampler (T .6, top-p .95, top-k 20), per-item
  seeds (engines cannot share RNG streams, so the comparison is distributional), 16K cap, same grader; W4+KV2 dense
  in vLLM vs E-0085's HF rows. Paired by item: accuracy change and cap-rate change, each a 95% interval from inverting a
  finite-sample paired test on gains / losses / ties, both endpoints inside [-5, +5] points (inclusive) -> pass; an interval crossing a margin -> undecided; correctness flips in both directions,
  lengths and stop reasons reported.
- Speed (issue 4): the same 100 items, same GPU type, same memory ceiling (the co-location cap), each engine at its
  best fitting batch; total GPU-s, generated tokens, lengths, cap hits. Adopt an arm only if its vLLM speed >= 3x the
  HF engine on this workload. Budget: if the full set does not fit 8 GPU-h, the first 50 ids for both engines.
- Adoption: per arm, only when all four checks pass; otherwise the report names the failed one.
Review 1: issues 1-4 accepted.
Review 2: issues 1-3 accepted (finite-sample paired interval; per-arm KL ceiling not waivable; two-request replay).
- Review 3 issue 1: accepted — the interval is the two-sided 95% ExactCIdiff PairedCI interval (inputs ordered gains, ties,
  losses) for both metrics at either n, endpoints compared with the inclusive margins before rounding.
- Reviewed: review_3 (its single issue applied verbatim as the reviewer specified; no further round), sha256 c764eaa0815c530adf493fbba56231eb46b9642ee8c3bd62fb2dce4b545f2886
