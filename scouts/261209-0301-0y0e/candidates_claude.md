# Candidates (anonymous)

## K1
```yaml
- title: "When is a wrong record already encoded in the attention key before storage?"
  root_question: "At fixed resident memory, can protecting the recurrent weights that assemble an attention key recover more exact retrievals than spending those bytes on the stored key itself?"
  contribution: "If confirmed, hybrid quantizer designers would have a causal criterion for spending retrieval memory on shared weights: a precision improvement replaces a distractor with the correct record even after the resulting keys pass through the original low-bit cache."
  source_type: "bridge (our observation x a paper's account)"
  source: >-
    E-0047, feasibility only: across 200 lookups, Qwen3.5-4B returned whole wrong records at rates of 0.050 with KV2 and 0.030 with 4-bit state writeback. Removing this observation removes the reason to score record identity and distinguish distractor copies from malformed replies.
    arXiv:2612.01267 §2 traces contextual information through upstream recurrent layers into the full-attention key used to distinguish records with a shared local anchor. Removing it leaves no mechanistic basis for changing recurrent weights while allowing only their effect on attention K to reach the answer.
    arXiv:2611.38968 §§6.3–6.6 finds KV-limited needle retrieval with BF16 weights, shared K/V precision and short answer generation. Removing it removes the empirical basis for the storage-first rival and the need to hold V and decode horizon fixed.
  first_pass: >-
    Entry 1 survives as a test of mediation through prefill K. The second source changes the interpretation of both rivals. HybridQuant changed K and V together. The 27B NVFP4 study changed fused Q/K/V together, retained BF16 convolution and measured layer-output error. Neither identifies a key-specific cause. The Qwen3-8B weight-restoration percentage is dropped as an effect-size prior because it includes query repair on a different architecture.
  thesis: "T-4, joint weight, attention-cache and recurrent-state precision in hybrid models."
  hypothesis: >-
    With records that share an immediate anchor, rounding the upstream GDN q/k projection rows can impair construction of contextual attention keys. At the same byte budget, the producer allocation will have higher whole-record accuracy than the cache allocation (paired difference Δ > 0). Transplanting only its prefill K into a common recipient, after encoding K with the recipient's low-bit codec, will also increase accuracy. These are directional predictions; the evidence gives no defensible magnitude.
  rival: >-
    The simplest extension of HybridQuant is that low-bit producers still form adequate keys and that storage rounding loses the distinction needed for lookup. It predicts Δ ≤ 0 on the same records and that encoding the original producer's K more accurately gives at least as much rescue as passing the repaired producer's K through the low-bit codec. HybridQuant established its result with BF16 weights; this extension is the rival being tested.
  estimand: >-
    Δ = mean paired difference in greedy whole-record exact match between two intact 4B allocations at the same resident bytes, producer allocation minus cache allocation. Every fresh dictionary contributes once, including cases where both arms fail.
  poc: >-
    Develop on 2B synthetic calibration dictionaries. Freeze the format, batch size, 4K context, byte cap, packing rule and decode cap before generating 1,024 independent 4B verdict dictionaries. Give each dictionary a target and a distractor with the same adjacent field name, distinct preceding identifiers and distinct random values. Counterbalance positions and identities. Query immediately after prefill.
    From one low-bit base, spend the same increment either on GDN in_proj_qkv q/k rows or on full-attention K storage. Use native packed group increments and verify the byte match before scoring. Keep depthwise conv1d at BF16 in both arms, as in the published weight recipe. Hold attention W_q/W_k, GDN v rows, gates, cache V, recurrent codec and physical state-write schedule fixed. On development data compare feasible HybridQuant, GGA+PW, PACE and STEPQuant state configurations and HybridGDN-FLA's joint codec under the cap. Lock the strongest applicable comparator for the fresh verdict. Charge shared weights once and all request slots, packed scales, pivots, convolution history, residuals and windows at their actual resident sizes.
    For attribution, replay the two donors' pre-storage, post-RoPE K tensors through both K codecs. Use one recipient's V, recurrent state, convolution history and query processing in every replay. A same-donor, same-codec replay must reproduce its unpatched recipient. Score extracted whole values, preserving distractor identity and counting malformed answers as failures. With 1,024 paired items, approximate 95% half-width is 1.9 percentage points at 10% discordance or 2.7 at 20%. Plan 24–48 A100 GPU-hours including development, short-answer replays and verdict; verify throughput on the one-item smoke run.
  win_kill: >-
    Use zero as the decision boundary because both arms consume the same bytes. Advance a producer-aware allocation only if the paired 95% lower bound for Δ exceeds zero, the K-only transplant improves retrieval with the original low-bit codec, and the intact allocation beats the locked published comparator on the same verdict. A negative upper bound for Δ directs these bytes to stored K. An intact win without transplant rescue rejects the claimed K-mediated explanation. A transplant rescue without an intact win establishes a causal path but gives no reason to change the allocation. An interval spanning zero leaves the deployment choice unresolved.
```

