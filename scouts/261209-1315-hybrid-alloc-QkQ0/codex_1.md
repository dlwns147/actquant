```first_pass
first_pass:
  - question: "When low-bit weights make a hybrid model retrieve the wrong record, can the error come from a change in the mean key before RoPE? If so, one correction vector per attention head could change which weight and cache allocations are worth buying."
    source: "CarrierKV (arXiv:2611.26857, Observation 3) found that omitting the positional contribution of just the nine slowest rotary pairs raised the 32K perplexity penalty on Qwen3-4B from 0.199 to 0.456. Local Affine Quantization (arXiv:2612.03029, §§4–5, 7) independently separated the positional contribution from rounding errors on individual tokens. Both studies repair the cache representation of keys supplied by the model. Neither passage tests whether quantizing the weights has already changed the positional contribution before the cache receives a key."
    rival: "CarrierKV preserves the model's own mean key and spends cache bits on the token-specific residual. Local Affine Quantization supplies a stronger low-bit control: at two key bits, grouping across tokens beat the tested channel-grouped layouts on all three common-buffer comparisons. If residual coding explains the retrieval loss, restoring the low-bit model's residuals to high precision should recover more exact answers than substituting the reference model's mean. The competing prediction is directional: a weight-induced mean shift changes the target-versus-decoy logit difference by qᵀ(R_target − R_decoy)Δc/√d, even with perfect residual storage. Only rotary coordinates can produce this effect."
    test: "Develop on Qwen3.5-2B at batch 1 and 16K. On identical layer inputs, run the same full-attention key projection with reference weights and calibrated 3-bit AWQ+GPTQ weights. Estimate each head's mean difference after key normalization and before RoPE, on separate calibration text. Use paired prompts that exchange the positions of a target record and a plausible decoy while preserving their contents and the query position. Cross two interventions: substitute the reference mean at readout with residual codes held bit-identical, and restore only the token-specific residual with the low-bit mean held fixed. Include the joint restoration and a sign-reversed mean correction. The unit is a prompt pair. Score exact generated record IDs and check whether the signed target–decoy attention-logit change reverses as predicted on fixed queries. A mean-only rescue that follows the position exchange supports correcting each weight candidate before allocating cache bits. A residual-only rescue favors spending bytes on residual precision. Joint-only recovery gives no basis for a mean-only selector. Advance only the supported rule: lock its W/KV pick on 2B, then judge fresh 4B items against independently selected CarrierKV and token-grouped configurations at the same total resident bytes and search budget. Count weights, state, packed KV, scales, vectors and native buffers; keep the high-precision diagnostic arms out of the deployment comparison."
```

```searches
searches:
  - query: "joint weight KV cache quantization learned rotation key query separate rotations SpinQuant OSTQuant KV cache downstream ablation incoherence attention query key; 2026 weight KV quantization low bit hybrid shared rotation keys before RoPE learned bases weight cache incompatible deployment length rotation"
    where: "Web search of arXiv and indexed paper text"
    hits: ["arXiv:2405.16406 SpinQuant: LLM quantization with learned rotations", "arXiv:2611.26857 CarrierKV: An Edge LLM Accelerator with Positional Carrier Decomposition for Low-Bit KV Cache"]
    open: "CarrierKV gives a measurable positional term. Joint rotation results do not isolate a change in that term caused by weight quantization."
  - query: "KV cache channel pruning reconstruct dropped key channels positional bias mean RoPE residual key dimension pruning ThinK strongest compensating pruned channels long context"
    where: "Web search of arXiv and indexed paper text"
    hits: ["arXiv:2407.21018 ThinK: Thinner Key Cache by Query-Driven Pruning", "arXiv:2602.02599 RAP: KV-Cache Compression via RoPE-Aligned Pruning", "arXiv:2611.26857 CarrierKV"]
    open: "RoPE-aware pruning and positional reconstruction already exist. Neither establishes that a change of weight precision moves the carrier enough to reverse a record lookup."
  - query: "weight quantization key projection mean shift bias correction pre RoPE positional carrier quantized weights KV cache correct mean keys GPTQ bias correction Qwen hybrid"
    where: "Web search followed by arXiv full text"
    hits: ["arXiv:2612.03029 Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error", "arXiv:2611.26857 CarrierKV"]
    open: "The December paper supplies both a causal reconstruction control and a strong two-bit grouping comparator. Its reference is the native key produced by the same weights."
refs:
  - {id: "arXiv:2611.26857", title: "CarrierKV: An Edge LLM Accelerator with Positional Carrier Decomposition for Low-Bit KV Cache", url: "https://arxiv.org/html/2611.26857v1", checked: "2026-12-09"}
  - {id: "arXiv:2612.03029", title: "Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error", url: "https://arxiv.org/html/2612.03029v1", checked: "2026-12-09"}
papers:
  - id: "arXiv:2611.26857"
    title: "CarrierKV: An Edge LLM Accelerator with Positional Carrier Decomposition for Low-Bit KV Cache"
    date: "2026-11"
    result: "On Qwen3-4B at 32K, suppressing regeneration of the nine slowest rotary pairs raised the PG19 perplexity penalty from 0.199 to 0.456."
    assumption: "A per-head pre-RoPE mean captures a shared key component. Its contribution to each query–key score can be regenerated from position."
    endpoint: "PG19 perplexity increase at fixed key encoding, with selected positional contributions removed at readout."
    open: "Does changing the weights move this mean enough to change which record is retrieved, and does a calibration-estimated correction transfer to fresh prompts?"
    contradicts: ""
  - id: "arXiv:2612.03029"
    title: "Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error"
    date: "2026-12"
    result: "Across eight models, four-bit value quantization added at most 0.19 perplexity under the tested grids. At two key bits, token grouping gave lower loss on all three architectures in the common-native-buffer comparison."
    assumption: "Fitting both grids before substituting reconstructed coordinates separates errors on offset channels from errors on other channels sharing their range."
    endpoint: "Continuation loss and perplexity under key/value quantization, with coordinate substitutions for causal attribution."
    open: "Does correcting a mean shift introduced upstream by quantized weights still recover exact answers with the stronger token-grouped cache?"
    contradicts: ""
```