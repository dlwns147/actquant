```gaps
gaps: []
```

**Withdrawn first-pass entry — using RoPE-origin sensitivity to select a joint allocation.** The proposed repair has an identification problem. Replacing shifted keys with rotated copies of the origin-zero compressed keys can return the model to its origin-zero answer even when that answer is wrong. Conversely, an allocation that consistently retrieves the wrong record can earn a perfect stability score. Both a harmful cache error and harmless variation across origins therefore predict a successful repair. The first-token control helps locate the variation, but the repair gives no directional prediction for which allocation wins on ordinary-origin accuracy.

E-0035 makes that distinction consequential. With the value parser, skipped-position calibration raised rank correlation from 0.644 to 0.862, yet the best of eight allocations had only **one more correct answer in 128** than the ordinary pick. The selected gain was +0.78 percentage points [−4.98, +6.63]. That is the observed headroom on those items. The failed scorer audit limits what it establishes about the population. Moreover, skipping positions changes distances *between* chunks, whereas shifting the origin preserves every relative distance. E-0035 therefore weakens the case for adopting the selector while leaving the proposed numerical mechanism unresolved. [PoSE](https://arxiv.org/abs/2309.10400)

E-0036 and E-0037 do not supply the missing prediction. Their endpoints are continuation attention-output error. E-0037’s transfer ratio of 0.998 despite 75–90% mask overlap also has a published explanation: channel importance can be sufficiently stable for a static mask to perform well across documents. LeanK reports 81.57 accuracy for a static norm mask versus 80.56 for dynamic ThinK at 60% pruning in its Llama-3.1-8B-Instruct comparison. PM-KVQ supplies a separate explanation for benefits from positional calibration through improved coverage of low-frequency rotary channels. Neither result establishes that origin sensitivity ranks intact allocations by answer correctness. [LeanK, Figure 1](https://aclanthology.org/2025.emnlp-main.1584.pdf) · [PM-KVQ](https://arxiv.org/abs/2505.18610v2)

**Unverified evidence.** The observation sheet provides no paired origin-zero and shifted answer identities for the same allocations, and no count of ordinary-origin errors corrected by the proposed repair. I found no paper reporting that comparison at matched resident memory for joint weight, KV and ThinK allocation.

```searches
searches:
  - query: "PoSE efficient context window extension skipping positional indices relative distances long context paper 2k 128k"
    where: "arXiv and ICLR proceedings"
    hits: ["arXiv:2309.10400 PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training"]
    open: "PoSE changes relative distances across chunks during training. It leaves selection by a common origin shift untested."
  - query: "LeanK ThinK static dynamic key mask accuracy 84.38 80.56 81.57 query channel transfer RULER"
    where: "ACL Anthology"
    hits: ["2025.emnlp-main.1584 LeanK: Learnable K Cache Channel Pruning for Efficient Decoding"]
    open: "Static channel importance explains why a mask can transfer. It leaves open whether mask disagreements change which intact allocation produces correct answers."
  - query: "LLM KV cache quantization RoPE absolute position origin shift retrieval accuracy mixed precision allocation phase offset calibration rank stability quantized retrieval answers"
    where: "arXiv"
    hits: ["arXiv:2505.18610 PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs", "arXiv:2612.03029 Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error (already recorded in stage 1)"]
    open: "Positional calibration and cache rounding each have published mechanisms. The retrieved papers supply no direction for the difference in ordinary-origin answer accuracy between two allocations ranked by shift stability."
refs:
  - {id: "arXiv:2309.10400", title: "PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training", url: "https://arxiv.org/abs/2309.10400", checked: "2026-12-08"}
  - {id: "2025.emnlp-main.1584", title: "LeanK: Learnable K Cache Channel Pruning for Efficient Decoding", url: "https://aclanthology.org/2025.emnlp-main.1584/", checked: "2026-12-08"}
  - {id: "arXiv:2505.18610v2", title: "PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs", url: "https://arxiv.org/abs/2505.18610v2", checked: "2026-12-08"}
papers:
  - id: "arXiv:2309.10400"
    title: "PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training"
    date: "2023-09"
    result: "The authors extended LLaMA to a 128K context using 2K-token training examples."
    assumption: "Distinct offsets on chunks expose the model to long relative distances within short training examples."
    endpoint: "Long-context performance after context-extension training."
    open: "Whether any positional perturbation selects a better deployed compression allocation."
    contradicts: ""
  - id: "2025.emnlp-main.1584"
    title: "LeanK: Learnable K Cache Channel Pruning for Efficient Decoding"
    date: "2025-11"
    result: "At 60% pruning, Figure 1 reports 81.57 accuracy for static norm selection, 80.56 for dynamic ThinK and 84.38 for the original Llama-3.1-8B-Instruct."
    assumption: "Some key channels retain their relative importance across inputs and context lengths."
    endpoint: "Long-context task accuracy at fixed pruning ratio."
    open: "Whether channels on which masks disagree mediate answer errors under joint weight and KV quantization."
    contradicts: ""
  - id: "arXiv:2505.18610v2"
    title: "PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs"
    date: "2026-07"
    result: "The revised paper reports up to 8% higher reasoning benchmark performance at matched memory across experiments on 7B–70B models. The full method combines progressive quantization, block allocation and positional calibration."
    assumption: "Short calibration contexts undersample low-frequency rotary channels, and errors can accumulate during long decoding."
    endpoint: "Reasoning benchmark performance at a fixed cache memory budget."
    open: "The full-method gain does not quantify the value of common-origin shifts for selecting a joint allocation."
    contradicts: ""
```