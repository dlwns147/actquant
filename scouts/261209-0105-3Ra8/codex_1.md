```first_pass
first_pass:
  - question: "When a hybrid retrieves the wrong record, does the next byte buy more exact answers by preserving the stored KV entry or by preserving the weights and recurrent state that construct its key? Does that choice reverse as the context grows?"
    source: "E-0047 (feasibility, unaudited): on 200 synthetic lookups at 4K–16K, Qwen3.5-4B returned a whole wrong record on 5.0% of lookups with 2-bit KV and 3.0% with 4-bit state writeback. These were different interventions at different costs. arXiv:2612.01267 §2 and Appendix C.4 supply the missing distinction: upstream recurrent layers assemble keys before attention matches them, and the authors separately demonstrate losses from encoding the assembled KV."
    rival: "The strongest storage-side account is arXiv:2611.38968 §6.6. On Qwen3.5-4B at 4K/16K, 2-bit KV reduced exact retrieval to 94%/92%, while 4-bit state retained 96%/100%. Its prediction for the same lookup endpoint is that improving KV storage will rescue more wrong records. The competing prediction is that a correctly stored but incorrectly assembled key will still retrieve the wrong record. Preserving its producer has a fixed resident cost at batch one, while improving stored keys costs more as context grows. This gives a reason for an allocation crossover, but does not establish one."
    test: "Use paired associative lookups at 4K and 16K, holding the records, queried binding, distractor count and distance from target to query fixed while adding irrelevant prefix text. On Qwen3.5-2B, cross two diagnostic interventions: regenerate pre-storage keys with higher-precision upstream GDN weights or state writeback, and re-encode the original keys at higher precision. Transplant only the resulting keys into the same decode run, keeping values, queries and final recurrent state fixed. Score exact generated record identity per prompt, including regressions as well as rescues. Use separate calibration prompts to lock deployable whole-model allocations that spend the same extra bytes on producer weights, state or KV at each length. Give the comparators the same weight quantizer and calibration allowance, including the published joint Ruiz codec and the KV/state error-feedback policy. Match actual batch-one resident bytes for packed weights, KV, state, scales, means, pivots, bases and live residual buffers. Judge the locked picks on fresh paired Qwen3.5-4B prompts. A producer-side rescue plus a positive paired accuracy advantage over the best comparator at 16K supports allocating to key construction there. A reversal requires opposite-signed advantages at 4K and 16K. Storage-only rescue favors the KV policy; rescue without a deployed accuracy gain establishes a causal pathway but gives no reason to change allocation."
```

```searches
searches:
  - query: "Qwen3.5 hybrid quantization weights KV cache recurrent state joint mixed precision allocation Gated DeltaNet retrieval quantization hybrid 2026"
    where: "Web search, then arXiv abstract and full text"
    hits: ["arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", "arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models", "arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual"]
    open: "The joint study already explains the direction of E-0047. Split-prefill identifies where the completed record resides. Neither intervention prices the precision needed to construct the record before it enters KV."
  - query: "Gated DeltaNet gradient guided allocation GGA recurrent state quantization pivots reasoning snapshots paper"
    where: "Web search, then arXiv abstract"
    hits: ["arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows"]
    open: "Audited E-0049 reverses the nominal-byte trace-NLL result when pivots are charged, but removing pivots reverses it again. E-0050 independently favors GGA over direction-loss allocation on final answers. Neither result establishes an equal-byte answer-accuracy advantage for moving capacity out of state."
  - query: "LLM joint weight KV mixed precision allocation context length KVTuner weight cache projections retrieval weight quantization hybrid W KV state jointly 2026 arxiv"
    where: "Web search across arXiv and proceedings"
    hits: ["arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", "arXiv:2605.06675 RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory"]
    open: "The direct hybrid comparator jointly changes the two inference memories. The KV-only allocation result does not adjudicate spending the same bytes on the weights that produce the keys."
  - query: "hybrid language models recurrent layers prefill build keys upstream attention cache retrieval information routing Gated DeltaNet causal patching retrieval KV formation weight quantization"
    where: "Web search, then arXiv full text, especially §2 and Appendix C.4"
    hits: ["arXiv:2612.01267 How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?", "arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models"]
    open: "Key assembly is already demonstrated, and joint state/KV compression is already tested. The outstanding prediction is whether preserving assembly beats preserving storage on exact record identity at the same total resident bytes."

refs:
  - {id: "arXiv:2612.01267", title: "How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?", url: "https://arxiv.org/html/2612.01267v1", checked: "2026-12-09"}
  - {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", checked: "2026-12-09"}
  - {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://arxiv.org/abs/2609.04434", checked: "2026-12-09"}
  - {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/abs/2610.39931", checked: "2026-12-09"}
  - {id: "arXiv:2612.02307", title: "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", url: "https://arxiv.org/abs/2612.02307", checked: "2026-12-09"}

papers:
  - id: "arXiv:2612.01267"
    title: "How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?"
    date: "2026-12"
    result: "Recurrent layers assemble target keys in associative recall. On Qwen3.5-4B, holding Ruiz-INT8 state fixed, centered bilateral Ruiz 2-bit KV achieved 92.48% top-1 agreement at 22.6 MiB versus 90.55% for KIVI at 22.4 MiB."
    assumption: "The joint codec comparison uses fixed model weights and a 64-token chunk protocol."
    endpoint: "Key-binding ablations on associative recall; separately, next-token agreement on 55,296 fixed token positions for 4B."
    open: "Whether precision spent before KV storage prevents more generated wrong-record answers per byte than a stronger KV codec."
    contradicts: ""
  - id: "arXiv:2611.38968"
    title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"
    date: "2026-11"
    result: "Qwen3.5-4B scored 100% exact retrieval at both 4K and 16K with 4-bit KV, falling to 94% and 92% with 2-bit KV. On GSM8K, 4-bit KV plus 6-bit state and error feedback scored 55.5% using 32% of the BF16 cache."
    assumption: "The budget being varied covers inference memories; weight precision is fixed."
    endpoint: "Needle retrieval on 50 prompts per length and GSM8K answer accuracy on 200 problems."
    open: "Whether retrieval remains KV-limited when projection weights compete for the same bytes."
    contradicts: ""
  - id: "arXiv:2609.04434"
    title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models"
    date: "2026-09"
    result: "KV-only decoding retained 64–98% of full retrieval accuracy. Recurrent-only decoding fell to zero. Swapping caches across contexts made retrieved values follow the KV donor."
    assumption: "Both donor memories have already been constructed at the time of intervention."
    endpoint: "Generated answer identity after split-prefill or cache swaps on Qwen3.5 and Falcon-H1."
    open: "A post-prefill swap cannot determine which upstream computations were necessary to construct the donated KV."
    contradicts: ""
  - id: "arXiv:2610.39931"
    title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows"
    date: "2026-10"
    result: "GGA alone improved the seven-task mean over STEPQuant@4 by 19.48 points on Qwen3.5-4B and 29.84 on 9B. Adding an eight-step pure-write window brought the means to 69.83% and 78.63%."
    assumption: "Future-loss gradients and snapshot residuals guide state-head allocation; recent writes can occupy a separate FP8 buffer."
    endpoint: "Seven-task scores and generation lengths on 4B and 9B."
    open: "Whether its state allocation or write buffer is the best use of those bytes when weights and attention KV can also change."
    contradicts: ""
  - id: "arXiv:2612.02307"
    title: "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual"
    date: "2026-12"
    result: "At batch one on Qwen3.5-4B, Plane compressed recurrent state 7.21×, scoring 0.04 points below dense on RULER and 0.12 below on LongBench. On 2B at batch eight, INT8 packing achieved 9.17× including bases and scales."
    assumption: "Frozen weights and a calibrated shared value basis allow each request to keep a smaller adaptive residual."
    endpoint: "Persistent state storage and RULER/LongBench scores under 4K prompt budgets."
    open: "Whether reallocating the released bytes to upstream weights or KV changes exact retrieval at longer contexts."
    contradicts: ""
```