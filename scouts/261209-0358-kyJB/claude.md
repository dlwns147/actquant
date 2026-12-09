I've read the observations and checked two leads. Writing up the final answer now.

## Stage 2

**First-pass entries I dropped:**
- **Entry 2 (teacher-forced vs rollout sensitivity scores) is dropped.** Our observations break it. The archive line (12-02) says roughly 100 fidelity-to-FP16 readings on prose all rank the knapsack below s0le at caps where the knapsack wins. E-0019 shows the knapsack is the one *farther* from FP16. A rollout-fidelity score would just be reading 101 of the same kind. E-0051 adds that free-running outputs differ on 20–30% of json_kv items at equal accuracy, so rollout divergence is largely chaotic branching rather than signal. E-0050 shows the trace-NLL-based state scores also fail to move accuracy.
- **Entry 3 (layer-0 dominance: key coherence vs half-life) is dropped.** It would be a gap with one source, about *state* rounding. A gradient-weighted state allocation (GGA/ACC, E-0049/E-0050) would already pick up a dominant layer 0, so the explanation would not change any allocation. On the weight side it reduces to yet another per-layer score.

**What survives:** Entry 1 survives in a changed form. The stage-2 search also found a new mechanism, the write-sink-cancel pathway in arXiv:2608.12149. Together they turn "which weights set retrieval in a hybrid" into a question that a test can decide.

```gaps
gaps:
- title: "Does hybrid retrieval depend on the weights that write the pre-attention spike, not on attention W_q/W_k?"
  root_question: "In a GDN+attention hybrid under weight rounding, is long-context retrieval accuracy set by the GDN-layer weights that write the pre-attention massive-activation spike (which full attention turns into a sink), rather than by the attention query/key weights that set retrieval in dense transformers?"
  contribution: "If it wins: in hybrid LLMs, retrieval under weight quantization depends on a handful of GDN out_proj/MLP tensors directly upstream of each attention layer, not on the attention projections. Byte-capped allocators (Nemotron-style sensitivity search, KL lens, community builds that keep GDN or attention at FP8) would protect those few tensors instead of whole layer types."
  source_type: "bridge (our observation x a paper's account)"
  source: "arXiv:2608.12149: pre-attention spikes sit in the linear layer just before each full-attention layer (sink alignment 99.4-100%); deleting the 4 largest spike coordinates cuts the 10-task mean from 51.63% to 29.43%, with retrieval hit hardest; no quantization studied. Removing it removes the hypothesis. E-0056 / E-0044 (Qwen3-8B, audit pass): FP16 W_q/W_k of 16 retrieval heads recover 0.485 of copy divergences vs 0.215 for random heads, and all W_q/W_k recover 0.60-0.67. This is the rival transferred to hybrids; removing it leaves no strong rival and no byte-matched W_q/W_k arm. arXiv:2609.04098: out_proj has the largest single-projection output error (12.7%), measured by layer-output error, not by layer position. This supplies the position-blind null arm (random-layer out_proj); without it the null would be a strawman."
  first_pass: "Comes from entry 1. The second source (E-0056/E-0044) supplied a measured rival: in transformers, retrieval rests on attention W_q/W_k. E-0047 showed hybrid retrieval failures are whole wrong records bounded by the attention side, which made a GDN-key-row-only mechanism unlikely to be the main pathway. Searching for a GDN-side pathway that feeds attention found arXiv:2608.12149."
  thesis: "T-4 with T-1: which layer types set accuracy per benchmark under a byte cap"
  hypothesis: "Write-sink-cancel: the GDN-layer projection writing the spike (out_proj or MLP down_proj of the layer just before each attention layer) must keep the spike's size and direction for the attention sink to form. Rounding those rows distorts the sink, which spreads attention mass and causes wrong-record retrieval. Prediction at matched bytes: an 8-bit restore of the spike-writing tensors in the ~6 pre-attention layers recovers >=0.15 more of the retrieval gap than an equal-byte restore of attention W_q/W_k, and >=0.15 more than equal-byte out_proj restores in random non-pre-attention GDN layers. GSM8K recovery differs between arms by less than 2 pp. Mediator: the arm's recovery tracks the relative error of the top-4 spike coordinates and the sink attention mass."
  rival: "Attention W_q/W_k (our E-0056/E-0044, transferred to hybrids): retrieval depends on query-key matching, so the W_q/W_k restore recovers the most and the spike-writer restore recovers about as much as random out_proj. Position-blind sensitivity (arXiv:2609.04098, KL lens arXiv:2604.13440): sensitivity follows projection type and output error, not position relative to attention, so pre-attention and random-layer out_proj restores recover the same."
  estimand: "Recovery fraction on RULER MK-NIAH at 16K, (acc_arm - acc_base)/(acc_ref - acc_base), for the spike-writer restore minus the equal-byte attention W_q/W_k restore (paired over items)"
  poc: "Qwen3.5-2B (layout assumed to be 3:1 with ~6 attention layers, unverified). Base: all linear weights 3-bit group-128 GPTQ; ref: all 8-bit. Equal-byte 8-bit restore arms: (1) out_proj of the pre-attention GDN layers; (2) MLP down_proj of the same layers (to locate the writer); (3) attention q_proj/k_proj; (4) out_proj of position-matched random non-pre-attention GDN layers (3 draws). 400 RULER MK-NIAH items at 16K plus 300 GSM8K items, greedy, value-extracting parser (E-0035 lesson). Paired bootstrap SE on the recovery difference is about 0.05 when the base-to-ref gap is >=10 pp. Logs the spike top-4 coordinate error and sink mass per arm. About 7 arms x 700 generations: about 6-10 GPU-hours on one 80 GB GPU."
  win_kill: "Precondition: the base-to-ref retrieval gap must be >=10 pp, or the base drops to 2.5-bit. E-0047 suggests hybrids lose little retrieval, so this may fail, and then T-4 retrieval allocation in hybrids is moot. Win: arm 1 or 2 beats both arm 3 and arm 4 by >=0.15 recovery (3 SE), the GSM8K difference is <2 pp, and recovery correlates with spike error. Allocators then spend retrieval bytes on the spike writers, and the published layer-type rankings are wrong for retrieval. Kill: arm 1 or 2 is no better than arm 4. The sink pathway then is not a weight-precision bottleneck, and if arm 3 wins, the transformer W_q/W_k result carries over to hybrids, so the attention-side allocation stands."
- title: "When the erase and write share one rounded key, does retrieval error grow with the number of stored pairs?"
  root_question: "When GDN key rows are rounded, does the shared erase/write key leave residual interference that grows with the number of stored associations (load), or does the delta rule bound the error at a load-independent plateau?"
  contribution: "If it wins: weight-rounding error in delta-rule mixers grows with memory load, not position. The 'GDN survives 4-bit' account holds only at low load, and the k rows of in_proj_qkv need bits that the q and v rows do not, for multi-key retrieval only. This argues for the decoupled keys of GDN-2 as a quantization-robustness property."
  source_type: "lit-lit (papers disagree)"
  source: "arXiv:2609.04098: the delta rule bounds state error at a ~12.6% plateau over 32K tokens; q/k/v are pooled; RULER NIAH saturated at 100; no load sweep. Removing it removes the rival. arXiv:2605.22791: leaves open which operation in pretrained GDN fails when its shared key projection is rounded. Removing it removes the motivation for separating k from v and q, but the test is unchanged. E-0047 (feasibility, no audit): hybrid retrieval errors are whole wrong records, and 4-bit state writeback causes only 0.030 / 0.005 of them. This sets the second rival, that retrieval is attention-bounded and GDN-side errors do not matter at any load; removing it removes the arm comparison with attention."
  first_pass: "Entry 1. The second source added the attention-bounded rival (E-0047, consistent with arXiv:2611.38968's finding that NIAH is bounded by the KV cache). It is now the second gap because a whole-wrong-record failure pattern favours attention-side causes."
  thesis: "T-4: which layer types set accuracy on retrieval vs reasoning"
  hypothesis: "With key-direction error epsilon, the erase misses a fraction of order epsilon^2 of each old association. For N stored pairs the residual interference grows like N*epsilon^2 until the gates decay it. Prediction: k-only rounding (3-bit) loses more MK-NIAH accuracy as pairs rise from 1 to 64 at fixed 16K, with a loss slope >=3x that of v-only and q-only rounding at matched bytes."
  rival: "Erasure plateau (arXiv:2609.04098): the k-only, q-only and v-only loss curves are flat in N and similar. Attention-bounded retrieval (E-0047, arXiv:2611.38968): all GDN-row arms lose <2 pp at every N."
  estimand: "Slope of MK-NIAH accuracy loss vs log2(pairs) for k-only minus v-only rounding (pp per doubling)"
  poc: "Qwen3.5-2B. Arms: k-rows only, q-rows only, v-rows only of all GDN in_proj_qkv at 3-bit (equal bytes), rest BF16, plus BF16 ref. RULER MK-NIAH/MV-NIAH at 16K with 1, 4, 16, 64 pairs, 200 items per cell: 3,200 generations. SE on the slope difference is about 1 pp per doubling. About 4-6 GPU-hours."
  win_kill: "Win: k-minus-v slope >=3 pp per doubling (3 SE) and the BF16 curve stays flat. GDN k rows then get retrieval bytes, and the 'GDN survives 4-bit' claim is restricted to low load. Kill: all slopes within 1 pp and losses <2 pp. The delta-rule rounding is then harmless to retrieval at any load, and GDN in_proj bytes can be cut for retrieval benchmarks."
```

```searches
searches:
- {query: "hybrid linear attention model retrieval performed by full attention layers ablation Gated DeltaNet layers needle retrieval mechanism 2026", where: "web / arXiv", hits: ["arXiv:2608.12149 Massive Activations in Hybrid Linear Attention Large Language Models: Pre-Attention Spikes and Inter-Spike Plateaus", "arXiv:2609.38530 Shifting Mechanisms: How Positional Encoding Choice Shapes In-Context Retrieval", "arXiv:2507.06457 A Systematic Analysis of Hybrid Linear Attention"], open: "No layer-wise ablation of which layers retrieve in Qwen3.5; no quantization link to spikes or sinks"}
- {query: "first layer Gated DeltaNet quantization sensitivity key collinearity delta rule conditioning error amplification", where: "web / arXiv", hits: ["arXiv:2602.04852 The Key to State Reduction in Linear Attention: A Rank-based Perspective", "arXiv:2606.04048 Unlocking Feature Learning in Gated Delta Networks at Scale"], open: "Low-rank state raises sensitivity to query noise; not tested under weight or state quantization; nothing on layer 0"}
refs:
- {id: "arXiv:2608.12149", title: "Massive Activations in Hybrid Linear Attention Large Language Models: Pre-Attention Spikes and Inter-Spike Plateaus", url: "https://arxiv.org/html/2608.12149", checked: "2026-12-09"}
- {id: "arXiv:2609.38530", title: "Shifting Mechanisms: How Positional Encoding Choice Shapes In-Context Retrieval", url: "https://arxiv.org/pdf/2609.38530", checked: "2026-12-09"}
- {id: "arXiv:2602.04852", title: "The Key to State Reduction in Linear Attention: A Rank-based Perspective", url: "https://arxiv.org/html/2602.04852v1", checked: "2026-12-09"}
papers:
- {id: "arXiv:2608.12149", title: "Massive Activations in Hybrid Linear Attention Large Language Models: Pre-Attention Spikes and Inter-Spike Plateaus", date: "2026-08", result: "Spikes sit in the linear layer just before full attention (sink alignment 99.4-100% at 12:1). Deleting the top-4 spike coordinates drops the 10-task mean 51.63% -> 29.43%, with retrieval hit hardest. Connecting spikes into plateaus raises retrieval 35.28% -> 37.08%. Plateau retention for 1.3B GDN is 18.4% (12:1) to 77.8% (3:1)", assumption: "Write-sink-cancel mechanism; checked on frozen checkpoints including Qwen3.5", endpoint: "10-task accuracy, retrieval mean; activation statistics on GDN/other hybrids", open: "Quantization not studied; which tensor writes the spike; cancellation depth", contradicts: ""}
```

**Evidence I could not verify:**
- arXiv:2609.38530: the PDF would not parse, so I have no content beyond its title.
- arXiv:2608.12149: I read only the first 100K characters. I don't know whether the spike writer is out_proj or the MLP, so the PoC includes both arms.
- Qwen3.5-2B: the 3:1 layout with about 6 attention layers is assumed, not checked.
- arXiv:2604.13440: I saw only the abstract.
- E-0047 is feasibility-only, with no audit.

Sources:
- [arXiv:2608.12149](https://arxiv.org/html/2608.12149)
- [arXiv:2609.38530](https://arxiv.org/pdf/2609.38530)
- [arXiv:2507.06457](https://arxiv.org/html/2507.06457v2)
- [arXiv:2605.22791](https://arxiv.org/html/2605.22791)
- [arXiv:2602.04852](https://arxiv.org/html/2602.04852v1)
- [arXiv:2606.04048](https://huggingface.co/papers/2606.04048.md)
- [arXiv:2609.04098](https://arxiv.org/abs/2609.04098)
- [arXiv:2510.20787](https://arxiv.org/pdf/2510.20787)
