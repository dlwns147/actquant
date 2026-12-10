```first_pass
first_pass:
  - question: "Can protecting recurrent precision while a hybrid model writes source keys improve long-context retrieval more than spending the same bytes on the attention cache that stores those keys? This tests hybrid frontier rows 1 (HybridQuant) and 4 (Plane)."
    source: "arXiv:2612.01267, Fig. 4 and the source-key interventions. Removing low-energy recurrent modes damaged multi-hop retrieval, and recurrent layers helped construct source keys. arXiv:2612.02307, §4.1, provides the strongest counterexample: Plane retains an adaptive residual and loses only 0.04 RULER points on Qwen3.5-4B at 4K. The unresolved issue is whether a deployed state codec actually damages the keys enough to reverse the preferred allocation."
    rival: "HybridQuant identifies attention KV as the retrieval bottleneck. Combined with Plane’s result, that account predicts that, at the same peak, retaining finer KV codes should recover at least as many exact answers as protecting recurrent writes. The competing prediction is specific to records whose identity depends on an earlier cue: their source key can already encode the wrong identity before KV rounding begins."
    test: "Start on Qwen3.5-2B with paired 16K prompts containing the same two records and values. Swap an earlier cue so that the correct record switches, and include a control with the cue repeated locally. On identical prompt tokens, generate source keys once with Plane and once with dense recurrent state, using the same quantized weights. In the Plane run replace only the two records’ keys, encoded through the same KV codec, and leave values, query-time state and convolution history intact. Compare against replacing only values and against storing the original keys more precisely. Score each prompt pair by whether both generated answers are exact. Selective rescue by dense-written keys on distant-cue pairs supports a recurrent write bottleneck. Rescue by finer storage favors KV allocation. Failure of both repairs leaves the loss unattributed. Advance only a selective rescue to a 4B verdict: compare recurrent protection during prefill against finer resident KV, HybridQuant, grid and knapsack at the same measured whole-model peak, batch and sequence limits. Count the prefill workspace and state conversion peak. Require gains on held-out retrieval and generated reasoning accuracy before claiming a joint-allocation win."
```

```searches
searches:
  - query: "after:2026-12-09 Qwen hybrid recurrent state compression weight quantization shared value basis attention cache joint allocation long reasoning"
    where: "Web search of arXiv and implementation records"
    hits: []
    open: "No post-refresh paper located that tests whether the source of a key changes the equal-peak allocation verdict."
  - query: "Plane shared value basis recurrent state Qwen quantized weight checkpoint basis transfer calibration subspace quantization hybrid reasoning"
    where: "Web search of arXiv papers and indexed PDFs"
    hits: ["arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"]
    open: "Plane fits a separate basis per checkpoint. Neither located comparison independently varies source-key construction and storage."
  - query: "hybrid language models weak singular modes state energy truncation source keys targeted rescue retrieval Plane readout energy weak modes Qwen3.5 compressed state prefill"
    where: "Web search of arXiv papers and indexed PDFs"
    hits: ["arXiv:2612.01267 How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?", "arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models"]
    open: "Source-key construction and answer-time cache swaps establish complementary facts. Neither establishes that replacing source keys repairs the exact answers lost under Plane."
refs:
  - {id: "arXiv:2612.01267", title: "How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?", url: "https://arxiv.org/abs/2612.01267", checked: "2026-12-10"}
  - {id: "arXiv:2612.02307", title: "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", url: "https://arxiv.org/abs/2612.02307", checked: "2026-12-10"}
  - {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/abs/2611.38968", checked: "2026-12-10"}
  - {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://arxiv.org/abs/2609.04434", checked: "2026-12-10"}
papers: []
```