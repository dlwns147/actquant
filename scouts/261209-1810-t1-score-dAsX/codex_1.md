```first_pass
first_pass:
  - question: "When a compressed model answers a RAG question correctly, is the supplied evidence still controlling its answer, or has recall from the weights taken over? Can that distinction predict which joint W/KV allocation wins when the supplied evidence changes?"
    source: "ACL:2026.groundlm-1.38, abstract: with INT4 document caches, over 90% of changes in judged faithfulness were negative, including losses on questions still answered correctly. The audit leaves the source of those correct answers unresolved. DOI:10.1007/s10791-026-10580-5, Qwen2.5-7B precision sweep: lowering weight precision weakened closed-book recall while preserving the rate of following a conflicting passage. Together these results motivate a directional prediction specific to which component gets the bytes."
    rival: "ACL:2026.groundlm-1.16 supplies the strongest alternative. Across seven weight precisions, lost faithful answers became off-target responses. The original answer never became more frequent. Extended to joint compression, this account predicts that degrading the cache can reduce evidence-following without selectively increasing answers independently recalled by that model. A shift toward recall predicts that reducing cache precision at fixed W makes that specific answer more frequent, and that weakening W attenuates the increase on facts the model consequently forgets."
    test: "Use a 2×2 diagnostic on Qwen3-8B at 16K. Cross two independently chosen AWQ weight plans with two cache plans, hold pruning fixed, and match deployed bytes on the diagonal that trades W against KV. For each non-verdict calibration question, record the closed-book answer under each weight plan. Then generate freely on three otherwise identical documents: one supports the original fact and two substitute distinct, plausible answers of matched token length in every support span. Counterbalance substitute identities across questions. The unit is the question with all its versions. For each allocation report the fraction tracking both substitutions, the fraction repeating its own closed-book answer on both, and the fraction producing other answers. Retain generated tokens and answer logits. The decisive contrast is the change in closed-book repetitions when only KV worsens, paired within question, and whether that change disappears specifically when lowering W removes that recalled fact. A rise in unrelated errors supports the off-target account. A selective return to the recalled answer supports scoring intact allocations by the fraction tracking both substitutions. Advance that score only if, at matched scoring GPU time, it orders fresh allocations better than direct calibration QA accuracy on held-out KILT task accuracy, reported per task. Lock picks before fresh verdicts at 5.155 and 5.762 GiB against unchanged grid and knapsack. If the causal contrast holds but the ranking fails, retain the grounding diagnosis and reject the allocation score."
```

```searches
searches:
  - query: "quantization LLM context faithfulness parametric knowledge conflict quantized KV cache counterfactual answers memory context 2026 context faithfulness quantization RAG prior"
    where: "ACL Anthology, Springer Nature, arXiv"
    hits: ["ACL:2026.groundlm-1.38 Faithfulness Is Not Free: Auditing Offline KV-Cache Quantization in Retrieval-Augmented Generation", "DOI:10.1007/s10791-026-10580-5 PRISM a diagnostic framework for parametric recall degradation in quantized large language models"]
    open: "The cache audit scores support for an answer. PRISM measures recall and response to conflicting evidence. Neither result identifies whether a correct answer switches source as bytes move between weights and cache."
  - query: "site:aclanthology.org groundlm \"Weight quantization\" contextual faithfulness memorized priors order reversals quantization"
    where: "ACL Anthology"
    hits: ["ACL:2026.groundlm-1.16 Does Quantization Erode Grounding? A Faithfulness Audit of On-Device LLM Compression"]
    open: "This direct counterfactual test found off-target errors under weight compression. It leaves a selective return to closed-book answers under cache compression as a falsifiable rival."
  - query: "in context learning label flipping natural labels override semantic priors label following heads logit lens intervention flip mapping few shot classification quantization"
    where: "arXiv, OpenReview"
    hits: ["arXiv:2511.21038 Semantic Anchors in In-Context Learning: Why Small LLMs Cannot Flip Their Labels", "arXiv:2303.03846 Larger language models do in-context learning differently"]
    open: "Label inversion already has direct prior art. The search did not establish a separate allocation question with a discriminating endpoint."
  - query: "2026 label semantics in-context learning flipped labels permutation heads task vectors label mapping intervention semantic priors December classification compress KV"
    where: "Web search across arXiv and OpenReview"
    hits: ["arXiv:2511.21038 Semantic Anchors in In-Context Learning: Why Small LLMs Cannot Flip Their Labels"]
    open: "No verified recent comparison in the returned results isolated a joint W/KV effect on label mapping."

refs:
  - {id: "ACL:2026.groundlm-1.38", title: "Faithfulness Is Not Free: Auditing Offline KV-Cache Quantization in Retrieval-Augmented Generation", url: "https://aclanthology.org/2026.groundlm-1.38/", checked: "2026-12-09"}
  - {id: "DOI:10.1007/s10791-026-10580-5", title: "PRISM a diagnostic framework for parametric recall degradation in quantized large language models", url: "https://link.springer.com/article/10.1007/s10791-026-10580-5", checked: "2026-12-09"}
  - {id: "ACL:2026.groundlm-1.16", title: "Does Quantization Erode Grounding? A Faithfulness Audit of On-Device LLM Compression", url: "https://aclanthology.org/2026.groundlm-1.16/", checked: "2026-12-09"}
  - {id: "arXiv:2511.21038", title: "Semantic Anchors in In-Context Learning: Why Small LLMs Cannot Flip Their Labels", url: "https://arxiv.org/abs/2511.21038", checked: "2026-12-09"}
  - {id: "arXiv:2303.03846", title: "Larger language models do in-context learning differently", url: "https://arxiv.org/abs/2303.03846", checked: "2026-12-09"}

papers:
  - id: "ACL:2026.groundlm-1.38"
    title: "Faithfulness Is Not Free: Auditing Offline KV-Cache Quantization in Retrieval-Augmented Generation"
    date: "2026-10"
    result: "On Qwen2.5-7B-Instruct, INT8 offline caches largely preserved accuracy and faithfulness. With INT4, over 90% of faithfulness flips were negative. Losses grew with retrieval noise and depth."
    assumption: "A hallucination detector, entailment model and LLM judge can assess support in retrieved text."
    endpoint: "Answer accuracy and judged faithfulness on RGB and HotpotQA, including answers that remain correct."
    open: "An answer can agree with both the passage and model memory. Its source remains unidentified until the evidence changes."
    contradicts: ""
  - id: "DOI:10.1007/s10791-026-10580-5"
    title: "PRISM a diagnostic framework for parametric recall degradation in quantized large language models"
    date: "2026-10"
    result: "On Qwen2.5-7B, reducing weight precision from six to two bits lowered closed-book accuracy from 1.00 to 0.88 while the rate of following conflicting evidence held up."
    assumption: "Closed-book generation measures availability of a stored fact. A conflicting passage tests whether its replacement can control the answer."
    endpoint: "Per-question open-ended factual recall and counterfactual passage-following."
    open: "Whether cache degradation redirects a generated answer toward a fact still available at the deployed weight precision."
    contradicts: ""
  - id: "ACL:2026.groundlm-1.16"
    title: "Does Quantization Erode Grounding? A Faithfulness Audit of On-Device LLM Compression"
    date: "2026-10"
    result: "On 300 SQuAD-derived items, faithfulness was stable from 16 to five bits. Declines appeared at four bits on Llama and three on Qwen. Original-answer frequency did not rise at any precision."
    assumption: "Aligned, conflicting and unanswerable contexts distinguish several destinations for a lost faithful answer."
    endpoint: "Generated answer category on each item across three prompt templates, with uncertainty clustered by item."
    open: "The original dataset answer may differ from the answer a particular quantized model independently recalls. The study varies weight precision."
    contradicts: ""
  - id: "arXiv:2511.21038"
    title: "Semantic Anchors in In-Context Learning: Why Small LLMs Cannot Flip Their Labels"
    date: "2025-11"
    result: "Across eight tasks and eight models of 1–12B parameters, the authors report zero semantic override under their joint truth-and-prompt alignment definition."
    assumption: "Label tokens have established meanings. The reported joint measure requires agreement with both truth and the prompted mapping."
    endpoint: "Truth, prior and prompt alignment of classification decisions under natural and inverted demonstrations."
    open: "For a deliberately inverted label, truth and prompt targets differ by construction. Zero joint agreement alone cannot establish resistance to remapping."
    contradicts: ""
  - id: "arXiv:2303.03846"
    title: "Larger language models do in-context learning differently"
    date: "2023-03"
    result: "Across seven NLP tasks, larger models could follow flipped labels against semantic priors. The largest Codex model also learned a 16-dimensional linear classification task from examples."
    assumption: "Flipped and semantically unrelated labels probe how much the demonstrated mapping controls the model."
    endpoint: "Classification accuracy as label mapping, model scale and demonstration count vary."
    open: "The scale comparison does not isolate effects of precision allocation within one model."
    contradicts: ""
```