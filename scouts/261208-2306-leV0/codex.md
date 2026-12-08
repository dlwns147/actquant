```gaps
gaps: []
```

**The first-pass abstention proposal fails its rival test.** At 4.548 GiB, knapsack emitted bare “unanswerable” on 60 of 178 Qasper prompts versus 4 for s0le, and scored 10 points lower on the task. Those counts establish a difference in behavior. They do not tell us how many of the 60 refusals were warranted, or how much of the score difference came from those refusals. The supplied observation gives neither the item-level answerability labels nor the paired scores on discordant replies. [Stage-two observations, line 30](/SSD/actquant_rloop/work/rloop/scouts/261208-2306-leV0/pk_codex/stage2/observations.md:30)

The proposed fact swap has the same predicted outcome under two mechanisms. Consider a model whose answer logits weakly favor A in one document and B after the swap. Compression can weaken both preferences enough that “unanswerable” wins on both documents while A and B still exchange rank. A separate change in the model’s willingness to answer can produce exactly the same four outputs. Correctly tracking **both** swaps under forced choice establishes residual information, but it cannot identify which change caused the refusals. Published work already separates answer correctness from judged answerability and shows that evaluating abstention at matched answer rates can change method rankings. The first-pass test therefore cannot justify choosing between its two proposed search metrics. [Two Axes of LLM Abstention](https://arxiv.org/abs/2607.08456) · [Strong yet Controllable LLM Abstention without Learning to Abstain](https://arxiv.org/abs/2610.16318)

**The retrieval evidence does rule out one simple account.** In 143 of 1,586 failed `json_kv` replies, the first eight characters matched the target and the suffix was unique to another record. That implicates a specific competing record in at least some failures. Eight matching characters, however, do not establish that the prefix uniquely identified the target. Without that check, selecting the competing record before decoding and switching to it during decoding can produce the same reply. The supplied record does not report donor-prefix overlap or the token position at which the two values become distinguishable. I could verify the reported counts, but not a within-answer switch or an allocation rule derived from it. [Stage-two observations, lines 21 and 24](/SSD/actquant_rloop/work/rloop/scouts/261208-2306-leV0/pk_codex/stage2/observations.md:21)

```searches
searches:
  - query: "LLM over abstention forced answer correctly would have answered correctly context counterfactual evidence quantization refusal Qasper forced answer abstention risk coverage paper"
    where: "Web search across arXiv and publisher sites"
    hits: ["arXiv:2610.16318 Strong yet Controllable LLM Abstention without Learning to Abstain", "arXiv:2607.08456 Two Axes of LLM Abstention: Answer Correctness and Question Answerability"]
    open: "Both papers supply rivals for interpreting a correct forced answer after refusal. Neither identifies the cause of the 60 versus 4 Qasper refusals."
  - query: "mixed precision quantization language model abstention QASPER counterfactual evidence forced choice refusal answerability quantization after:2026-01-01"
    where: "Web search across arXiv and publisher sites"
    hits: ["arXiv:2607.21063 QuantiBias: Benchmarking Quantization-Induced Bias in LLMs"]
    open: "The retrieved quantization controls concern safety refusal and bias. They do not establish a document-answerability mechanism."
  - query: "retrieval copying wrong suffix KV cache prefix matching induction heads record switch shared prefix key value retrieval repeated substrings language models mechanism"
    where: "Web search across paper indexes"
    hits: []
    open: "No directly relevant result verified when the suffix donor becomes the selected record."

refs:
  - {id: "arXiv:2607.08456", title: "Two Axes of LLM Abstention: Answer Correctness and Question Answerability", url: "https://arxiv.org/abs/2607.08456", checked: "2026-12-08"}
  - {id: "arXiv:2610.16318", title: "Strong yet Controllable LLM Abstention without Learning to Abstain", url: "https://arxiv.org/abs/2610.16318", checked: "2026-12-08"}

papers:
  - id: "arXiv:2607.08456"
    title: "Two Axes of LLM Abstention: Answer Correctness and Question Answerability"
    date: "2026-07"
    result: "A policy using answer confidence alone achieved certified coverage of 0.12–0.31 on correct answers where it certified at all. A pipeline check on Qwen2.5-3B gave identical generation accuracy and answerability readouts of 0.972 and 0.973 under full and quantized precision."
    assumption: "Whether a question has a supported answer and whether the model would answer correctly are separately measurable."
    endpoint: "Coverage of correct answers and risk of accepting unanswerable items under selective answering."
    open: "The pipeline check does not identify which quantity changes across joint weight, KV and pruning allocations at fixed memory."
    contradicts: ""
  - id: "arXiv:2610.16318"
    title: "Strong yet Controllable LLM Abstention without Learning to Abstain"
    date: "2026-10"
    result: "Across three LLMs and three factual QA benchmarks, TAPS with a learned confidence probe lowered mean risk by 1.5–9.4 percentage points against three abstention-training methods at matched coverage."
    assumption: "Comparing policies at the same answer rate permits a comparison of error among the answers each policy elects to give."
    endpoint: "Incorrect-answer rate among answered factual QA items at matched coverage."
    open: "It does not determine whether compression weakens document evidence enough to trigger an unchanged abstention policy."
    contradicts: ""
```