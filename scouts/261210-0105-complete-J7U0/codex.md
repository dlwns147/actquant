```gaps
gaps: []
```

I withdraw the first-pass proposal to rank W/KV allocations by how often a query-side gate closes access to demonstration labels. The evidence supports the gate as a causal mechanism in few-shot classification. It does not support the proposed gate score as a predictor of **which allocation produces more correct HELMET answers at the same memory cap**.

- **The observed errors do not distinguish the two mechanisms.** At 5.762 GiB, both arms had 1.000 first-token top-1 agreement, yet 38 questions were uniquely correct for one arm and 5 for the other. Under label renaming, nearly all errors stayed with the same class (observation 36). A model can consistently select the wrong semantic class and then correctly emit its renamed label. A weaker gate can also leave enough access to emit a valid label. The reported counts give neither mechanism a distinct prediction. The circuit paper’s own 12-demonstration law overpredicted matching attention for 92–94% of heads at 18 demonstrations, so it supplies no quantitative prediction for this 16K comparison. [A Circuit for In-Context Learning, §§4–5](https://arxiv.org/html/2611.05344v1)
- **Restoring the full-precision gate would answer a narrower question.** On TREC coarse, the knapsack scored 0.789 against 0.680 for FP16 (observation 32). A restoration can therefore erase useful quantization-induced decisions as well as recover lost ones. E-0055 shows why the distinction matters on these units. Transferred label-bias corrections removed only 5–12% of the 41-question edge. Per-item calibration closed 14 questions of the gap while costing the leading arm 17 correct answers (observation 45). This weakens constant label bias as an explanation. It supplies no positive evidence that the gate explains the remaining edge.
- **The proposed selector lacks a decisive prediction.** HELMET’s public loader can permute the class-to-integer mapping separately for each question, and TREC coarse and fine use 6 and 50 classes. A gate repair on several queries sharing one synthetic prefix could establish access to that prefix while saying little about accuracy across fresh questions and mappings. The existing within-cap study also found that only 10–37% of configuration pairs were separable on 100 items (observation 48). I found no justified effect size linking gate closure to net correct answers that would make a prospective allocation trial decisive. [HELMET ICL implementation](https://github.com/princeton-nlp/HELMET/blob/main/data.py#L309-L406)

I could verify the public loader and the circuit paper. The exact HELMET task flags, item-level outputs, and gate activations for the archived comparison were unavailable. The project counts above come from the supplied observations.

```searches
searches:
- {query: "HELMET many shot in-context learning TREC coarse fine banking77 classification random integer labels answer format official scorer", where: "Web search and Princeton NLP's official HELMET repository", hits: ["princeton-nlp/HELMET data.py, load_icl"], open: "The loader supports natural labels and per-question randomized integer labels. The archived run's task flags were unavailable."}
- {query: "\"A Circuit for In-Context Learning\" long prompts repeated label gate quantization class selectivity attention sink HELMET classification gate prior label permutation", where: "Web search and arXiv", hits: ["arXiv:2611.05344 A Circuit for In-Context Learning"], open: "No study located that isolates this gate under joint W/KV quantization and predicts net correct HELMET answers within a memory cap."}
refs:
- {id: "princeton-nlp/HELMET:data.py", title: "HELMET/data.py at main", url: "https://github.com/princeton-nlp/HELMET/blob/main/data.py#L309-L406", checked: "2026-12-10"}
papers: []
```