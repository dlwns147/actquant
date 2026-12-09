```gaps
gaps: []
```

I withdraw the first-pass reranking question. Its proposed test cannot distinguish loss of query information from a change in how the decoder uses that information. Suppose passage A’s logit lead over B is +1 for one query and −1 for the opposite query. An identifier bias of +2 makes A win both rankings while preserving the full two-logit response to changing the query. If CapCal underestimates the bias, the corrected rankings still fail the reversal. My first-pass test would count that outcome as evidence of lost discrimination even though the discrimination remains intact. [CapCal, §§3.2–3.3](https://arxiv.org/html/2604.10150v1)

The closest audited observation, E-0055, makes this ambiguity concrete. Transferred label-bias corrections removed only 5–12% of an ICL advantage. Per-item correction closed 14 of 41 questions while costing the stronger arm 17 answers. Those are classification decisions. The supplied observations establish neither a corresponding failure on generated passage IDs nor a within-budget reranking gap attributable to it. E-0062 also reports that only 10–37% of within-cap configuration pairs were separable with 100 items. I could not verify which reranking pairs, if any, were separable at either target budget. [Stage-two observations](stage2/observations.md)

The query-reversal intervention also has a direct precedent in NevIR. In a subsequent fixed-pool study, strict preference improved from 52.30% to 56.62% while preferred-passage mean reciprocal rank fell from 0.5764 to 0.3055. That result concerns pair order and reciprocal rank. It leaves the proposed generated NDCG@10 contrast untested, but gives a concrete reason to require a mechanism connecting that contrast to allocation choice. I could not verify that it selects better joint W/KV allocations than ordinary calibration NDCG@10 at equal bytes. [NevIR](https://aclanthology.org/2024.eacl-long.139/) · [Fixed-pool study](https://arxiv.org/abs/2610.26260)

```searches
searches:
  - query: "NevIR ExcluIR contrastive paired queries same passages opposite relevance both correct reranker pairwise accuracy quantization reranker NevIR low bit"
    where: "ACL Anthology and arXiv"
    hits: ["2024.eacl-long.139 NevIR: Negation in Neural Information Retrieval", "arXiv:2610.26260 Preference Is Not Position: Evaluating Reranking on NevIR in Fixed Hybrid Candidate Pools"]
    open: "Opposite-query tests exist, including a fixed-pool evaluation with an AWQ model. Neither paper tests whether the query-reversal score selects joint W/KV allocations at matched resident bytes."
refs:
  - {id: "2024.eacl-long.139", title: "NevIR: Negation in Neural Information Retrieval", url: "https://aclanthology.org/2024.eacl-long.139/", checked: "2026-12-09"}
  - {id: "arXiv:2610.26260", title: "Preference Is Not Position: Evaluating Reranking on NevIR in Fixed Hybrid Candidate Pools", url: "https://arxiv.org/abs/2610.26260", checked: "2026-12-09"}
papers:
  - {id: "2024.eacl-long.139", title: "NevIR: Negation in Neural Information Retrieval", date: "2024-03", result: "The authors constructed 2,556 contrastive document pairs. Most evaluated retrieval models performed at or below random ranking on the negation task.", assumption: "A decisive negation reverses which document answers each paired query.", endpoint: "Pair-level accuracy requires the correct document order for both queries.", open: "How this capability affects the positions of relevant passages in a longer generated list.", contradicts: ""}
  - {id: "arXiv:2610.26260", title: "Preference Is Not Position: Evaluating Reranking on NevIR in Fixed Hybrid Candidate Pools", date: "2026-10", result: "Across 2,736 query directions, pairwise training raised strict preference from 52.30% to 56.62% while preferred-passage MRR fell from 0.5764 to 0.3055. Qwen3-14B-AWQ with fusion tie-breaking reached 58.99% paired accuracy over 1,363 complete pairs.", assumption: "Both designated documents occur in the fixed candidate pool. Fusion resolves ties in the AWQ arm.", endpoint: "Strict preference per query direction, accuracy per query pair, and preferred-passage reciprocal rank in the candidate list.", open: "The AWQ arm scores passages pointwise. The study provides no generated-list NDCG@10 comparison across equal-byte joint allocations.", contradicts: ""}
```