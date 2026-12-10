**K1 — REJECT. Class: moderate.** Knowing whether an allocation’s retrieval ranking survives a fresh build could change how T‑1 evaluates sensitivity scores. K1 instead asks how rankings respond to a random shift of the weight and KV quantization grids. The deployed search uses a precomputed AWQ table. Matching per-tensor mean squared error leaves the direction and correlation of rounding errors free to change, precisely the quantities that can reverse a close copy decision. Even an exact variance estimate under the shifted grids would leave the ranking of the deployed configurations unresolved.

The mathematical distinction matters. For allocation \(A\) and single-draw accuracy \(Y\), the largest **Pearson** correlation attainable by a function of \(A\) is \(\sqrt{\operatorname{Var}(\mathbb E[Y\mid A])/\operatorname{Var}(Y)}\). That ceiling applies to the specified distribution of allocations and draws. E‑0062 measures **Spearman** rank correlation on a fixed table, and K1 also restricts the allocation distribution by selecting for similar \(J\). Thus neither the proposed 0.71 ceiling nor the claim that reliability must fall below 0.15 to explain \(\rho=0.39\) follows for E‑0062. The internal record also gives a stronger starting point for `json_kv` than the proposal implies. At 100 items, **61–67%** of its within-cap pairs were separable. The quoted 10–37% applies to the other five tasks. [E‑0062 outcome](./knowledge/outcomes.jsonl)

The nearest published comparison already shows why one build can mislead. Changing paired calibration samples reversed the observed GPTQ–AWQ ordering in five of eight cells, while three cells with a reversal still had a stable five-seed mean. The cited 13-point result is a change in one **decision-flip rate** across GPTQ builds on different machines. All ten model–width pairs retained the same ordering of the two tool-decision categories. And the layer-restoration paper ranks layers by protect-one recovery on a fixed build. That result is compatible with either high or low redraw reliability. It supplies no prediction of 0.8 on K1’s units. [Calibration-draw study, §§6.2–6.3](https://arxiv.org/html/2608.15046) · [Decision-margin study, Appendix A.6](https://arxiv.org/html/2608.06564) · [Layer-restoration study, §4 and Appendix E](https://arxiv.org/html/2609.01587v1)

The proposed 16 allocations, four draws and 200 paired prompts can measure sensitivity to the imposed offsets. Its estimated interval half-width of 0.2 could distinguish some extreme outcomes, but precision cannot resolve the mismatch in targets. The 301 stored failures support a conditional rescue rate. Equal numbers rescued and broken in separately sampled failures and passes can coexist with substantial item churn and a stable allocation ranking. A low reliability result would establish sensitivity to this perturbation. A high result would establish stability under it. Neither outcome decides whether to redirect search effort from widths to learned rounding, which already has a fixed-width optimization baseline. [SignRound, §3, equations 3–5](https://arxiv.org/html/2309.05516)

```gate
gate:
- id: "K1"
  verdict: REJECT
  class: moderate
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-10. Searched LLM mixed-precision allocation rank stability across rounding seeds, stochastic rounding, grid-offset dither, W/KV retrieval variance components, same-width downstream variance, random rotations and learned rounding. Checked internal claims, outcomes, graveyard and literature for rounding draws, calibration draws, grid offsets, copy divergence, W_q/W_k restoration and fixed-table rankings."
  nearest: "arXiv:2608.15046 §§6.2–6.3 (paired calibration draws and ranking reversals), arXiv:2608.06564 Appendix A.6 (same-recipe GPTQ rerun), arXiv:2609.01587 §4 and Appendix E (protect-one oracle ordering). E-0062 done, fixed-table rank and separability. E-0060 done, end-to-end build/stack drift. E-0056 hold, C-0148 refuted and filed as G-0168."
  shown: "E-0062 found weak within-cap fidelity scores despite 61–67% separable json_kv pairs. E-0060 observed item changes across build/stack paths without isolating rounding. E-0056 localized recovery to selected heads, but their weight and cache restores tied (0.485 vs 0.471). G-0168 requires a prospectively defined regime with at least 0.15 weight-over-cache recovery on fresh events. K1 supplies no such comparison. None of these experiments estimated allocation-by-rounding reliability, so there is no MERGE."
  open: "For the allocation population T-1 must rank, how often does an independently produced deployment build reverse a json_kv ordering, and how much attainable within-cap rank agreement does that cost?"
  reason: "The imposed dither defines its own variance component. The Pearson bound under that draw law does not bound fixed-table Spearman ranking. The published restoration rival predicts neither the 0.8 reliability threshold nor the proposed redraw rescue ratio. These mismatches can be settled from the estimands now."
  contribution: "A deployment-relevant ceiling on within-cap rank agreement would change how allocation scores are judged. K1 can establish only how much retrieval accuracy varies under its chosen grid offsets, and neither outcome establishes a gain from optimizing rounding at matched search cost."
```

```searches
searches:
- query: "LLM quantization random rounding seeds same bit width downstream variance rounding realizations SpinQuant random rotations AdaRound AutoRound code"
  where: "web"
  purpose: "Check whether optimizing the rounding realization at fixed weight width is already an established intervention."
  found:
  - {id: "arXiv:2309.05516", title: "Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs", relevance: "partial", note: "Section 3, equations 3–5 optimize per-weight rounding offsets and clipping through block-output reconstruction."}
  conclusion: "Fixed-width rounding optimization is established. The paper does not estimate reliability of joint W/KV allocation rankings."
refs:
- {id: "arXiv:2309.05516", title: "Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs", verified: true, checked_at: "2026-12-10", url: "https://arxiv.org/html/2309.05516"}
papers:
- {id: "arXiv:2309.05516", title: "Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs", date: "2023-09", result: "SignRound learns rounding offsets and clipping parameters for low-bit weights.", assumption: "Calibration inputs supply block-reconstruction targets.", endpoint: "Weight-only post-training quantization quality.", open: "Within-cap retrieval-rank stability across joint W/KV builds.", contradicts: "", added: "2026-12-10"}
```