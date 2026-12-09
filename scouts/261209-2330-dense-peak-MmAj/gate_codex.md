**K1 — PARK, strong.** Whether early KV precision still buys correct answers after the cache shrinks is a consequential open question. PM-KVQ explicitly attributes a benefit on long responses to more accurate early generation. Its evidence in Appendix C.8 is a length histogram. Of 480 responses per dataset, 203 and 206 reached the 16–32K bin on AIME 2024 and 2025. The table gives no paired correctness result for those responses. The published writer-by-continuer experiment establishes that inherited text can affect termination under weight compression. It leaves the KV question open. [PM-KVQ, §3.1 and Appendix C.8](https://arxiv.org/html/2505.18610v2#A3.SS8) · [Compression and long CoT, Table 5](https://arxiv.org/html/2612.11997)

Two distinctions change the verdict. First, a survivor gain of five points with an upper bound of seven would trigger K1’s kill rule while contradicting its completion-only explanation. Attributing the overall gain to early finishes requires a positive **progressive-versus-static** gain over all problems and an accounting of paired outcomes, including problems where only one policy finished early. An always-KV4 advantage establishes headroom. Second, replaying identical tokens with a different KV history can also change downstream GatedDeltaNet state, even in FP32. The off-diagonal contrast identifies inherited text versus the model’s **entire internal state**. A cache-specific conclusion requires holding recurrent state fixed at the switch. E-0069 already demonstrates why isolating a memory component matters in this model. A null on this hybrid would constrain PI-7; retiring the dense PI-6 schedule would require evidence on dense generations. [PM-KVQ implementation and block allocation](https://github.com/thu-nics/PM-KVQ#apply-pm-kvq)

The missing fact is attainable precision on the **carrier contrast**. At the proposed eight-point survivor gain, a two-thirds versus one-third split separates the carriers by only 2.67 points. With 200 independent problems, a nominal paired 95% half-width below that separation requires a per-problem SD below about 0.19. The quoted ±6–7 points concerns a different contrast. A small paired replay on 4B survivors can measure the relevant discordance, survivor yield and cost together. A clean survivor effect would justify spending early bits on ongoing generations. A gain concentrated in early finishes would make the workload’s completion-length distribution central to that decision.

**K2 — REJECT, incremental.** The strongest prior goes beyond observing that quantized weights change layer sensitivity. CoQuant §3.2 uses post-RoPE query covariance to choose which key-cache directions receive high precision. MixQuant §4.1 averages distortion across upstream **weight** configurations. HqeKV searches cache precision and eviction ratios with weights fixed. The exact fresh-answer cost of marginalizing over W plans remains open. Internally, E-0056 found a 1.3-point paired recovery difference between selected-head weight and key-cache restores, with a 95% interval of −4 to +7 points. That excludes the registered 15-point weight advantage and leaves joint allocation regret unmeasured. [CoQuant, §3.2](https://arxiv.org/html/2604.26378#S3.SS2) · [MixQuant, §4.1](https://arxiv.org/html/2607.23047v2#S4.SS1) · [HqeKV paper](https://aclanthology.org/2026.findings-acl.201/) · [HqeKV search implementation](https://github.com/skywclouds/HqeKV#offline-precision-ratio-search)

The decisive weakness is that both selectors have already paid for all four cells and have their generated-answer scores. A fresh two-point win would show that averaging discarded a good **already evaluated** pair. It would provide no rule for which unevaluated pairs deserve a scarce search evaluation. The donor swap could establish that a particular read retrieved the distractor. Both selectors allow that event, and neither uses the signed interaction to choose a cell. Identical picks give exactly zero regret for these four cells. Different picks can be evaluated on all 1,024 fresh documents, but the proposed half-width ranges from 1.94 to 3.06 points across the stated discordances. Even perfect precision would leave the frontier search decision open. The proposed later trial contains the substantive question.

```gate
gate:
  - id: "K1"
    verdict: PARK
    class: strong
    pattern: ""
    parent: ""
    missing: "Can the carrier contrast attain a 95% half-width below 2.67 percentage points at matched peak within 64 GPU-h? On a small 4B dev sample, record joint survival and time the paired off-diagonal continuations with recurrent state controlled. Use per-problem paired variance and feasible survivor count to project the half-width. If attainable, advance the carrier test. Otherwise retire that attribution at this budget and retain only the survivor-efficacy question for PI-7."
    searched: "2026-12-09. Progressive KV requantization, early high precision, post-switch accuracy, length breakdown, prefix replay, writer × continuer, KVarN and decode-time precision/count trade-offs. Checked internal schedule, post-release memory and termination records."
    nearest: "arXiv:2505.18610v2 §3.1, Appendix C.8 Table 12 and Appendix D; release README, block-wise allocation. arXiv:2612.11997 Table 5. E-0068 done; C-0154/E-0069 feasibility done, E-0070 running; C-0156/E-0073 parked. PI-6 and PI-7 are schedule proposals."
    shown: "PM-KVQ documents early finishes and proposes a benefit on long outputs. E-0068 measured a 13.7-point KV2 deficit in its 4B thinking configuration. E-0069 isolated historical KV as a carrier after an early recurrent-state perturbation. E-0073 linked fixed-text drift to cap rates across state codecs. None crossed a KV-precision writer with a stored history on joint survivors."
    open: "At a verified common peak, does progressive KV improve final correctness on paired generations still unfinished under both policies, and how much survives through the text when post-switch internal memory is controlled?"
    reason: "The hypothesis can change the rationale for progressive precision. The stated precision addresses survivor efficacy alone. The proposed hybrid replay also bundles recurrent state with KV, and an upper bound below eight points cannot establish a zero survivor benefit."
    contribution: "Locating a progressive schedule's accuracy gain in early completions, inherited text, or persistent internal memory would determine when allocating extra bits early benefits generations that exhaust the peak budget."
  - id: "K2"
    verdict: REJECT
    class: incremental
    pattern: "strawman-rival"
    parent: ""
    missing: ""
    searched: "2026-12-09. Joint W/KV mixed precision, conditional cache allocation, marginal and mean-field upstream plans, query-conditioned key quantization, QK cross-error, HqeKV offline search and KVFetch successor prefetch. Checked internal copy restore, dependency search, interaction and graveyard records."
    nearest: "arXiv:2607.23047v2 §4.1; arXiv:2604.26378 §3.2, Extension to KV Cache Co-Quantization; ACL:2026.findings-acl.201 and release tests/Optuna_test.py. C-0148 refuted, E-0056 audited HOLD, G-0168; C-0134/E-0038 killed, G-0166; E-0029 done."
    shown: "Query-aware key precision and context-averaged weight sensitivity are published. E-0056 localized copy recovery and excluded overall weight dominance. G-0168 requires fresh, prospectively defined 15-point dominance to revive that claim; K2 supplies no such evidence. E-0038's two searches locked the identical pick. G-0166 permits a different objective, which complete-record accuracy supplies."
    open: "Can query-conditioned retention choose which W/KV combinations to evaluate and improve fresh complete-record accuracy over the strongest search at matched total peak and search cost?"
    reason: "K2 measures the cost of averaging a completed four-cell table. A win establishes regret for one shortlist; a loss can establish zero or small regret for that shortlist. Neither result determines how the frontier search should spend its next evaluation, and donor tracking cannot distinguish the selection policies."
    contribution: "A win would identify one equal-byte shortlist on which marginal selection sacrifices held-out copy accuracy despite access to the best pair's calibration score."
```

```searches
searches:
  - query: "joint weight KV cache conditional precision retrieval query weights interaction mixed precision allocation"
    where: "web"
    purpose: "Check for a published method that already allocates key precision using the queries that read the keys."
    found:
      - {id: "arXiv:2604.26378", title: "CoQuant: Joint Weight-Activation Subspace Projection for Mixed-Precision LLMs", relevance: "partial", note: "Section 3.2, Extension to KV Cache Co-Quantization, uses empirical post-RoPE query and key covariances to choose protected key directions."}
    conclusion: "Query-aware protection is prior art. The paper leaves open whether averaging over weight plans discards a better whole-model allocation on fresh retrieval items."
refs:
  - {id: "arXiv:2604.26378", title: "CoQuant: Joint Weight-Activation Subspace Projection for Mixed-Precision LLMs", url: "https://arxiv.org/html/2604.26378", verified: true, checked_at: "2026-12-09"}
papers:
  - id: "arXiv:2604.26378"
    title: "CoQuant: Joint Weight-Activation Subspace Projection for Mixed-Precision LLMs"
    date: "2026-04"
    result: "Section 3.2 uses query covariance to protect key-cache directions. Table 1 evaluates joint mixed-precision W/A/KV at 4.5 average bits."
    assumption: "Calibration query and key covariances identify subspaces worth protecting."
    endpoint: "WikiText perplexity and average zero-shot commonsense accuracy."
    open: "Selection regret for marginal versus conditional W/KV allocation at a fixed measured whole-model peak on held-out complete-record retrieval."
    contradicts: ""
```