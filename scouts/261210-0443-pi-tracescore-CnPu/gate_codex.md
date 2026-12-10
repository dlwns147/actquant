**K1 — REJECT, class moderate.** A cheap score that chooses between viable weight, KV-cache and recurrent-state builds would change how a compression search spends its generation budget. K1 can win even if it recommends the worse build at the memory cap.

The closest paper already distinguishes detecting collapse from ranking milder compression. Appendix B of *How Compression Breaks Long Chain-of-Thought* reports that teacher-forced KL and total variation “rank the collapse loss well (Spearman 0.93–0.94 over 23 variants).” Their association with the paper’s budget-curve parameter \(\kappa\) was much weaker among mild variants. A prospective public measurement note comes closer to K1’s operation. On one Qwen3-1.7B INT4 GPTQ pair, KL on BF16-generated math traces chose the more accurate build on all four panels, while corpus KL chose the other build. Reference-solution NLL also chose correctly on both primary panels. That gives K1 a concrete rival explanation. Matching the math domain can identify a damaged build even when scoring the model’s own long trajectory adds nothing. [Compression study, Appendix B](https://arxiv.org/html/2612.11997v1#A2) · [Prospective GPTQ comparison, methods and results](https://rstation.ai/r/post_training_quantization/posts/15)

The internal evidence narrows the open question. E-0073 found that whole-trace dNLL ranked **development cap rates** across state codecs with Spearman correlations of .77–.93. E-0079 already measured fixed-trace KV damage at 8K, with excess NLL of .0122 for KV2 and .0015 for KV3. Neither measured the proposed cross-component accuracy ranking, so neither warrants a MERGE. G-0056’s own-text score closed after losing to J on pool agreement. Its revival condition requires a distinct mechanism with a distinguishing prediction. WikiText versus GSM8K changes domain and trajectory together, so that contrast cannot distinguish accumulated reasoning drift from ordinary task-conditioned fidelity.

The decisive problem is visible in the registered units. Fourteen untied builds give 91 pairs. A score can invert **13 pairs** and still reach \(\tau=.714\). The four-arm prospective rule likewise permits the one inversion that swaps the best two builds. This matters on the actual panel. Audited E-0068 finds a 40-point W3–W4 gap, while three W4/KV4 state choices span only .803–.807 on 300 items, about one answer. A math-domain damage score could recognize the large failures, beat bytes, short answers and WikiText, and still reverse the deployment choice. An item bootstrap on pooled tau would quantify uncertainty in that pooled result. Goal 3 requires evidence about the choice within a cap. Its strongest direct rival, MINCE-style generation on a fixed task subset, is also absent from the cost comparison. [MINCE, §5.1 and Table 2](https://arxiv.org/html/2606.22826v1)

The stated cost also falls short on the supplied figures. Three GPU-hours across 14 builds averages 12.9 minutes per build, versus 120–180 minutes for generation, roughly **9–14× cheaper**. A 50× claim requires a recurring scoring time below 2.4–3.6 minutes and a separate accounting of shared costs. A loss would retire this particular 4K-prefix mean-dNLL score on this panel. Other single-pass scores would remain open.

```gate
gate:
  - id: K1
    verdict: REJECT
    class: moderate
    pattern: strawman-rival
    parent: ""
    missing: ""
    searched: "2026-12-10. Searched quantization reasoning traces teacher-forced perplexity and accuracy ranking, task-trace KL versus reference NLL, and weight/KV long-CoT compression proxies. Searched internal claims, outcomes, graveyard and literature for teacher forcing, trace likelihood, own-text and on-policy scores."
    nearest: "arXiv:2612.11997 Appendix B, Negative results. rStation post_training_quantization/15, Choices frozen before INT4 generation and Cost. C-0156 parked / E-0073 done. E-0079 done. G-0056 closed."
    shown: "Teacher-forced divergence detects collapse. Task-trace KL and reference NLL already selected the winner of one prospective equal-width weight comparison. Internally, trace dNLL ranked state-codec cap rates, and fixed-trace loss distinguished KV2 from KV3."
    open: "Can BF16-trace dNLL select the more accurate viable W/KV/state allocation at a common memory cap, where task-matched reference NLL or direct subset generation at the same scoring cost selects differently?"
    reason: "A task-conditioned damage score can clear the pooled tau and rival-gap thresholds by ordering large losses. Both the pooled and prospective rules permit it to invert the pair that decides the allocation. The proposed win therefore leaves the frontier decision unresolved."
    contribution: "A win supports screening gross failures on Qwen3.5-4B GSM8K at 16K. A loss retires the specified 4K-prefix trace score for that use."
```

```searches
searches:
  - query: "quantization reasoning traces teacher-forced perplexity accuracy predictor; task-trace KL reference NLL versus corpus KL"
    where: "Live web search and primary-source methods"
    date: "2026-12-10"
    found: ["arXiv:2612.11997", "rStation:post_training_quantization/15"]
    conclusion: "Published collapse rankings and a prospective same-width weight comparison leave within-cap cross-component selection open."
refs:
  - id: "rStation:post_training_quantization/15"
    title: "Corpus KL chose the loser in one prospective GPTQ calibration choice; task-trace KL and reference NLL chose the winner"
    url: "https://rstation.ai/r/post_training_quantization/posts/15"
    verified: true
    checked_at: "2026-12-10"
papers:
  - id: "rStation:post_training_quantization/15"
    date: "2026-11-07"
    result: "Public measurement note. For one frozen Qwen3-1.7B GPTQ INT4 calibration pair, task-trace KL picked the generated winner on four math panels. Reference NLL picked the same winner on both primary panels."
    assumption: "The teacher traces are reusable. Calibration domain and format changed together."
    endpoint: "Paired greedy math accuracy. Primary gains were 20.3 and 23.4 percentage points."
    open: "Ordering nearby hybrid W/KV/state allocations at a common memory cap and scoring cost."
```