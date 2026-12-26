```text
VERDICT: GO
Whether deliberately reducing precision on superseded content improves current-fact accuracy at fixed joint KV/state bytes remains unmeasured. Size unknown.

THE CLAIM
1. Identify replaced information and dependencies that remain useful.
2. Measure both useful-information distortion and residual obsolete influence through subsequent reads.
3. Price candidate precisions using both terms, penalizing preservation of obsolete information.
4. Allocate one resident-memory budget across attention and recurrent heads, independently of termination and generation length.

CLOSEST FULL TEXTS

Joint KV-Cache and Recurrent-State Quantization, Nov 2026
https://arxiv.org/html/2611.38968v1
§4.5, Eq.14: “where ℒ is the task loss (negative log-likelihood, or one minus accuracy).”
Already solves the shared-budget problem by sweeping two global widths. No content-specific forgetting objective.

Positions Are Not Facts, Sep 2026
https://arxiv.org/html/2609.33759v1
Fig.2: “number-only masking keeps 100% (60) in all eight.”
Whole-record masking improved updated-value preference yet damaged complete answers in six models. Establishes the need to separate obsolete values from surviving dependencies. Uses explicit masks.

Unwrite, Dec 2026
https://arxiv.org/pdf/2612.04321
§5.2, Table 5: “Unwrite at the rank selected on calibration contexts, r = 16, leaves 1.0% at 128 tokens”
Attention masking leaves 7.8% residual TOFU effect on Qwen3.5-4B-Base. Directly targets obsolete influence across both stores through counterfactual deletion. No bit allocation. HTML unavailable, PDF opened.

CommitKV, Aug 2026
https://arxiv.org/html/2608.07855v1
§3, lifecycle classification: “CommitKV looks for a clear decrease in influence”
Measures attention-output deletion effects before and after tool commits. Retires pages whose influence subsides. The proposed score should also suppress obsolete pages whose influence remains high.

Low-Bit GDN Recurrent-State Quantization, Oct 2026
https://arxiv.org/html/2610.39931v1
§4.2: “GGA uses gradients of the language-model loss to construct candidate quantization risks”
Table 1, Qwen3.5-4B, nominal four bits with PW-S8: GGA 69.83 versus STEP 63.67. Global head allocation protects predictive sensitivity without identifying supersession.

NEED AND DECISIVE COMPARISON

Hybrid serving systems already compress both stores. Applications maintaining revised records encounter measurable stale influence and collateral forgetting. Neither establishes that coarser quantization selectively removes stale influence. It could amplify it.

Compare against the joint Pareto sweep, GGA+PW with rate-distortion KV allocation, and explicit dependency-preserving masking or Unwrite, charging all auxiliary bytes. First measure paired current-answer accuracy, historical-answer accuracy and obsolete influence at identical packed peak bytes. Include an oracle replacement detector and the identical allocator without the obsolete term. Natural-text detection remains an independent obstacle.

FILE IDS
Full texts above and STEPQuant opened. Remaining classifications use supplied listings only.

arXiv:2611.38968 | part | joint budget, global widths
arXiv:2609.33759 | part | obsolete-value masking and dependency preservation
arXiv:2612.04321 | part | counterfactual deletion across both stores
arXiv:2608.07855 | part | post-commit influence decline guides eviction
arXiv:2610.39931 | part | future-loss-weighted state allocation
arXiv:2609.38169 | part | Appendix A.2 Eq.15 gives cumulative future-read distortion, without supersession
arXiv:2609.30950 | part | observability-weighted recurrent distortion
arXiv:2608.27513 | part | decay-weighted state precision
arXiv:2608.30386 | part | decay-based checkpoint compression
arXiv:2611.07552 | part | heterogeneous recurrent ranks by state energy
arXiv:2610.36617 | part | spectral state-rank allocation
arXiv:2612.12939 | part | lifetime-adjusted pruning sensitivity
arXiv:2612.29580 | different | protects slow heads against rounding-induced forgetting failure
arXiv:2611.12127 | different | recurrent rounding and reasoning duration
arXiv:2611.40077 | part | deliberately accelerates forgetting through decay
arXiv:2610.15709 | different | preserves small recurrent updates
arXiv:2609.33477 | different | relies on natural forgetting for prefix replay
arXiv:2609.38866 | part | identifies and redirects stale-value retrieval
arXiv:2611.07778 | part | suppresses harmful contextual influence by head
arXiv:2612.13272 | part | measures edit success against untouched recall
arXiv:2605.22791 | part | separates recurrent erase and write
arXiv:2605.22791v2 | part | same erase/write distinction
arXiv:2611.34985 | part | controls write interference
arXiv:2612.20844 | part | learned selective erasure in fixed attention pool
arXiv:2608.18578 | different | weight precision changes distractor interference
arXiv:2605.08317 | part | KV rate-distortion allocation including eviction
arXiv:2605.06675 | part | separable KV rate-distortion allocation
arXiv:2612.22714 | part | query-weighted KV precision
arXiv:2610.11245 | part | query-dependent fetched precision
arXiv:2611.28171 | part | attention-error-guided refinement
arXiv:2605.03562 | part | query-visible distortion, withdrawn
arXiv:2610.22130 | part | output perturbation guides eviction
arXiv:2604.11501v2 | part | attention-weighted value distortion
arXiv:2510.00636 | part | estimates future attention for retention
arXiv:2606.03928 | part | value-sensitive eviction
arXiv:2610.18642 | part | gradient-weighted KV allocation
arXiv:2609.24298 | part | joint KV bit/rank allocation
arXiv:2512.19206 | part | query-aware mixed KV precision
arXiv:2506.08018 | part | gradient-based layer KV precision
arXiv:2502.04420 | part | layer sensitivity allocation
arXiv:2608.28911 | part | semantic KV precision
arXiv:2611.29497 | part | compares compression actions under KV cap
arXiv:2610.25431 | part | task-based layer cache allocation
arXiv:2609.02029 | part | per-head hybrid KV residency
OpenReview:Ha1JYBbjAn | part | per-head KV precision sensitivity
OpenReview:b47jrUdTcU | part | recurrent updates guide KV retention
arXiv:2610.14754 | part | recurrent signals predict future KV use
arXiv:2610.14754v2 | part | same prediction, revised evaluation
arXiv:2609.27470 | part | recurrent state changes guide KV eviction
arXiv:2611.34954 | part | tool relevance guides cache compression
arXiv:2609.31395 | part | agent actions guide KV management
arXiv:2612.11121 | part | anticipated later use guides retention
arXiv:2612.17776 | different | joint checkpoint reuse and recomputation cost
arXiv:2611.26153 | different | state migration scheduling
rStation:kv_cache_pareto_frontier/1 | part | question-guided KV page precision
rStation:kv_cache_pareto_frontier/4 | part | sparse query-dependent KV reads
```