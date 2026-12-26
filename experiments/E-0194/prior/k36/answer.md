# Codex: GO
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

# Claude: STOP
```
VERDICT: STOP
The usable core is already published. GGA scores each state head by an adjoint of the later loss. The joint paper sets one KV+state budget and finds the two memories allocate almost independently. The new part, "few bits on purpose for superseded content", points the wrong way: low-bit nearest rounding keeps old state rather than erasing it.

Closest works
- GGA+PW, arXiv:2610.39931 (2026-10, full HTML). Eq. 8 weights each head's residual by the squared writeback adjoint G^wb, "greater weight to quantization residuals at loss-sensitive coordinates" (§4.2.2). The adjoint runs through A_t, which includes forgetting and the delta-rule correction (§4.2.1), so erased content already gets a small weight. Shares: the score is read by later tokens. Differs: state only; App. B.5 "excludes ... full-attention KV caches"; no explicit superseded term.
- Joint KV-Cache and Recurrent-State Quantization, arXiv:2611.38968 (2026-11, full HTML). §4.5 eq. 14 "b_kv|KV|(T)+b_s|S| ≤ B"; §7.1 the memories "can be allocated almost independently"; §4.3 under small updates "the stored state freezes". Shares: one budget for both memories. Differs: one uniform width per memory, found by a grid.
- STEPQuant, arXiv:2609.38169 (2026-09, HTML; text after char 100k not read). Eq. 7 lifetime L_u=Σexp(2jℓ_u), "accounts for both the magnitude ... and how long it persists" (§3.2). Erasure by the delta rule is described in §3.1 only, not in the score. Differs: lifetime comes from decay, not from what later tokens read.
- Positions Are Not Facts, arXiv:2609.33759 (2026-09, abstract only). Masking an obsolete record helps in controlled edits, but "text-detector-selected masks show no clear advantage over random masks at the same rate" on natural text.
- SleepGate, arXiv:2603.14517 (2026-03, HTML). A learned supersession gate: "entries are downweighted, not deleted" (§8.5). Tested only on a 793K-parameter synthetic model. No precision allocation.
- Listing only: PI-LLM 2506.08184; TRIM-KV 2512.03324 (abstract).

Ids
2610.39931 part (step: read-weighted score)
2611.38968 part (shared budget)
2609.38169 part (lifetime, no reads)
2612.29580 same-direction evidence against (step: superseded→few bits; seen in file note only: fp32 on the slowest 10% of heads removes 88% of excess budget hits)
2611.12127 part (bf16 state lengthens reasoning)
2604.12374 part (RTN cast raises verbosity)
2609.33759 part (superseded content)
2609.38866 part (stale values)
2609.30950 part (Gramian readout)
2610.15139 different (scale feedback)
2608.27513 different (decay rule)
2609.04098 different (overwrite stated qualitatively)
2610.15709 different (write-only rule)
2609.04490 different (GRU write-back)
2612.11121 different (video retention)
2510.00636 part (future-query KV scoring)
2610.14754 different (GDN signals for eviction)
2605.08317 part (KV-only rate-distortion)
2611.07552 / 2612.28739 different (rank, not bits)
2605.07755 different (error-control theory)

Is the need real?
Serving a hybrid under a fixed memory cap is a real need. Today people tune uniform KV and state widths by grid (2611.38968) or use GGA+PW for the state. The superseded term has no measured payoff. On natural text, choosing what to hide by detector does no better than random (2609.33759). For the recurrent state, low bits stall forgetting (2611.38968 §4.3; 2612.29580). So starving a head whose content is superseded keeps that content alive instead of removing it.

Strongest baseline to beat
GGA+PW-S8 for the state (4B: 69.83 vs STEP+PW 63.67), with the KV width chosen on a measured joint (b_kv, b_s) Pareto grid at equal packed bytes.
```

Sources: [GGA+PW](https://arxiv.org/html/2610.39931) · [Joint KV/state](https://arxiv.org/html/2611.38968) · [STEPQuant](https://arxiv.org/html/2609.38169) · [Positions Are Not Facts](https://arxiv.org/abs/2609.33759) · [SleepGate](https://arxiv.org/html/2603.14517v1) · [PI-LLM](https://arxiv.org/abs/2506.08184) · [TRIM-KV](https://arxiv.org/abs/2512.03324) · [QueEn](https://arxiv.org/html/2612.23010) · [AvoKV-E](https://arxiv.org/abs/2610.03007) · [RDKV](https://arxiv.org/pdf/2605.08317) · [ARKV](https://arxiv.org/html/2603.08727v1)

