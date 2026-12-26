# Codex: GO
```text
VERDICT: GO — Whether conditioning each block/head downgrade on surviving evidence changes the optimal memory split or improves equal-byte accuracy remains unmeasured; size unknown.

The proposed decision
1. Identify old content represented in both memories.
2. Measure the incremental prediction loss of degrading either representation given the other's current fidelity.
3. Exchange bytes between KV blocks and recurrent heads according to those conditional costs.
4. Recompute the split as context grows.

Closest published work

Shin, November 2026
https://arxiv.org/html/2611.38968v1
§7.1: “the two memories can be allocated almost independently.”
Already formulates the joint budget, measures interactions and searches precision pairs. At KV4/S4, excess loss is +0.029 nats on 0.8B, +0.047 on 2B and −0.002 [−0.009,0.005] on 9B. This is strong evidence against a large aggregate benefit. But §4.4 extrapolates longer-context footprints holding 512-token loss fixed. No content-conditioned block/head exchanges.

Li et al., December 2026 revision
https://arxiv.org/html/2610.14754v2
§4.1: “GateSight scores entry i” using recurrent signals; Appendix B, deployed label versus Shapley rank correlation +0.901.
Predicts KV utility from recurrent writes and decay. It does not vary recurrent fidelity or price substitution.

Kwon et al., September 2026
https://arxiv.org/html/2609.27470v1
§3.3: “Later eviction steps reuse the scores assigned when each chunk was processed.”
DeltaS uses state drift for streaming KV eviction. State storage remains fixed.

Huang et al., October 2026
https://arxiv.org/html/2610.39931v1
§4.2.2: “The sum of these head costs then forms the global allocation objective.”
GGA allocates recurrent precision using future-loss gradients. Its additive objective excludes KV interactions.

Afendulev et al., September 2026
https://arxiv.org/html/2609.04434v1
§4: “rec-only collapses to zero.”
Selective memory resets establish pronounced retrieval specialization. They challenge the premise that the same exact evidence survives in both stores.

File IDs — † listing/project notes only; unmarked full texts opened. No failed full-text opens.

arXiv:2611.38968 | part | joint precision frontier and aggregate interaction
arXiv:2610.14754v2 | part | recurrent predictors guide KV retention
arXiv:2610.14754 | part | same GateSight work, revised text inspected
arXiv:2609.27470 | part | recurrent drift guides KV eviction
arXiv:2610.39931 | part | additive recurrent-head allocation
arXiv:2609.04434 | part | cross-memory causal isolation
2026.findings-emnlp.2061 † | part | published version of isolation study
arXiv:2611.01909 † | part | recurrent addressing versus KV answers
arXiv:2612.08134 † | part | visual evidence across memory stores
arXiv:2609.25053 † | part | incremental state contribution during transfer
arXiv:2612.21548 † | part | training changes which store retrieves
arXiv:2612.20573 † | part | masks competing attention access
arXiv:2612.23920 † | part | tests recurrent-to-KV information transfer
arXiv:2609.32942 † | part | retrieval handoff between pathways
arXiv:2612.01267 † | part | memory specialization and state coding
arXiv:2612.04321 † | part | record-specific deletion across pathways
arXiv:2612.06276 † | part | learned routing between stores at fixed retention target
github:Jeevash23/inside-deltanet-hybrids † | part | recurrent ablation and memory horizon
arXiv:2606.27510 † | part | conditional causal interaction attribution
arXiv:2609.02029 † | part | sequential KV-head calibration with native state
OpenReview:b47jrUdTcU † | part | hybrid KV retention only
arXiv:2610.36950 † | part | hybrid prompt KV coding only
rStation:kv_cache_pareto_frontier/1 † | part | mixed-precision KV pages only
rStation:kv_cache_pareto_frontier/9 † | different | decode-cost crossover, not quality allocation
arXiv:2611.07552 † | part | heterogeneous state ranks
arXiv:2612.28739 † | part | online state rank compression
arXiv:2610.36617 † | part | spectral state-rank allocation
arXiv:2612.12939 † | part | horizon-sensitive state pruning
arXiv:2609.38169 † | part | propagated recurrent quantization error
arXiv:2608.27513 † | part | decay-based state precision
arXiv:2609.30950 † | part | recurrent readout distortion
arXiv:2608.30386 † | part | decay-aware checkpoint compression
arXiv:2611.14246 † | part | runtime recurrent-state compression
arXiv:2605.08317 † | part | joint KV eviction and bit allocation
arXiv:2605.06675 † | part | rate-distortion KV allocation
arXiv:2610.18642 † | part | additive KV precision allocation
arXiv:2609.24298 † | part | joint KV bit/rank optimization
OpenReview:Ha1JYBbjAn † | part | interactions within KV precision
arXiv:2612.21564 † | part | internal residual-codec bit allocation
arXiv:2610.25431 † | part | multiobjective KV layer allocation
arXiv:2609.37988 † | part | context-conditioned KV compression
arXiv:2612.18060 † | part | runtime KV block downgrades
arXiv:2505.18610 † | part | progressive KV precision
arXiv:2505.18610v2 † | part | revised progressive KV precision
arXiv:2610.02235 † | part | retained versus compensated KV evidence
arXiv:2505.24133 † | part | redundancy within KV
arXiv:2611.25433 † | part | redundancy-aware KV compression
arXiv:2612.17776 † | different | joint prefix reuse and recomputation
arXiv:2612.07603 † | different | resting versus active state precision
arXiv:2611.26153 † | different | migration and scheduling
arXiv:2610.41508 † | different | prefix checkpoint placement
arXiv:2612.14202 † | different | KV execution backend

Need and decisive comparison

Hybrid serving has a real memory problem. Shin §6.3 reaches 40% of BF16 footprint versus 70% for either single-memory strategy at 512 tokens. This establishes the value of joint compression alone.

Compare against Shin's exhaustive joint frontier and a stronger constructed baseline combining GateSight with GGA+PW, optimizing their split independently at each length and charging all auxiliary storage.

First measure paired block/head four-way interventions on identical records, with unrelated-record controls. Test whether interaction changes the preferred equal-byte exchange and improves held-out retrieval and generated reasoning accuracy. If rankings and accuracy remain unchanged, stop.
```

# Claude: STOP
```
VERDICT: STOP
The core premise has already been measured. In a hybrid, KV error and recurrent-state error interact only weakly, and the interaction is super-additive. That is the opposite sign from the overlap discount the method would price. A researcher who uses two separate sensitivities loses about 3% of the joint loss, and nothing at 9B (arXiv:2611.38968 §7.1).

Closest works
- arXiv:2611.38968 (2026-11, HTML read). Abstract: "The two errors are only weakly super-additive, so the memories can be allocated almost independently." §7.1: "real but small, about 3% of the joint loss at small scale, and it vanishes at 9B" (+0.029/+0.047/−0.002 nats). Shared: one budget split between KV and state, priced jointly. Differs at the "when" step: uniform widths only, measured at 512 tokens (checked at 1,024 on 4B), no per-head or per-block pricing (§2, §7.2).
- arXiv:2612.23920 (2026-12, first 100k of 180k characters read). §4.4: "KV∗-only shifts 93.7-100% of outputs ... S∗-only shifts at most 3%." §5: decodable state "need not govern either the answer". Shared: what each memory still holds of old content. Differs: no compression and no allocation. It shows little usable duplicate content, so there is little overlap to discount.
- arXiv:2610.14754v2 GateSight (2026-12; PDF would not open, first 100k of HTML read). Uses GDN signals to predict KV utility. The state is a fixed cost ("all 48 GDN states occupy a fixed 144 MB"), so it is not co-allocated. Differs at the pricing step: the state is a predictor, not a stand-in.
- arXiv:2608.30386 DASC (2026-08; PDF would not open, first 100k of HTML read). §3.2: removing KV gives zero accuracy, removing state checkpoints "changes it by at most one point", but this "does not establish general state redundancy". The state budget does not depend on what the KV holds.

What is left: per-head or per-block conditional prices as the text grows past T⋆≈768. The size is unknown. Uniform-level results (wrong sign, ~3%) and the swap results (state carries ≤3% of answers) suggest it is small. Neither would turn an independent allocation into a different one.

Need: real. Engines must split memory. Today SGLang uses a fixed --mamba-full-memory-ratio (0.9) and vLLM a unified block size (seen in a search summary only). Research practice is a measured grid with a Pareto frontier (2611.38968 §4.5).
Baseline to beat: independent per-memory sensitivities plus a joint (b_kv, b_s) grid frontier (2611.38968), with GGA+PW for state widths (2610.39931).
Search listing only: IMPQ 2509.15455 and CLADO 2307.05657, pairwise interaction terms for weights only.

IDs
2611.38968 same (pricing step, interaction measured)
2612.23920 part (overlap measured, no allocation)
2610.14754 part (state predicts KV, no co-allocation)
2608.30386 part (state redundant only for recall, separate budgets)
2026.findings-emnlp.2061 part (KV-only/recurrence-only division of labour)
2609.04434 part (same division, no budget)
2612.21548 different (training changes memory roles)
2612.20573 part (softmax free-riding = overlap; no allocation)
2612.01267 different (state codec only)
2609.02029 different (KV residency, state native)
2610.39931 different (state only; baseline)
2609.30950 different (state only)
2612.21564 part (codec coupling via a shared anchor, not KV/state)
2609.24298 different (KV only)
2611.07552 different (state rank only)
2612.28739 different (state rank only)
2609.25053 different (cross-model transfer)
2612.17776 different (prefix caching, no precision)
2612.07603 different (state precision only)
2510.10964 different (dense models, no state)
```

