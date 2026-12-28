# Codex: GO
```text
VERDICT: GO
Whether charging each precision cut for the KV bytes its changed continuation consumes changes the optimal state/KV allocation and improves capped accuracy remains open. Size unknown. Measure this first.

Steps
1. Generate freely under candidate plans on unlabelled prompts.
2. Multiply completion probability by agreement with the original model’s final answer.
3. Attribute changes to individual recurrent and KV heads.
4. Greedily minimize value lost per byte saved, including induced changes in generation length.

Closest full texts

[Joint Quantization](https://arxiv.org/html/2611.38968v1), 2026-11, §4.5, Eq.14. “We answer it by measuring ℒ on a grid of (b_kv,b_s) pairs and reading off the Pareto frontier”. Joint allocation already exists. Context length T is supplied externally. Uniform widths, no step 4.

[RLKV](https://arxiv.org/html/2510.08525v1), 2025-10, §3.2. “Then we apply RL with sparsity pressure to optimize the gating adapters based on a verifiable reward signal”. Free reasoning identifies KV heads. Uses correctness and sparsity, without recurrent-state pricing.

[EvolKV](https://arxiv.org/html/2509.08315v1), 2025-09, Algorithm 1, line 13. “r ← f(G̃)(1+λ CacheScore(S_g,c))”. Already multiplies downstream performance by cache utility. Equation 2 charges allocated layer capacities.

[GGA+PW](https://arxiv.org/html/2610.39931v1), 2026-10, §4, Appendix B.2. “Both stages are solved by global dynamic programming”. Individual state-head prices derive from writeback gradients, with a fixed aggregate bit budget.

[Cannot Forget, Cannot Stop](https://arxiv.org/html/2612.29580v1), 2026-12, Table 6. “Selective fp32 (slowest 10% of heads)”. Qwen3.5-9B excess budget hits fall from 21.4 to 2.6 percentage points. Establishes the mechanism and a competing head-selection rule.

Need and comparison
Hybrid reasoning deployments demonstrably lose completions. Joint Quantization reports 99.5% budget exhaustion at six-bit state versus 48.5% BF16. Neither result measures the proposed allocator’s gain.

Compare against joint grid search with GGA+PW and PM-KVQ inside each split, plus identical rollout search charging fixed-length bytes. Match calibration compute. Report held-out natural-end correctness and measured peak bytes. Separately test joint completion-and-agreement probability because multiplying marginal rates can misrank correlated failures.

Settings
Weights — GGA uses BF16, W4 transfer unknown.
Items — Joint uses 200 fixed GSM8K items, one seed. Selection effect unknown.
Sampling inherited — Both use 1/.95/20. Engine inheritance unverified.
Cap/metric — GGA allows 100K output tokens. Joint uses 4096, exhaustion above.
Exact window/KV/PM — [PM-KVQ](https://arxiv.org/html/2505.18610v2), §3, first token INT16, 16→8→4→2; Table 5 positional interpolation gains 1.66 points.
State/G — GGA retains 32 FP16 pivots; PW-S8 adds 18.92 points on 4B. Inherited clip .5 and λ .05 unverified.
Forgetting — [Forget Faster](https://arxiv.org/html/2611.40077v1), κ=2, 2B MATH-Dev 66.5→76%.
S — Error feedback raises six-bit GSM8K .105→.560. PW substitution effect unknown.

IDs (L = local listing only; other IDs opened)
arXiv:2611.12127 | part | 1 state precision changes length [L]
arXiv:2609.33759 | part | 2 stopping and answer preservation diverge [L]
arXiv:2608.15797 | different | 1 rescues candidates during decoding [L]
rStation:kv_cache_pareto_frontier/1 | part | 3 KV page upgrades [L]
arXiv:2611.07552 | different | 3 state projection [L]
arXiv:2607.16892 | part | 4 uncertain length reservation [L]
arXiv:2606.25519 | part | 1 quantization-induced inflation [L]
arXiv:2606.02011v2 | different | 2 loop rescue [L]
arXiv:2609.24298 | part | 4 bit/rank allocation [L]
arXiv:2612.29580 | part | 1,3 selective state precision
arXiv:2609.07966 | part | 2 constrained success, prompt-level routing
arXiv:2501.19392 | part | 3 adaptive KV precision [L]
arXiv:2610.15629 | different | 4 latency estimation [L]
arXiv:2608.07855 | part | 3 paired deletion effects [L]
sglang#51531 | part | 1 deployment cutoff effects [L]
arXiv:2608.04771 | part | 1 jointly controls reasoning length and eviction
arXiv:2505.18610v2 | part | 3 block sensitivity and KV allocation
arXiv:2612.21564 | part | 4 coupled residual allocation [L]
arXiv:2607.23047 | part | 3 sampled upstream plans [L]
arXiv:2606.00206 | part | 1 hesitation-induced inflation [L]
arXiv:2610.25431 | part | 4 task score versus retained KV tokens
arXiv:2609.02029 | part | 3 hybrid KV head residency [L]
arXiv:2610.29378 | different | 1 on-policy weight recovery [L]
arXiv:2612.11997 | part | 2 termination versus accuracy [L]
arXiv:2603.08727 | part | 4 resource-aware KV management [L]
2026.findings-acl.201 | part | 4 eviction and quantization [L]
arXiv:2611.23388 | part | 1 end-to-end quantization search [L]
arXiv:2609.37988 | part | 3 context-conditioned KV choices [L]
arXiv:2609.01587 | part | 3 causal restoration [L]
arXiv:2509.08315 | part | 2,4 multiplicative evolutionary fitness
arXiv:2510.01290 | part | 1,3 thought-aware compression [L]
arXiv:2605.05561 | different | 2 decoding control [L]
arXiv:2608.23599 | part | 4 page demotion [L]
arXiv:2611.28318 | part | 4 equal-byte evolutionary search [L]
arXiv:2502.04420 | part | 3 layer KV sensitivity [L]
arXiv:2609.39801 | part | 3 fixed-text token sensitivity [L]
arXiv:2611.38968 | part | 4 joint fixed-length frontier
arXiv:2402.02750 | different | 3 underlying codec [L]
OpenReview:Ha1JYBbjAn | part | 3 per-head KV loss [L]
arXiv:2610.03007 | part | 3 deletion value [L]
arXiv:2610.06479 | part | 2 future-logit fidelity [L]
arXiv:2612.18060 | part | 4 runtime KV reclamation [L]
arXiv:2512.01953 | part | 4 weight/cache frontier [L]
OpenReview:b6qQmQ2F13 | part | 4 reasoning memory frontier [L]
arXiv:2612.12939 | part | 3 memory-length state pruning [L]
arXiv:2612.07603 | part | 4 resting versus running state [L]
arXiv:2608.30386 | part | 3 decay-based compression [L]
arXiv:2612.22714 | part | 3 KV distortion weighting [L]
arXiv:2611.29497 | part | 4 utility-based cache actions [L]
arXiv:2512.12008 | part | 1 eviction reasoning outcomes [L]
arXiv:2609.25916 | part | 3 end-to-end fidelity [L]
arXiv:2410.14649 | part | 4 budget-preserving search [L]
arXiv:2610.39931 | part | 3 gradient-priced recurrent heads
arXiv:2510.08525 | part | 1,3 rollout-trained KV heads
doi:10.18653/v1/2026.eacl-industry.9 | part | 4 KV Pareto [L]
arXiv:2606.03928 | part | 3 stochastic eviction value [L]
arXiv:2101.08083 | part | 3 reliability attribution [L]
arXiv:2610.19934 | part | 2 termination failure [L]
arXiv:2510.10964 | part | 4 memory-optimal reasoning [L]
2026.eacl-industry.9 | part | 4 KV Pareto [L]
arXiv:2612.12635 | different | 2 forced termination [L]
arXiv:2610.05685 | part | 4 byte-matched precision/count [L]
arXiv:2606.02011 | different | 2 loop rescue [L]
arXiv:2611.37751 | part | 3 termination-aware expert allocation [L]
arXiv:2608.30564 | part | 3 model-level loss [L]
arXiv:2605.18475 | part | 4 reconstruction allocation [L]
arXiv:2609.38169 | part | 3 recurrent error sensitivity [L]
arXiv:2506.05345 | part | 4 compression versus reasoning compute [L]
arXiv:2610.36617 | part | 3 state rank allocation [L]
arXiv:2611.35589 | part | 4 Fisher allocation [L]
ACL:2026.eacl-industry.9 | part | 4 KV Pareto [L]
arXiv:2611.10096 | part | 3 coordinated KV precision [L]
arXiv:2506.08018 | part | 3 gradient layer importance [L]
arXiv:2611.40077 | part | 1 forgetting changes length
arXiv:2612.17776 | different | 4 hybrid serving throughput [L]
arXiv:2610.18642 | part | 4 additive precision costs [L]
arXiv:2509.12464 | part | 1 dense rollout calibration [L]
arXiv:2605.08317 | part | 4 joint eviction/bit allocation [L]
arXiv:2609.30950 | part | 3 recurrent Gramian prices [L]
arXiv:1811.08886 | part | 4 resource-constrained learned precision [L]
arXiv:2612.14202 | part | 4 unified KV policies [L]
doi:10.1137/15M1048070 | part | 3 variance attribution [L]
arXiv:2608.27513 | part | 3 decay-ranked state precision [L]
arXiv:2605.06675 | part | 4 rate-distortion KV allocation [L]
arXiv:2011.01625 | part | 3 causal coalition attribution [L]
arXiv:2505.18610 | part | 3 progressive KV allocation
arXiv:2612.12491 | different | 2 early answer branching [L]
```

# Claude: GO
```
VERDICT: GO
No published work prices a per-head state or KV width cut by its effect on free generations: whether the text still fits the memory left, the KV bytes of the tokens it adds or saves, and whether its answer matches the uncompressed model's. Fixed-text prices miss a large failure: at a 6-bit state, 99.5 % of GSM8K generations ran to the 4,096-token budget, against 48.5 % for bf16 (2611.38968 §6.6). How much per-head pricing on free text gains over fixed-text pricing at the same cap is size unknown. That gain (X vs G/N at equal cap) is the first measurement.

Closest works (full text opened)
- BreadthKV, arxiv.org/abs/2610.05685 (2026-10). §3 reports KV memory-time, which "counts both the budget and the output length". Shared: the bytes of longer outputs are charged. Differs: one bit width per model ("one bit-width per model and budget", §2), KV only, eviction, a token cap. Warning: "the per-head version scored below a fixed 4-bit width" (§5.2).
- MetaKV, 2609.07966 (2026-09). §3.1 scores "the proportion of test prompts answered correctly without exceeding the user's constraints". Shared: value = fits × right. Differs: needs correctness labels; picks one of 10 whole-prompt configs from predictions; no attribution to heads; no state.
- RLKV, arxiv.org/abs/2510.08525 (2025-10). Heads are scored on the model's own samples, with a reward "based solely on final answer correctness" (§3.2). Shared: head value comes from free generation. Differs: needs labels, evicts rather than lowering precision, prices no bytes or length.
- 2611.38968 (2026-11, arm S). It reads widths off "the Pareto frontier of memory against loss" at 512 tokens (§4.5), uses uniform widths, and cites the 99.5 % above.
- ThinKV 2510.01290 (2025-10): "pure quantization can inflate generation length by up to 5.1×" (§6.3). Precision is set by thought type and does not account for length.
- PM-KVQ 2505.18610: block sensitivity by a first-order Taylor score on 2,048-token RedPajama text (§3.2, §4.1.1). This is a fixed-text price.

Is the need real? Yes. Long-reasoning serving on hybrids under a per-request cap. Today people use uniform widths, or fixed-text sensitivity (GGA+PW, PM-KVQ) plus a token cap.

Baselines a plan must beat
- GGA+PW DP (arm G) and PM-KVQ.
- Plan-level search on the same free-generation value (MetaKV/EvolKV style), to show that attributing value to heads adds anything.
- A single global width (BreadthKV).
- Noise risk: 166/200 suffixes changed from cache construction alone (2607.28495), so per-head attribution needs paired seeds.

Settings (each also marked inherited or ours)
- Exit: ours (natural end, no forced end). Forcing an answer recovers a median 20 % of lost accuracy (2612.11997, listing).
- Cap: ours (by ledger). MetaKV measures peak (MAPE 7.7 %); BreadthKV charges memory-time.
- Items: ours (chosen because the original ends). bf16 itself hit the budget 48.5 % of the time (2611.38968).
- S arm: ours (S without error feedback). With feedback, 6-bit state rises from .105 to .560 on GSM8K (2611.38968).
- PM-KVQ widths: inherited (user). Paper uses 16>8>4>2 and shrinks only once the budget is full (§3.1).
- Added forgetting: hand-found, kappa 2 planned (step 193). Doubling decay cut length 11.7–18.6 % and raised accuracy from 66.5 to 76.0 (2611.40077, listing).
- Sampling: inherited (model card; engine side still OPEN). A fixed seed gives about 12× the per-token KL of fresh draws (RER-Q, listing).
- Exact window: inherited (user). Sinks matter: up to 81 % key error cut (2508.04257, listing).
- Running state precision: inherited (PW). BF16 running state lost 11.1 points (2612.07603, listing).
- Others (W4 AWQ, KIVI g128 + Hadamard, PW queue 8): no published work sets them otherwise for this comparison.

ids
2610.05685 part (one global width)
2609.07966 part (labels, whole-prompt configs)
2510.08525 part (labels, eviction)
2611.38968 different (fixed-text grid)
2510.01290 different (fixed type-to-precision rule)
2505.18610 different (fixed-text Taylor)
2610.39931 different (FP snapshot cost)
2509.08315 part (labelled fitness, layer groups, no length)
2510.10964 part (memory counts tokens; global configs)
2607.16892 different (reservation only)
2612.29580 different (diagnosis, listing)
2611.37751 part (termination-aware, weights, listing)
2606.02011v2 different (listing)
2612.11997 different (listing)
2608.04771 different (listing)
2612.07603 different (listing)
Seen only in listing: all marked "listing", plus 2611.40077 and 2508.04257.
Would not open as PDF: 2610.05685 and 2510.10964 (HTML read instead).
```

Sources:
- [BreadthKV 2610.05685](https://arxiv.org/html/2610.05685)
- [MetaKV 2609.07966](https://arxiv.org/html/2609.07966)
- [RLKV 2510.08525](https://arxiv.org/html/2510.08525)
- [Joint KV + state quantization 2611.38968](https://arxiv.org/html/2611.38968)
- [ThinKV 2510.01290](https://arxiv.org/html/2510.01290)
- [PM-KVQ 2505.18610](https://arxiv.org/html/2505.18610)
- [EvolKV 2509.08315](https://arxiv.org/html/2509.08315)
- [Not All Bits Are Equal 2510.10964](https://arxiv.org/html/2510.10964)

