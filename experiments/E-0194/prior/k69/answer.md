# Codex: GO
```text
VERDICT: GO
Whether conditioning the next state-or-KV head downgrade on previous downgrades improves naturally completed correct answers at equal runtime bytes remains unmeasured. Size unknown.

Steps
1. Generate complete reference trajectories and retain next-token distributions.
2. Replay randomized joint head-width configurations with recurrent writeback, measuring summed KL.
3. Learn conditional marginal damage for each candidate downgrade.
4. At capacity, repeatedly choose the least damage per reclaimed byte across both memories.

Closest full texts

Shin, 2026-11 https://arxiv.org/pdf/2611.38968
§7.2 “We leave a mixed-precision scheme to future work.” §4.5 already optimizes both memories jointly by grid search. §7.1 finds only +0.003 nats interaction at KV4/S6 on 4B. But §7.2 finds +0.575 summed isolated versus +1.049 simultaneous state-layer damage on 0.8B. Neither establishes allocation gains.

CoopQ, 2025-12 https://arxiv.org/pdf/2509.15455
p.3 “each layer is quantized across M random permutations”. Estimates marginal damage and interaction covariance, then optimizes weight precision offline. Strong precedent for steps 2–3.

MixQuant, 2026-12 revision https://arxiv.org/pdf/2607.23047
§4.1 “The resulting table depends on (ℓ, b) alone and serves every budget.” Random upstream precision and greedy efficiency allocation already exist. Averaging removes configuration dependence, and allocation concerns weights.

GGA+PW, 2026-10 https://arxiv.org/pdf/2610.39931
§4.2.3 “Both stages are solved by global dynamic programming”. Gradient-weighted state-head costs, frozen deployment widths. Appendix D reports 4B token-limit failures falling from 36.66% with STEP@4 to 4.61% with GGA@4+PW.

PM-KVQ, 2026-07 revision https://arxiv.org/pdf/2505.18610
§3.1 “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. Already performs step 4's trigger. §3.2 uses gradient-derived block budgets for KV alone.

File IDs († listing/project notes only)
2611.38968 | part | joint uniform grid
2610.39931 | part | gradient state DP
2505.18610v2 | part | progressive block KV
2505.18610 | part | same method
2607.23047 | part | averaged randomized contexts
2609.38169† | part | state error propagation and allocation
2609.30950† | part | Gramian state damage
2608.27513† | part | decay-based state precision
2610.15139† | part | learned state-layer allocation
NeurIPS2026-LCFM-173810† | part | same state allocation
NeurIPS2026:173810† | part | same state allocation
2611.07552† | part | heterogeneous state ranks
2610.36617† | part | spectral state ranks
2609.02029† | part | hybrid KV residency
rStation:kv_cache_pareto_frontier/1† | part | page precision upgrades
OpenReview:Ha1JYBbjAn† | part | KV head interactions
2610.18642† | part | additive KV allocation
2506.08018† | part | gradient KV allocation
2502.04420† | part | KV configuration search
2611.10096† | part | coordinated KV precision
2612.18060† | part | dynamic KV reclamation
2612.14202† | part | KV policy execution
2610.06479† | part | future-logit KL eviction
2609.24298† | part | KV bit-rank optimization
2605.06675† | part | separable rate-distortion
2605.08317† | part | eviction and quantization
2608.23599† | part | attention-based rate allocation
2606.24033† | part | separable key-bit costs
2612.22714† | part | query-weighted distortion
2610.19605† | part | key-pair precision
OpenReview:yjr2jX41qO† | part | channel precision
2612.21564† | part | KL-selected codec bits
2609.37988† | part | trained KV selector
2609.07966† | part | configuration outcome prediction
2610.25431† | part | joint cache-plan search
2509.08315† | part | evolutionary KV search
2510.08525† | part | learned head selection
2611.28318† | part | equal-byte genetic search
2410.14649† | part | constrained level switches
2509.12019† | part | divergence-based weight search
2605.18475† | part | reusable weight preferences
2608.30564† | part | coupled MoE plan selection
2609.25916† | part | cross-layer loss search
2609.01587 | part | global versus isolated restoration
2609.18916† | part | joint expert removal costs
OpenReview:34VlQmtqkM† | part | composed compression damage
2610.29378† | part | generated trajectory distillation
2101.08083† | different | variance attribution
doi:10.1137/15M1048070† | different | averaged coalition effects
2011.01625† | different | causal attribution
2611.40077† | different | alters forgetting

Need and comparison
Hybrid reasoning servers already face termination failures and growing KV demand. Compare against GGA+PW combined with progressive PM-KVQ, optimizing their shared split across feasible budgets, plus the joint grid and simple early-layer protection. Include an identical randomized-replay allocator with additive costs to isolate conditioning.

Settings
Weights — GGA uses BF16 (§5.1), W4 transfer unknown.
Items — Shin uses 200 fixed GSM8K problems, no completion selection. Selection effect unknown.
Sampling inherited — GGA §5.1 matches 1/.95/20. Engine unverified.
Cap — GGA Appendix B charges PW 1.03125 extra bits/value. Verify actual peak.
Window/KV — PM-KVQ uses groups 128 and 16/8/4/2. Port effect unknown.
State inherited — PW8 matches. Correction clip/lambda unverified.
Forgetting — 2611.40077† doubles decay, reducing MATH-500 length 11.7–18.6%.
S — Shin §6 reports KV4/S6 accuracy .100→.555 with feedback. Refit grid with PW and charge feedback.
G/N — adapted menus and omitted scaling have unknown effects.
Metric — GGA allows 100K and repetition stops. Natural-end comparison unresolved.

All five selected PDFs opened. No failed opens.
```

# Claude: GO
```
VERDICT: GO — nobody has published a per-head cost that covers both recurrent state and KV and is measured from joint random lowering on the model's own long texts, so the gap to today's best plan is "size unknown". The first measurement is X against arm G (GGA+PW) at matched bytes: rank agreement of the costs and accuracy.

Closest works (opened in full unless marked):
- arXiv:2605.02404 (2026-05), Statistically-Lossless Quant. §3.3: "random permutations… average marginal contribution", KL/EAR, then an ILP knapsack. Same: joint sampled damage and KL. Differs at the unit step: weight groups only, no KV, no state. App. G.1, Table 19: Shapley vs linear KL 0.0196/0.0199 at 4.5 b, 0.0098/0.0091 at 6.5 b, for 10–100x the passes. So for weights, joint sampling buys almost nothing.
- arXiv:2607.12266 SaturQ (2026-07). App. B, Table 5: summed isolated sensitivities are 5.9x (30B) and 3.5x (32B) the Shapley values. §6: "Saturation is a property of activation quantization." For weight-only, summed sensitivities fit well. Differs: modules, not caches. Cache rounding is activation-like, which is the case for your step.
- arXiv:2610.39931 GGA+PW (2026-10). Eq. 8 is a gradient cost from FP snapshots of 32 WikiText 2K segments, solved by DP. App. B.5 "excludes… full-attention KV caches." §3.1 measures one head at a time, as a diagnostic only. 4B @4-bit: 69.83 vs FP16 74.27.
- arXiv:2611.38968 (2026-11). §4.5: "measuring ℒ on a grid"; uniform widths; "leave a mixed-precision scheme to future work". §7.1: KV×state excess ≈ +0.03 nats; "allocated almost independently".
- arXiv:2608.08684 RippleKV (2026-08): one layer at a time, KL, eviction budgets, not bits.

Ids:
2610.39931 part (cost source, no KV) | 2611.38968 part (uniform grid) | 2605.02404 part (weights) | 2607.12266 part (modules) | 2509.12019 AMQ part (surrogate, weights) | 2608.08684 different (one-at-a-time, eviction) | OpenReview:Ha1JYBbjAn part (KV-only per-head interactions; would not open) | 2609.24298 different (KV-only distortion) | 2502.04420 different (layer screen) | 2505.18610 different (layer, KV-only) | 2610.18642 different (additive gradient) | 2605.08317 different (KV rate-distortion) | 2608.27513 different (decay rule) | 2609.38169 different (analytic) | 2609.30950 different (Gramian) | 2610.15139/NeurIPS-173810 part (learned per-layer state allocation collapses) | 2611.07552 different (rank) | 2612.28739 different (rank) | 2611.28318 different (GA, weights) | 2610.25431 different (eviction search) | 2609.33923 different (weights probe) | 2605.18475 different (weights) | 2612.21564 different (Ouro KV) | 2609.02029 different (residency) | doi:10.1137/15M1048070 part (theory of joint attribution) | 2612.27765 AOD different (per-head KV knapsack; seen only in a listing)

Is the need real? Yes. A user of a hybrid model with a fixed memory today takes GGA+PW for state beside a fixed KV width, or the uniform grid from 2611.38968. Nobody prices state bytes against KV bytes per head. The weight-only evidence above says joint sampling adds little. The activation-like evidence (SaturQ) says it can add a lot, and recurrent state is activation-like.

Strongest comparator: GGA+PW cost plus DP at the bytes left beside the KV (arm G). Also an additive KL fit over the same random replays (SaturQ's "fit-add"), so the gain from interactions is isolated from the gain from replay data.

Settings:
- Exact window: PM-KVQ also keeps the first token exact (in the file notes, not opened).
- State codec PW: inherited from 2610.39931.
- Calibration: GGA uses WikiText 2K snapshots; ours replays self-generated full texts.
- Error feedback: 2611.38968 shows S6 GSM8K 0.105 → 0.560 with it; it is left out of arm S.
- Write correction clip/lambda: inherited.
- The others (weights W4, items, cap, KV code, metric) are not set otherwise by any published work. Sampling is OPEN.
```

The verdict is GO, but narrowly. The real open question is the state-versus-KV byte exchange per head, measured on your own texts. The case for joint random lowering over gradients is weak for weights and only plausible for caches. A cheap first check is how well additive and joint costs agree on rank on the replays you already have.

Sources:
- [arXiv:2605.02404](https://arxiv.org/html/2605.02404v2)
- [SaturQ arXiv:2607.12266](https://arxiv.org/html/2607.12266)
- [GGA+PW arXiv:2610.39931](https://arxiv.org/html/2610.39931)
- [arXiv:2611.38968](https://arxiv.org/html/2611.38968)
- [RippleKV arXiv:2608.08684](https://arxiv.org/html/2608.08684)
- [KL Lens arXiv:2604.13440](https://arxiv.org/abs/2604.13440) (abstract only)
- [AOD arXiv:2612.27765](https://arxiv.org/pdf/2612.27765v1) (search listing only)
- [KV-COBRA](https://arxiv.org/pdf/2609.24298) (search listing only)

