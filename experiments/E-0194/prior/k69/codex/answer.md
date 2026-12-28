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