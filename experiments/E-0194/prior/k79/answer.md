# Codex: GO
```text
VERDICT: GO
Whether signed completion-value pricing improves naturally finished correct answers over existing joint memory allocations at equal measured peak bytes remains unmeasured. Size unknown.

THE STEPS
1. Estimate the remaining token allowance from resident memory.
2. Probe uncompressed hidden states for completion probability within that allowance, without correctness labels.
3. Measure each head’s stored rounding error’s effect on next-token probabilities.
4. Sum those changes weighted by continuation-value differences, retaining sign.
5. Lower beneficial heads immediately, then minimize harm per reclaimed byte across both memories during decoding.

CLOSEST FULL TEXTS

SurvGL, 2026-12 https://arxiv.org/pdf/2612.18160
§2, p.2 “Instead of directly parameterizing the survival function, we model the discrete-time hazard function.”
Essentially supplies step 2 by complementing survival. No compression intervention.

Cannot Forget, Cannot Stop, 2026-12 https://arxiv.org/pdf/2612.29580
Appendix D, Table 11 “Change in log p(</think>) at the fp32 stop (nats)” bf16 −1.59/−1.87.
Measures signed stopping damage under replay. Protects slow heads, without pricing alternative continuations.

GGA+PW, 2026-10 https://arxiv.org/pdf/2610.39931
§3, Eq.8 and p.7 “Both stages are solved by global dynamic programming”
Prices recurrent heads using squared gradient-weighted residuals. Sign disappears before allocation.

PM-KVQ, 2026-07 https://arxiv.org/pdf/2505.18610v2
§3.1 “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”
Eq.5 uses absolute gradient-residual products per transformer block. Shares online shrinking, loses sign and recurrent choices.

Joint KV-Cache and Recurrent-State Quantization, 2026-11 https://arxiv.org/pdf/2611.38968
§2 “use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
§6.1 finds 4B four-bit KV/state excess NLL +0.001/+0.825 respectively. Establishes the allocation problem.

NEED AND COMPARISON
Hybrid reasoning deployments already protect recurrent precision while compressing growing KV. Compare against GGA+PW combined with progressive KV allocation, optimizing the split, plus a sign-ablated identical allocator. MultiAlloc Table 1 beats PM-KVQ 46.35 versus 44.95 at 423 MB on Llama-3-8B.
https://arxiv.org/pdf/2610.18642

First measure whether predicted beneficial downgrades actually improve free-running completion AND correctness, including originally unfinished items and probe runtime memory. Earlier wrong endings can improve the pricing objective.

LOCAL IDS
Listed-only unless opened above or identified below. No attempted closest PDF failed.

arXiv:2611.12127 | part | recurrent rounding changes termination
rStation:kv_cache_pareto_frontier/1 | part | selective KV page upgrades
arXiv:2610.15709 | part | preserves recurrent writes
arXiv:2606.25519 | part | compression-induced length inflation
arXiv:2611.07552 | different | projected recurrent storage
NeurIPS2026:flips-not-random | part | beneficial and harmful quantization outcomes
arXiv:2607.05316 | part | linear remaining-length probe, PDF opened
arXiv:2609.07966 | part | predicts constrained success at admission
arXiv:2609.02029 | part | hybrid per-head KV residency
arXiv:2609.37988 | part | trained context-conditioned precision
arXiv:2509.08315 | part | task-fitness cache allocation
arXiv:2501.19392 | part | adaptive KV quantization
arXiv:2610.19605 | part | key precision by pair norms
arXiv:2510.08525 | part | rollout-trained head retention
arXiv:2610.11245 | different | read precision versus resident bytes
arXiv:2612.29580 | part | signed stopping-logit replay
arXiv:2505.18610v2 | part | progressive unsigned block pricing
arXiv:2611.38968 | part | joint uniform-width frontier
arXiv:2603.10335 | part | predicts length for KV reservation, PDF opened
arXiv:2605.18475 | part | global precision allocation
arXiv:2607.11317 | different | repetition-triggered decoding intervention
arXiv:2611.29497 | part | online utility-based cache actions
arXiv:2603.08727 | part | resource-adaptive KV management
arXiv:2610.25431 | part | task-scored layer allocation
OpenReview:34VlQmtqkM | part | composable marginal quality estimates
arXiv:2502.04420 | part | calibrated layer precision
OpenReview:Ha1JYBbjAn | part | per-head precision and scale timing
arXiv:2612.12635 | different | forced termination
arXiv:2611.37751 | part | termination-sensitive expert precision
arXiv:2605.23200 | part | expected attention retention
arXiv:2611.28318 | part | equal-byte search by NLL
arXiv:2606.00206 | part | correct answers before failed termination
arXiv:2510.01290 | part | thought-conditioned KV precision
arXiv:2606.03928 | part | stochastic value-aware eviction
arXiv:2611.35589 | part | unsigned Fisher budget allocation
arXiv:2609.24298 | part | joint KV distortion optimization
arXiv:2608.28911 | part | semantic precision assignment
arXiv:2612.11997 | part | compression-induced nontermination
arXiv:2610.36617 | different | recurrent rank allocation
arXiv:2608.04771 | part | cache compression changes generated length
arXiv:2610.19934 | part | termination failure after pruning
OpenReview:yjr2jX41qO | part | channel-specific KV precision
arXiv:2605.08317 | part | rate-distortion eviction and precision
arXiv:2610.06479 | part | future-logit KL eviction
arXiv:2609.39801 | part | sensitive-token logit correction
arXiv:2612.21564 | different | internal loop precision by KL
arXiv:2608.30386 | different | decay-based checkpoint compression
arXiv:2607.23047 | part | mixed-precision sensitivity search
2026.findings-acl.201 | part | eviction and quantization
ACL:2026.findings-acl.201 | part | same HqeKV record
acl:2026.findings-acl.201 | part | same HqeKV record
NeurIPS2026-156960 | part | first-order decision-flip prediction
arXiv:2612.22714 | part | query-weighted KV distortion
arXiv:2609.25916 | part | curvature-aware allocation
byteshape-2026-07 | part | fidelity versus directional effects
arXiv:2612.18060 | part | dynamic precision reclamation
arXiv:2610.39931 | part | squared writeback adjoint and DP
arXiv:2609.38169 | part | propagated recurrent-error cost
arXiv:2609.30950 | part | Gramian-weighted recurrent distortion
arXiv:2611.10096 | part | coordinated KV precision
arXiv:2608.27513 | part | decay-ranked recurrent precision
arXiv:2609.20511 | part | termination preference mismatch
arXiv:2610.18642 | part | gradient-weighted KV allocation
arXiv:2605.03562 | part | model-visible head distortion
arXiv:2611.40077 | part | decay intervention changes length, PDF opened
arXiv:2609.04490 | part | recurrent write-error feedback
arXiv:2611.26322 | part | signed goal-weighted numerical residuals
arXiv:2612.12491 | different | answer-based early exit
arXiv:2607.00686 | part | adjoint-weighted adaptive discretization
arXiv:2612.14202 | different | mixed-precision serving infrastructure
arXiv:2512.19206 | part | query-aware KV precision
arXiv:2605.06675 | part | rate-distortion bit allocation
arXiv:2506.08018 | part | gradient-ranked KV layers
arXiv:2505.18610 | part | original progressive KV method

SETTINGS
Weights | Joint §2 leaves weights untouched. W4 interaction unknown.
Items | GGA p.9 samples five responses on AIME/HMMT, two elsewhere. Completion-conditioned selection effect unknown.
Sampling, inherited | GGA p.9 confirms 1/.95/20. Engine inheritance unverified.
Cap | Joint §6.3 charges 16 residual bits per state value for feedback.
Exact window | PM §3 retains first token INT16 additionally. Isolated effect unknown.
KV code | PM Table 4 equivalent versus direct shifts gives 38.33 versus 12.08 AIME pass@1.
State codec | GGA Table 1 PW-S8 raises 4B GGA@4 from 50.92 to 69.83.
Correction, inherited | Clip .5 and lambda .05 unverified.
Forgetting | κ=2 shortens MATH-500 thinking 11.7–18.6%. https://arxiv.org/pdf/2611.40077
PM-KVQ | Native 16/8/4/2. §4.4.3 positional interpolation adds 1.66 points at 2048 calibration tokens.
GGA | Table 1 GGA+PW beats STEP+PW by 6.16 points at @4.
Joint | §6 GSM8K KV4/S6 feedback raises .100 to .555. Refit grid with PW.
Metric | GGA allows 100K tokens and repetition stops. Natural-end-only effect unknown.
```

# Claude: GO
```
VERDICT: GO
Remaining open point: no published method sets per-head state and KV widths by a signed, label-free price, i.e. the change in next-token probabilities weighted by a probe's estimate of P(ends within the tokens memory still allows). How much the best rule today (GGA+PW cost + DP, or RTAQ-style termination protection + Fisher knapsack) loses at a fixed 2–8 bit cap is unmeasured. The first job is to measure that gap.

Closest works (full text opened unless marked):
- arXiv:2611.37751 RTAQ (2026-11), §3.2: "an expert is termination-aware if it is activated on at least a fraction τ of the closing positions"; the rest go to a "multiple-choice knapsack" with Fisher sensitivity. Shared: allocation aimed at ending the trace. Differs at the observe and decide steps: weights only (MoE), offline, protection by routing counts, no probe, no KV or state.
- arXiv:2612.29580 (2026-12), App. A: "retains 10% of heads in fp32, chosen by the share of fp32 decode updates bf16 would discard". Table 1 (9B): 88% [77,99] of excess budget hits removed; a random 10% removes −2%. Table 6 (4B): still −3.7 acc / +4.0 hits vs fp32. Shared: per-head state choice aimed at budget hits. Differs: 16-bit only; log p(</think>) is a diagnostic (App. D), not a criterion; no KV, no byte budget.
- arXiv:2611.38968 (2026-11), §2: "We therefore use uniform group quantization within each memory"; §7.2 "We leave a mixed-precision scheme to future work". Shared: joint KV and state on Qwen3.5-4B. Differs: one width per memory, picked from the frontier by hand.
- arXiv:2607.05316 (2026-07), §2.2: a linear probe regresses r_t=T−t. It is not P(end ≤ K), and no application is built. Shared: the probe step. Differs: no use for memory; non-thinking 7–8B models.

Ids from the files:
2612.29580 part (head choice for stopping; criterion and widths differ)
2611.37751 part (termination-aimed knapsack; weights only, offline)
2611.38968 part (joint KV+state; uniform)
2607.05316 part (probe only)
2603.10335 part (length probe; no quantization)
2611.12127 part (bf16 state lengthens traces; no allocation)
2605.02404 part (agreement metric; not used for allocation)
2609.24322 part (label-free gap allocation; retrieval)
2611.07552 / 2612.28739 part (per-head state rank by energy; no termination weight)
2609.07966 part (admission-time choice by predicted correctness; whole-prompt, uses labels)
2505.18610 different (whole-layer KV widths)
2606.15007, 2604.12374 different (SR at 16 bit)
2612.12635, 2610.19934, 2612.12491 different (force or steer stopping; no allocation)
2610.15709, 2611.01864, 2610.15139 different (codec mechanisms)
2610.14754, 2606.26472 different (eviction)
QBitDelta (rs-12098009) and 2610.05685: seen only in a listing; QBitDelta's page would not open.

Is the need real: yes. 2612.29580 shows that which 10% of heads is chosen decides 88% vs −2% of the budget-hit damage. 2611.38968 shows S6 RTN at 99.5% cap hits. People who meet it today use one width per memory, or 16-bit SR / fp32 on the slowest heads.

Strongest baselines to compare against: arm G (GGA+PW cost + DP). Add the 2612.29580 rule (slowest heads by discarded-update share, label-free) as a cheap ranking, and the RTAQ protect-then-Fisher-knapsack scheme ported to heads.

Settings:
- Head selection: 2612.29580 shows it matters (random vs discarded-share, 88 pts). Ours is new.
- State codec: 2611.38968 error feedback lifts S6 from .105 to .560. Left out of arm S because it costs bytes (inherited from our record).
- Generation cap: 2611.38968 uses 4,096, with 48.5% of bf16 traces hitting it; 2612.29580 uses 32K. Cap-hit rates depend on the cap, so our class lengths decide the result.
- Item selection (only items the original ends): no published work selects this way. It favours a termination-weighted price; a fresh locked set is still owed.
- Exact window: PM-KVQ also keeps the first token exact (inherited, from the record).
- Sampling at temperature 1: matches 2611.38968.
- Metric (natural end only), KV code and weights: no published work sets them otherwise.
```

Sources:
- [RTAQ](https://arxiv.org/html/2611.37751)
- [2612.29580](https://arxiv.org/html/2612.29580v1)
- [2611.38968](https://arxiv.org/html/2611.38968)
- [2607.05316](https://arxiv.org/html/2607.05316)
- [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1)
- [ReasonAlloc](https://arxiv.org/pdf/2606.11164)
- [Spend Bytes on Breadth](https://arxiv.org/html/2610.05685)
- [DualGate](https://arxiv.org/pdf/2612.41054)
- [RateQuant](https://arxiv.org/html/2605.06675v2)

