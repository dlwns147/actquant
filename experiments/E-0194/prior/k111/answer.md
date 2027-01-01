# Codex: GO
```text
VERDICT: GO — Whether regenerating calibration text after each allocation change improves naturally completed correct answers at equal runtime memory remains unmeasured (size unknown).

What is proposed
1. Generate text with the current compressed configuration.
2. Measure each possible state or KV head downgrade by reverse KL against the original model or by loss of separation between its own answer and alternatives.
3. Take the downgrade with least loss per byte saved.
4. Regenerate, rescore and repeat until the budget fits.

Closest published work

Kotlar, October 2026, technical blog
https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget
“priority = added calibration KL / bytes saved” (Allocating precision). Step 3 already exists. Scores come from isolated KV heads.

LoopKV, November 2026
https://arxiv.org/pdf/2611.04137
“keep every other cell exact, and measure the KL on 16 of the model’s own long generations” (§3.1). Forward KL, one profile, knapsack. Predicted versus measured KL correlation reached 0.98.

KVSteer, December 2026
https://arxiv.org/pdf/2612.40477
“a position along a fixed output prefix” (§3.2). Reprices swaps under changing configurations. Six of twelve groups changed gain sign on GSM8K (Appendix C, Table 8). Text stays fixed.

Train Where the Quantized Model Goes, September 2026
https://arxiv.org/pdf/2609.26708
“Sampling through the quantized forward path makes the effects of low-bit computation part of the training distribution itself.” (Eq. 2 discussion.) Steps 1–2 for reverse KL, followed by weight training.

Joint KV-Cache and Recurrent-State Quantization, November 2026
https://arxiv.org/pdf/2611.38968
“With a 6-bit state, 99.5% of generations hit the 4,096-token budget against 48.5% for bf16” (§6.6). Joint uniform grid, without iterative head pricing.

IDs — † means project listing only.

https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget | part | isolated KL per byte
2611.04137 | part | fixed generated-text profile
2612.40477 | part | conditional swaps on fixed prefixes
2609.26708 | part | student-generated reverse KL trains weights
2611.38968 | part | joint uniform grid
2610.39931 | part | offline state gradients and dynamic programming
2505.18610 | part | block sensitivity and integer programming
2510.08525 | part | generated reasoning with verified rewards
2602.17698 | part | iterative weight sensitivity and acceptance checks
2610.06479 | part | estimated future KL for eviction
2605.06675 | part | rate-distortion KV allocation
2612.23920† | part | answer margins after memory interventions
2609.30950† | part | propagated state distortion
2609.38169† | part | state write sensitivity
2608.27513† | part | decay-based state allocation
2612.12939† | part | memory-length-aware state pruning
2609.24298† | part | KL-guided KV bit and rank allocation
2611.28318† | part | equal-byte configuration search
2510.01290† | different | thought-dependent compression
2612.18060† | different | workload-driven precision changes
2603.08727† | part | constrained KV management
2611.29497† | part | utility-based cache allocation
2509.08315† | part | evolutionary KV search
OpenReview:Ha1JYBbjAn† | part | conditional head sensitivity
OpenReview:34VlQmtqkM† | part | compression margin prediction
2610.18642† | part | additive gradient costs
2609.25916† | part | configuration-dependent weight refinement
2509.12019† | part | divergence-based weight search
2610.25431† | part | multi-objective cache search
2608.23599† | part | constrained KV allocation
2610.29378† | part | self-generated trajectories for recovery
2605.02404† | part | marginal contributions across configurations
2611.10096† | part | online sensitivity across agents
2612.21564† | part | calibrated residual bit allocation
2502.04420† | part | layerwise KV search
2607.23047† | part | sensitivity under sampled weight configurations
2605.08317† | part | rate allocation including eviction
2506.08018† | part | gradient-ranked KV layers
2608.06564† | part | decision sensitivity
2607.12550† | part | marginal error reduction per byte
2605.18856† | part | marginal token and head values
2508.03002† | part | Shapley precision assignment
2307.05657† | part | interacting weight sensitivities
2605.18475† | part | learned global weight allocation
2612.22714† | part | query-weighted KV distortion
2611.40077 | different | changes forgetting directly

Need and strongest comparison

Hybrid serving engineers face genuine premature budget exhaustion. StateQuant already implements GGA+PW (https://github.com/HallerPatrick/StateQuant). Compare against that allocator, the joint grid, genuine PM-KVQ, and especially KVSteer-style conditional scoring with frozen text. Separately freeze scores and freeze samples. Measure held-out completed accuracy, peak bytes and calibration cost. Existing evidence establishes neither the benefit of regeneration nor greedy optimality.

Settings

Weights — PM-KVQ §4.1 uses BF16 versus AWQ4. Effect unknown.
Sampling, inherited — GGA §5.1 matches 1/20/.95. Engine unverified.
Window — PM-KVQ §4.1 retains first token and latest 128. Effect unknown.
KV — PM-KVQ uses asymmetric groups of 128. Rotation effect unknown.
State — GGA Table 1, 4B @4, FP8 PW8 raises 50.92% to 69.83%.
Clip and lambda, inherited — .5/.05 unverified.
Forgetting — 2611.40077 Table 1, κ=2 shortens MATH-500 thinking 11.7–18.6%.
N — PM-KVQ §4.1.3 uses {2,4} or {4,8} with optimization. Uniform 2-bit omits its allocator.
G — state-only allocation. Joint transfer unknown.
S — feedback raises six-bit accuracy 10.5%→56%, costing another 16 bits/value (joint paper §6.6, Eq.11).
Metric — GGA allows 100K output and repetition stopping. Effect unknown.
Items and cap — no matched published estimate.
No cited full-text opening failed.
```

# Claude: GO
```
VERDICT: GO. No published work prices state heads and KV heads together on the compressed plan's own re-sampled text. How much that gains over fixed-text pricing at the same cap is size unknown, so X vs G/N accuracy at an equal cap is the first measurement. The gap it could close: GGA+PW-S8 gets 69.83 against FP32 75.54 on 4B (2610.39931, note on file).

Steps: (1) price lowering one state or KV head; (2) price = KL to the original, or own-answer margin, on the plan's own samples; (3) re-sample under the current queue; (4) lower the head with the least loss per byte.

Closest works:
- LoopKV, https://arxiv.org/html/2611.04137 (2026-11; first 100K chars opened). §3.1: each option is applied to one cell "with every other cell kept exact", and "KL is measured on 16 of the model's own long generations". Exact knapsack DP. Shares steps 1, 2 and 4, but samples come from the exact model, prices are never re-measured (differs at step 3), KV only, no state.
- Kotlar blog, https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget (2026-10, opened). Chooses "the feasible transition with the lowest estimated increase per byte saved … and repeats" (step 4). But "This is teacher-forced evaluation" (differs at step 2), fixed single-head scores, 44M transformer, KV only.
- 2611.38968, https://arxiv.org/html/2611.38968 (2026-11, opened). §2: "uniform group quantization within each memory". §6.6: at a 6-bit state, "99.5% of generations hit the 4,096-token budget against 48.5% for bf16". Shares both memories; no per-head prices (differs at step 1).
- NVIDIA AutoQuant KV (2026-10, opened). Per-layer forward KL on cnn_dailymail against BF16, integer program, "Summed sensitivity is an estimate"; no re-pricing, no state.
- SelfQuant, 2611.40586 (2026-11; abstract only, HTML 404, PDF would not read). Iterative KL to BF16 on "the model's own reasoning traces"; weights only.

Ids:
2611.04137 part (2,3) | Kotlar part (2) | 2611.38968 part (1) | 2610.39931 part (2: fixed calibration, state only) | 2505.18610 part (1,2) | 2602.17698 part (3 done, for weights) | 2511.10004 part (3, ViT) | 2509.12019 part (2) | 2609.25916 part (2) | 2410.17170 part (2, weights) | 2612.40477 part (3) | 2509.08315 part (2) | 2510.08525 part (2: needs labels) | 2609.24322 part (answer-gap objective, retrieval) | 2611.12127 part (evidence for 2) | 2609.30950 part (1) | 2612.18060 part (4 online, no state) | 2603.08727 part | 2611.29497 part | Ha1JYBbjAn part (1, KV) | 2611.40586 part (2, weights) |
2612.23920, 2612.12939, 2612.29580, 2609.24298, 2609.38169, 2609.33759, 2611.28318, 2606.02011, 2510.01290, 2610.15629, 2611.40077, 2612.07603, 2610.05685, 2609.39185, 2610.16020, 2612.11997, rStation, 2307.05657, 2610.15139, acl.314, 2611.01864, 2612.01177, 2609.38866, 2611.37751, 2612.12635, 2612.11620, 2606.19558: different (no per-head priced queue).

Need is real. Anyone serving a Qwen3.5-style hybrid at W4 under a cap needs it. Today they use uniform grid widths (2611.38968), GGA+PW for the state, and PM-KVQ or AutoQuant-style KL tables for KV. 2611.12127 §9 (note only) says teacher-forced KL "ranked head groups differently from their closed-loop effect". Against that: 2606.19558 (note) found on-policy KL ρ = +0.00 near baseline, and 2611.28318 saw NLL gains turn into accuracy losses.

Strongest comparison: GGA+PW state DP, plus per-head KL-priced KV widths (LoopKV-style, profiled once on the exact model's own generations), at the same cap.

Settings that published work sets otherwise or shows to matter:
- Exact window: PM-KVQ also keeps the first token exact; 128 vs 256 is our choice.
- KV widths: PM-KVQ uses 16>8>4>2 (ours 4>3>2, inherited from the user).
- State codec: PW write queue (2610.39931) in every arm, inherited. 2611.38968 error feedback changes 6-bit GSM8K from .105 to .560 (left out).
- Items: selecting items the original ends biases finish rate. 2611.38968 §6.6 shows budget hits decide accuracy.
- Sampling: inherited, OPEN until read.
- Others (AWQ W4, ledger cap, metric): none found set otherwise.
```

I could read only the abstract of SelfQuant. I know ScaleBITS, AMQ, CASA, LampQ, 2611.12127 and 2606.19558 only from the notes on file.

Sources: [LoopKV](https://arxiv.org/html/2611.04137) · [Kotlar blog](https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget) · [2611.38968](https://arxiv.org/html/2611.38968) · [AutoQuant KV](https://nvidia.github.io/Model-Optimizer/announcements/20261008-autoquant-kv.html) · [SelfQuant](https://arxiv.org/abs/2611.40586)

