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