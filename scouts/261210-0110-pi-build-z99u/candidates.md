# Candidates (batch 261210-0110-pi-build-z99u; order random; source hidden)

## K1
- title: How much of a within-cap allocation ranking survives rebuilding the quantized weights, and does that cap what any allocation score can reach?
- frontier_row: goal 3, "what no method here demonstrates" (per-task rank agreement within a cap)
- new_since_rejection: J7U0 K1 imposed an artificial rounding dither. Here the variance is the one a deployment really has: an independent AWQ/GPTQ build from a fresh draw of calibration text under the same recipe. No fixed-table bound is claimed and no mechanism (Q/K splices) is asserted.
- root_question: Every T-1 score is judged against accuracies from ONE build per configuration. E-0062: within-cap J rho -.25 to .39, and even separable json_kv pairs (61-67%) are ordered poorly. arXiv:2608.15046 reports ranking reversals across calibration draws for whole compressed models; nobody has measured it inside one memory cap for joint W+KV allocations. If orderings are not reproducible across builds, the search target itself is build-specific, so scores and searches are being ranked against something they cannot see.
- contribution: Low reproducibility: T-1 must score expected accuracy over builds (and "select the build" becomes a cheaper lever than "select the widths"). High reproducibility: the weak within-cap scores are the scores' fault and T-1 continues with a verified ceiling.
- source_type: pi (Codex gate's open question on J7U0 K1)
- thesis: T-1
- hypothesis: on json_kv at one cap, build-to-build reliability of the configuration ranking (disattenuated for item sampling by split halves of items) is below 0.6, and at least 20% of pairs separable (> 2 paired SE) in one build reverse sign in another.
- rival: reliability >= 0.85 and < 5% of separable pairs reverse: the ranking belongs to the widths.
- estimand: variance component ratio config / (config + config x build), from a crossed items x configs x builds design, with bootstrap over items, configs and builds.
- poc: Qwen3-8B, 10 configurations of the E-0022 pool spanning one cap, 4 builds (calibration draw is the only change), 200 fresh json_kv items plus 100 of a second task; KV quantization unchanged, so it is deterministic; ~15 GPU-h estimated, timed first.
- win_kill: Low: upper 95% of the ratio < 0.75. High: lower 95% > 0.75. Otherwise unresolved. Both are informative and both change what T-1 does next.
- cost: ~15 GPU-h.
