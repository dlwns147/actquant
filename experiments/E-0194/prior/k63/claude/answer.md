```
VERDICT: GO — no published work values a cut of one state head's width by its signed effect on answer accuracy, or takes cuts with a positive value at once inside a joint state/KV byte queue. Size unknown, so the first measurement is how often a positive-value cut shows up in paired continuations, and how large it is, once kappa 2 is applied in both arms.

Closest works (full text opened unless marked):
- 2611.40077 Forget Faster (2026-11), §3: "For every recurrent head in every recurrent layer we set A_h ← A_h + ln κ". Table 1: 2B MATH-Dev 66.5→76.0 at κ=2, mostly from more traces finishing within the budget. Shared: faster forgetting can help the answer. Differs at step 2: one global decay edit at FP32, no precision change, no per-head value. Your κ2 step already takes this gain, so a positive-value cut must add to it.
- 2612.29580 Cannot Forget (2026-12), §4.3: "Keeping the slowest 10% in fp32 removes most of the degradation" (9B budget-hit excess +21.4→+2.6, 88% [77,99]). Shared: per-head precision affects whether the answer ends. Opposite sign: rounding to nearest makes heads forget less. Only fp32/bf16/fp16; the heads are ranked by a statistic, not by outcome.
- 2610.39931 GGA+PW (2026-10), §4.2.3: "Gradients and candidate costs are used only for offline calibration". 4B 69.83 vs STEP+PW 63.67. Differs at steps 2–3: an unsigned, loss-gradient cost; static DP; KV left out.
- 2611.38968 Joint KV/State (2026-11), §2: "We therefore use uniform group quantization within each memory". Differs at step 3: offline grid, no per-head widths, nothing online.
- COAR 2404.11534 (random-subset ablation regression): seen only in a listing. It is the estimator your step 2 reinvents.

Ids:
2611.40077 part (step 2 sign; decay, not width) | 2612.29580 part (per-head precision, opposite sign) | 2610.39931 part (step 3 static, unsigned) | 2611.38968 part (joint, but uniform and offline) | 2611.07552 SPARE different (static ranks) | 2612.28739 different (rank) | 2603.08727 ARKV part (online demotion under a cap, by attention score) | 2609.07966 MetaKV part (outcome predictor, admission only) | 2509.08315 EvolKV part (task-score search, offline, eviction) | 2610.25431 MOSAIC part (same) | 2510.08525 RLKV part (rollout-learned heads, static) | 2611.37751 RTAQ part (stop-aware knapsack, weights) | 2505.18610 PM-KVQ part (progressive KV widths, no state) | 2101.08083/15M1048070 Shapley different (estimator theory) | 2612.07603 different (rest vs run state) | 2610.15139 different (scale feedback) | 2611.12127 part (bf16 state makes reasoning longer)

Need is real: serving engines (vLLM, SGLang, Nemotron) pick one state dtype for the whole run. Today they use FP32, or bf16/fp16 with stochastic rounding, and keep KV separate. Nobody allocates per head under a cap.

Baseline to beat: GGA+PW static DP with κ=2 and the same KV queue, i.e. your arm G plus κ2. Also compare a random-cut control.

Settings:
- Added forgetting: κ=2 from 2611.40077 (+9.5 pp, 2B). Inherited, and it matters most here.
- Rounding mode, not listed: 2612.29580 shows rounding to nearest vs stochastic rounding changes accuracy by up to 20 pts at 16 bit. Unset in your record.
- Error feedback: 2611.38968 raises 4-bit GSM8K .045→.345. Left out of S.
- PW queue: GGA+PW vs GGA@44 is 69.83 vs 50.92 (2610.39931). Inherited.
- PM-KVQ widths: 16>8>4>2 in the paper vs 4>3>2 here. Inherited from the user.
- Exact window: PM-KVQ also keeps the first token exact.
- Sampling: not checked against the model card (still OPEN).
- Others (W4 AWQ, items, cap ledger, KIVI code, metric): none set otherwise in what I opened.
Seen only in a listing: COAR, ARKV, MetaKV, RLKV. 2611.38968's PDF would not open (HTML used).
```

Sources: [2611.40077](https://arxiv.org/html/2611.40077), [2612.29580](https://arxiv.org/html/2612.29580), [2610.39931](https://arxiv.org/html/2610.39931), [2611.38968](https://arxiv.org/html/2611.38968), [2404.11534](https://arxiv.org/html/2404.11534v1), [2609.02029](https://arxiv.org/pdf/2609.02029)
