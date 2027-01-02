# S3: why compressed models fail in long free generation, and which non-KL signal sees it (contribution 1)

[R] = page opened (long pages: first 100k characters only). [S] = search snippet only; nothing rests on it.
"Disguise?" = is the signal a closeness-to-uncompressed measure?

## A. How errors grow
- **Compression breaks long CoT**, 2026-12, https://arxiv.org/html/2612.11997v1 [R]. Weights (plus an FP8 KV cache arm), no recurrent state. Fits acc_Q(b) = alpha*acc_D(b/kappa): collapse (alpha) and budget dilation (kappa). Teacher-forced KL/TV ranks collapse loss well (Spearman 0.93-0.94) but not dilation in mild regimes (|rho| <= 0.58); a pre-registered TV threshold failed. Compression does not make repetition more self-reinforcing; compressed models *start* loops from states the dense model leaves (loop rate from dense prefixes +0.22 RTN-W3, +0.03 Wanda-50%). FP8 KV hurts already-compressed models, not the dense one. For us: closeness sees one of two failure axes; components interact.
- **Lost in Rounding**, 2026-11, https://arxiv.org/html/2611.12127 [R]. h_t = e^(-dt*a) h_(t-1) + dt*B_t x_t. bf16 round-to-nearest state erases small writes; five of six hybrid reasoners think longer (Qwen3.5-9B length x1.265, accuracy 85.6 -> 70.8). Same-width stochastic rounding removes it in four of five. **Teacher-forced KL mis-ranks head groups**: the slowest-decay octile holds 49% of KL yet fixing it changes nothing; intermediate-decay heads carry the whole effect (one model; did not transfer to two others). For us: the closest published evidence of our KL reversal, for state.
- **Looped Latent Attention**, 2026-07, https://arxiv.org/html/2607.15456 [R]. KV codec fit on teacher prefixes (KL) vs on own rollouts: same KL loss, MATH-500 0.46 -> 0.70 at 3.2x; the gap grows with response length. The signal stays KL; only the prefixes change.
- **On-policy distillation for low-bit**, 2026-09, https://arxiv.org/html/2609.26708 [R]. 95% of teacher-forced-distilled generations exhaust budget vs 27% BF16; on-policy brings loops 70 -> 17%. Weights only.
- **Chaos in reason**, 2026-07, https://arxiv.org/html/2607.27805 [R]. Finite-time Lyapunov fit d(t) = d0 e^(lambda t) is poor: divergence is jumps at token flips. No compression, no link to correctness. Disguise: yes (trajectory distance).

## B. Forking tokens, overthinking, self-correction
- **Quantized reasoners think longer**, 2026-05, https://arxiv.org/html/2606.00206v1 [R]. Token KL(p_FP || q) tracks FP16 entropy (rho 0.92); highest-KL tokens are "Wait/But/Alternatively". Overthinking is 52% of 3-bit errors vs 26% BF16. Fix: z'(v) = z(v) - lambda for marker tokens. Signal: marker count (not closeness); it is a decoding fix, not an allocator.
- **Extreme low-bit failure modes**, 2026-06, https://arxiv.org/abs/2606.02011 [R abstract]. Path-finding (loops) and commitment (answer reached, not stopped). FP16 planning and loop rescue. Repetition detector: not closeness.
- **Forking paths** https://arxiv.org/abs/2412.07961 [S]: single tokens send outcomes apart. Outcome-distribution signal; costly. No compression use found.
- Self-correction: injected-error studies exist (https://arxiv.org/pdf/2507.02778 [S]); I found none measuring whether compression lowers recovery.

## C. Label-free signals, and who allocates with them
| work | signal -> decision | disguise? |
|---|---|---|
| Circular Reasoning 2026-01 https://arxiv.org/html/2601.05693 [R] | probe x_i = w'h_i + b, CUSUM S_i = max(0, S_(i-1) + x_i - r) -> loop warning about 1,300-2,300 tokens early (detection 0.64-0.76, FPR 0.24-0.34) | no; labels are repetition |
| Precision on Demand 2026-11 https://arxiv.org/abs/2611.14418 [R abstract] | low-pass entropy / top-2 margin -> redo step at 8 bit (flip AUC 0.93); accuracy gain not significant at n=150 | predicts flips, i.e. closeness; weights only |
| Don't Waste Bits 2026-04 https://arxiv.org/html/2604.04722 [R] | entropy, rarity, attention variance, confidence -> MLP picks KV bits of the new token; label derivation unstated | unclear; never recodes stored entries |
| ThinKV 2025-10 https://arxiv.org/html/2510.01290 [R] | thought type from attention sparsity -> bits at write, eviction later | type ranking justified by answer-KL: yes |
| RTAQ 2026-12 https://arxiv.org/html/2611.37751 [R] | experts routed just before </think> kept at 8 bit; removing protection lengthens code traces 37.5K -> 43.1K | **no**; a structural termination signal. Rest uses Fisher |
| RAPS 2026-12 https://arxiv.org/html/2612.12491 [R] | probe on prompt state -> when to force an answer; no bits | no; trained on right/wrong (barred here) |
| Difficulty probe 2026-11 https://arxiv.org/html/2611.38628 [R] | predicted reasoning length -> robustness to prompt rewrites, not quantization | no |

I found no work that allocates *state* bits, or re-codes already stored KV, from a label-free online signal.

## D. What KV carries against what state carries
- **What attention recalls...**, 2026-09, https://arxiv.org/html/2609.04434 [R]. Keep only one channel, or swap. Exact retrieval lives in KV (state-only 0.00); language following and persona live mainly in state. Qwen3.5-4B, Falcon-H1. Outputs of 8-48 tokens only; nothing on long generation. Task-behaviour signal, not closeness.
- **How do recurrent and attention layers divide labor**, 2026-12, https://arxiv.org/html/2612.01267v2 [R]. Patching: recurrence carries context into the attention Key, attention matches and copies. Codec S = s_max D_r S^ D_c (Ruiz scaling), INT8, window 64; ||E_T|| <= max||Xi|| / (1 - (1-delta)^W) under assumptions. Judged by top-1 agreement (98.8%) and KL only: closeness; no free generation seen in what I read.
- **Forget faster, think shorter**, 2026-11, https://arxiv.org/html/2611.40077v1 [R]. Multiply every head's decay by kappa: kappa=2 cuts thinking 11.7-22.6% with no detected loss; kappa<1 lengthens it. Qwen3.5 2-9B, math. For us: recurrent memory *retention* moves length, hence our memory demand.

## E. Progressive / dynamic compression in hybrids, from 2026-09
- **MambaMolt**, 2026-12-30, https://arxiv.org/html/2612.48579 [R]. Low-rank factors updated at every decode step; rank per head fixed offline by E_h(r) = sum_t (g_t' dy_t)^2 and dynamic programming. Squared gradient-weighted output change: closeness in disguise. No falling width.
- **WEAVE**, 2026-11, https://arxiv.org/html/2611.36893 [R]. H_t ~ anchor + U_t V_t' for serving checkpoints; shared state+KV budget, fixed split; readout error. Closeness.
- SPARE https://arxiv.org/pdf/2611.07552 [S]: low-rank state, not decoded.
- No work found that lowers state width during one generation under a joint limit (STEPQuant and the joint KV-state paper are already known).

## GAPS

**1. No score separates lost writes from harmless error.** Closeness at a step mixes noise with coherent erasure of the state's increment; record: half the KL, 7 points worse.
Hypothesis: the share of the exact increment surviving the code orders state codes as answers do.
Equation: rho_h(u) = <dS_u, dS*>_C / <dS*, dS*>_C, with dS = S_t - S_(t-W), C the head's query second moment; cost of a move = sum_h w_h (rho_h(now) - rho_h(after)), w_h = head read strength.
Kill test: offline on stored traces, both codes at the same widths, no generation: if rho does not put every-write above 1-in-9, drop it.
Against: 1-in-9 rounds less often, so it may well keep *more* of the increment (then dead at once); signed error held over time already gave nothing; Qwen3.5-4B loses no answers from state width despite 47-66% loss in slow heads.

**2. A move's price ignores the tokens it adds.** Unfinished texts (28-43% at .50) depend on memory freed *and* length caused; closeness does not predict dilation (2612.11997), and state rounding changes length (2611.12127, 2611.40077).
Hypothesis: moves freeing equal bytes differ measurably in added length, and a label-free signal shows it within a few hundred tokens.
Equation: net_u = dB_u - b_KV(t) * E[dL_u]; take the move with largest net_u per unit of existing damage score; E[dL_u] from the change in a loop/re-check probe S_i (2601.05693 form, repetition labels only).
Kill test: from shared prefixes, apply each move type alone, paired seeds, measure added length; if move types do not differ beyond seed spread, drop it.
Against: which unit goes first hardly changes answers; the learned whole-plan predictor failed; the user bars a score from "ends sooner" alone, so this may only be a price term.

**3. Scores are read on the wrong trajectory.** Failures start at states the coded model reaches itself (2612.11997, 2607.15456), while plan scores compare on reference prefixes.
Hypothesis: a one-sided tail event on own rollouts orders codes correctly where mean KL does not.
Equation: J(u) = Pr_{y~p_u}[ log p_ref(y_t | y_<t) < -tau ].
Kill test: the two state codes, existing generations re-scored by one reference pass; if J picks 1-in-9, drop it.
Against: this is still closeness-family (a tail of one-sample KL); per-text scores and two-answer agreement gave nothing; costs generation inside a search.

**4. Nobody times a re-code by the model's own state.** KV re-coding is a one-off event whose timing is free within the memory slack; flips concentrate at high entropy (2606.00206, 2611.14418).
Hypothesis: stepping KV down during low-entropy stretches (just before need) loses fewer answers than at need.
Equation: t* = first t in [t_need - D, t_need] with mean_(t-m..t) H < theta, else t_need.
Kill test: same plan, forced step at high- vs low-entropy moments, paired.
Against: stored entries stay coarse afterwards, so the transient may not matter; stepping early costs precision for D tokens (our gain comes from lowering only when needed); among finished texts plans hardly differ. Lowest priority.

Not listed as a gap: splitting by channel function (2609.04434), since our record says unit order hardly matters.
