You are a research partner. English, at most 800 words. Nothing is decided; my own view is not shown, deliberately. Aim: the ROOT CAUSE, at FIXED bit allocations (the user does not want allocation swaps without a causal reason), of why equal-byte state-quantized plans of a hybrid model differ in long reasoning, then a principled fix.
SETTING. Qwen3.5-4B hybrid (24 Gated DeltaNet layers x 32 heads, S <- g (I - b k k^T) S + b k v^T, 128 x 128 per head; every 4th layer full attention, KV 3 bit). State re-quantized after every token, 2-8 bit per head, deterministic error-shaped rounding; 2-bit heads use a fixed phase dither. 200 prompts x 2 seeds, greedy-free sampling, cap 16,384 tokens; right = share of 160 maths prompts finished with the right answer.
ONE WRITE measured as M' = (1+a) old + (1+b) decay change + (1+c) entering write + noise. Deployed: |b|, |c| about 0.4 at 3 bit, 0.2-0.3 at 4 bit, 0.05 at 2 bit; a = -0.04 at 2 bit, -0.003 at 3 bit. PROBE: before encoding, the change is enlarged per head by constants (6 k tokens of calibration) so that b, c are about 0; a untouched; widths untouched; noise energy per write is unchanged by the probe.
RESULTS (closed % / right % / finished wrong % / mean tokens)
exact 43.8 / 20.0 / 10.6 / 12,278
W5S 30.8 / 11.2 / 5.6 / 12,977 -> probe 48.8 / 23.4 / 14.7 / 11,472
HX1017 47.2 / 21.2 / 13.4 / 11,653 -> probe 53.5 / 30.3 / 11.9 / 10,945
DB7 (485 heads at 2 bit) 33.8 / 13.4 / 8.8 / 13,191 -> probe running
Closing gap between the plans 16.5 -> 4.8 [0.5, 9.0]; right gap 10.0 -> 6.9 [2.3, 11.7], its change +3.1 [-2.5, 8.9]. Probe on HX1017 against exact: closed +9.8 [5.2, 14.5], right +10.3 [5.1, 15.7], tokens -1,333.
RESIDUAL LAW with the probe: 3 and 4 bit b, c about 0; 2 bit OVERSHOOTS, b about +0.07 (W5S), +0.08 (HX1017); DB7's constants give b, c about 0 everywhere.
Earlier: from the same exact-written text 64 tokens before its end, closed within 1,024 tokens: exact 50.5, HX1017 63.3, W5S 26.5, DB7 44.9. On forced text W5S's deficit before the close (2.59 nats) is recovered 2.36 by the probe, but only 0.45 by correcting b alone and 0.33 by the scalar decay alone; c alone is running. Correcting a alone recovers nothing. Correcting a, b, c in HX1017 collapsed it (a overcorrected at 2 bit); in W5S it gave 42.8 / 19.7.
PUBLISHED: arXiv 2612.29580 (bf16: updates below half a step are lost, the model overruns; decay is the culprit in Gated DeltaNet; stochastic rounding, or decay carried in the scale, repairs), 2610.15709, DAMP 2608.27513, STEPQuant 2609.38169.
TOOLS. Any head / layer / time window exact or with injected error; exact model with an injected gain; forced reads 0.2 GPU-h per 100 texts; a free arm of 200 x 2 costs 1.6 GPU-h.
QUESTIONS
1. What is established, what is not? Name the confound you fear most.
2. The probe puts HX1017 ABOVE exact. Give the rival explanations and the single cheapest experiment at fixed widths on which they disagree, with predictions and what kills each.
3. Why does a head lose its update? Derive the lost share from step size, change size and rounding rule, without fitted constants if possible; say how to falsify it on records of a plan not used to build it.
4. What repair follows that is not already published, and which published repair is the strongest baseline? If none is new, say so.
5. What benchmark-free per-head width cost follows, and would it order W5S, HX1017, DB7?
End with a fenced block: ESTABLISHED / NEXT EXPERIMENT / KILL CONDITION / NEW OR NOT, one line each.
