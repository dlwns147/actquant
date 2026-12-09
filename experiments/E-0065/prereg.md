# E-0065 — feasibility check for C-0152 (KV2 Jensen softmax bias vs accumulated error, hybrid reasoning)
kind: feasibility (PARK from the value gate; no win / kill predictions; not a result on C-0152)
source: scouts/261209-1059-hybrid-reason-THsu K2 (Codex PARK strong; Claude PASS strong)
Where: gs15 GPUs 0, 1, 3, 4, 6 (released when this check ends)

## Question it prepares
C-0152: on Qwen3.5-2B, is the KV2 GSM8K collapse a systematic attention-mass shift from the Jensen bias of quantized
keys (zero-byte exact correction recovers >= 50% of the FP-KV2 gap; bias-only injection into FP keys reproduces
>= 50% of the loss), or accumulated error variance (only more bits / rotation help)?

## What this check measures (development data only: GSM8K TRAIN items; no test item is run)
1. The gap under the protocol the verdict would use: Qwen3.5-2B, weights BF16, state BF16 / native FP32 (no state
   quantization, to isolate KV), attention KV per E-0061's KIVI KV2 / KV3 / KV16 quantizer (token groups, FP residual
   window as registered there), GSM8K train dev items (100), 4,096 cap, greedy AND the E-0064 sampler (both reported),
   E-0064's token-level completion scorer. Report accuracy, cap hits, loop rate, paired discordances FP vs KV2.
2. Bias structure (Claude gate condition 1): per layer and head, the across-token variation of the predicted bias
   b_i = sum_c q_c^2 Delta_ic^2 / (24 d) (and the exact log(sinh a / a) form) under the registered KV2 quantizer:
   within vs between scale groups, and quantized tokens vs the FP residual window. If the between-group / window
   variation is negligible relative to logit spread, record "correction inert by construction" (C-0152 dies here).
3. Implement and validate, without tuning (Claude condition 2): the Taylor and exact corrections and the bias-only
   injection into FP keys; known-answer test on a synthetic attention row (planted bias recovered). Lock their
   formulas in the report; no alpha or scale is fitted to dev accuracy.
4. A rotation-INT2 comparator at matched bytes (Hadamard / QuaRot-style key rotation + INT2), its bytes counted.
5. Throughput per arm on gs15 and projected GPU-h for 300 test items x 7 arms.

## Decision after it
A prereg for C-0152 is written only if (a) the greedy (or sampled) FP − KV2 dev gap is >= 0.10, (b) the bias varies
across groups / window enough to move attention mass (stated per layer), (c) 300 x 7 arms fits <= 64 GPU-h.
