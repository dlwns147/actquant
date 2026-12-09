# E-0068 — T-4 related-work comparator ladder on Qwen3.5-4B under the Q-014 protocol (measurement)
kind: measurement / comparator (no win / kill predictions; no claim decided). Where: gs15 GPUs 0, 1, 4.

## Why
The user's direction (12-09): hybrid baselines come from related work with standard quantizers (AWQ / GPTQ weights,
KIVI KV; no RTN weights). Every T-4 claim (C-0151, C-0153, the next allocation prereg) needs these recipes measured on
our stack under the protocol fixed by Q-014: non-thinking 1K (short answers) AND 4B thinking sampled 16K (KV / state
damage is a long-generation effect, E-0066), plus long-context retrieval, with resident bytes measured. E-0054
reproduced HybridQuant at the old 4K capped protocol only; E-0061 measured standard W/KV on 2B only.

## Arms (Qwen3.5-4B; every stored byte counted: weights incl. scales, KV incl. scales and FP residual window, state)
a0 BF16 (FP32 state) · a1 HybridQuant KV4 + S8EF (E-0054 port) · a2 AWQ+GPTQ W4 g128 + KIVI KV4 + S8EF ·
a3 W4 + KIVI KV2 + S8EF · a4 W4 + KV4 + PACE-4/8 (E-0064 pace48) · a5 W4 + KV4 + FP32 state · a6 W3 g128 + KV4 + S8EF.
Weights: E-0061's AWQ+GPTQ pipeline (experiments/E-0061/code/awqgptq61.py) run on 4B; gates / norms BF16 as there.

## Endpoints (fresh items, fixed per arm; same items and sampler seeds across arms)
1. GSM8K test 300 items, non-thinking, 1K cap: greedy and E-0064 sampler; E-0064 / E-0066 token-level scorer.
2. GSM8K test 300 items, thinking, sampled, 16K cap: accuracy, cap rate, loop rate, tokens to </think>.
3. Long-context retrieval at 16K and 64K (E-0061 lookup / MK-NIAH generators, 100 items each).
4. Resident bytes per arm, measured from packed tensors where packed (else marked formula), and total memory at
   seqlen 16K / 32K / 64K / 128K x batch 1 / 16 (knowledge/hybrid_memory_model.md method).
Reported per arm and paired vs a0 and vs a5 (isolates state), with discordant counts; failure types and examples.

## Use
Fills the T-4 comparator table; the next T-4 allocation prereg takes its strongest equal-byte arm as the comparator.
Budget: <= 24 GPU-h.
