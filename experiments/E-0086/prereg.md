# E-0086 — is it the clipping or the missing GPTQ that hurts W4 on long thinking? (measurement)
kind: measurement (no win / kill predictions). Where: gs15 GPUs 0, 2; <= 7 GPU-h.

## Why
User question (2026-12-10): is AWQ asymmetric clipping applied? E-0081 found clip-instead-of-GPTQ loses .107 on 16K
thinking but not on short answers. It changed two things at once, and it clipped the query / key and GDN projections,
which released AWQ leaves alone. The dense Qwen3-8B AWQ table, which every dense result uses, also clips (not q/k) and
has no GPTQ, so the answer decides whether the dense W4 is fit for long generation.

## Arms (Qwen3.5-4B, 4 bits, g128 asym, KV4 + PACE48, E-0081's runner, items and seeds)
1. awq-only: AWQ scale search, no clipping, no GPTQ.
2. awq-clip-std: AWQ scale + clipping as released (query / key-type projections not clipped; the GDN counterparts of q/k
   are treated the same way, listed in the report), no GPTQ.
References reused: w4 (scale + GPTQ, E-0068 a4), w4-awqclip (E-0081).

## Endpoints
E-0076's 300 GSM8K items: non-thinking greedy, thinking 16K; paired differences against both references. 2x2-style
reading: clipping effect = std - awq-only; GPTQ effect = w4 - awq-only.

## Use
If awq-only or awq-clip-std is within .03 of w4 on thinking, the dense table is fit as it is. If both lose more than .05,
the dense long-generation work adds GPTQ (or drops clipping) before any dense verdict. One build per recipe: said so.
