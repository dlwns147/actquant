# E-0081 — does AWQ asymmetric clipping change the hybrid W4 baseline? (measurement)
kind: measurement (no win / kill predictions). Where: gs15 GPUs 0, 4, 5; <= 5 GPU-h.

## Why
User (2026-12-10): "is AWQ asymmetric clipping applied?" It is in the dense Qwen3-8B AWQ table (clip_asym true) and in
E-0076's W3 / W2 clip arms, but NOT in the hybrid W4 used by E-0068, E-0076's reference, E-0078 and E-0080 (AWQ scale
search without clipping, then GPTQ). Every hybrid comparison uses that W4.

## Arms (Qwen3.5-4B, KV4 + PACE48, E-0076's runner, items, seeds and batch)
w4-awqclip: E-0076's awqclip76.py at 4 bits, unchanged. Reference: E-0076's w4 (E-0068 a4); ONE rerun of that reference
on 50 of the items with E-0076's runner checks that reused rows reproduce (audit_1's open point).

## Endpoints
E-0076's 300 GSM8K items: non-thinking greedy and sampled, thinking 16K sampled; relative output error per linear type
vs the reference W4. Paired differences with intervals.

## Use
Reported to the user. The hybrid W4 stays as it is unless clipping is better by >= .03 on thinking with lower 95% > 0;
then later preregs use it and say so. Past results keep their W4.
