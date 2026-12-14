# E-0126 p6 — D3 continued: the fixes p5 measured (speed lane gs15 GPU 7 only; D-101/D-102)
Read experiments/E-0126/prereg.md and report.md ("probe p4", "probe p5") first.
PI decision on p5's question (D-083 continuous batching, D-087 vLLM-class throughput): the D3 number is SERVING throughput = generated tok/s over the 600 s window with continuous admission (a pool of n >= 2,048 items from the same MATH item set, admission keeps live rows near the tier), the same item stream for every arm. Report the n = 512 closed-batch number beside it for continuity with p3/p4 (no new runs just for that if p4f already has it). Write this definition into prereg.md as a dated amendment line.
Do, one change per run, the p4 bitwise oracle (engine logits/tokens vs switch off) after each new kernel:
1. `_attn_split_t` at long context (6.6 -> 28.1 ms/step, ~21.5 of the 28 ms growth): split-K / flash-decoding style partitioning over context, packed KV read at its codec width; target: late-window attention <= 10 ms/step at B = 512.
2. Continuous admission (refill) so live rows stay >= 95 % of the tier; batch tier follows live rows when they drop.
3. Prefill overlap with decode (chunked prefill) so the ~100 s prefill is not serial.
4. Sampler `.cpu()` per step removed; then JK128L16 single qpack+scatter kernel; then the S20 state-codec kernel (E-0130 p1: 0.39 of roofline vs 0.8 for fp16/fp32 -> target >= 0.6).
Report whole-window serving tok/s for K2S5, JK128L16 and S20 after each step, Korean section "probe p6". Budget 9.8 GPU-h left on GPU 7 (fresh-free check; never other GPUs). Do not stop to ask: decide by this brief and record the reading in report.md.
