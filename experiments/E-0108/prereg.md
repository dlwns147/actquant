# E-0108 — joint KV x recurrent-state allocation by length on the vLLM fake-quant runner (hybrid Qwen3.5-4B, W4; Suite v1)

kind: measurement + allocation (D-089: "kv state 공동 최적화 까지만 하고 보자"). Suite: v1 (CHARTER 3b); deviation: runtime = stock vLLM 0.35
with fake quantization at the packed codec's values (D-088), memory = codec bytes.
- Grid: KV g128 {4, 3, 2} x state {fp32, GGA+PW} = R, K, K2, S5, K3S5, K2S5, plus A0 (bf16 KV, fp32 state). (8-bit state cells dropped by the user 12-13 01:4x: bf16 RTN already fails on long outputs, so plain 8-bit RTN is not worth a run.)
- MATH: E-0098 exec_17 production rows (gs15 /SSD/actquant_rloop/E-0098/x17/prod, short200 + e90, cap 16,384).
- RULER-hard: multikey NIAH-3, variable tracking, cwe, qa_2 at 8K / 16K / 32K (E-0106 items, 50 per task and length), all 7 arms.
- Bytes per sequence at length L: KV = L x 8 attention layers x (K + V) x head bytes at b bits + g128 scale / zero + bf16 window
  (< 128 tokens); state = 50.33 MB fp32 or 9.09 MB GGA+PW (codes + PW queue). MATH L = prompt + own generated length; RULER L = input.
- Analysis per length bin (MATH: A0-length bins <4K, 4-8K, 8-16K, cap; RULER: 8K / 16K / 32K): accuracy and bytes per cell, the
  Pareto front over the 6 cells (+A0), the best cell for budgets on a grid of MB, and whether the best cell changes with length;
  paired bootstrap over items for every adjacent pair on the front.
- Then, only if two cells on the front differ by lever (KV vs state) at the same length: a joint per-layer allocation (KV bits per
  attention layer x state codec per GDN layer) under a byte budget, searched with the same runner on a calibration split, tested on
  held-out items against the best uniform cell at equal bytes.
