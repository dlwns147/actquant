# E-0080 smoke (code hash a2dbe669fe23c87e6857c900b8cf661a120a8b41eee1d61ce4aaebad81987714)
- Weights: packed W4 (codes, scale, zero, AWQ column scale) dequantized vs E-0068 w4.safetensors: expected 0 differing values of 3,565,158,400, got 0.
- Parity, 40 steps, 8 prompts, prog arm (shrink at step 20): packed storage vs dense fake cache under the same fp32 attention: expected bit-identical logits, K, V, state; got identical (3 states). Kernel vs torch fp32 attention on one layer: max relative error 5e-6 (tolerance 1e-4).
- Known-answer contrast: KV4 -> KV2 shrink at 5,120 tokens x 16: 16,384 values/token x 5,088 quantized tokens x 0.25 B x 16 = 333,447,168 bytes expected; allocator before - after = 333,447,168.
- Memory, 8K x 16: unexplained bytes max 0.90% (limit 2%).
- score.py --results results/smoke: verdict "none", problem "no predictions block in prereg.md" (the prereg registers no win / kill rows); lock ok.
- Files: raw2/ (final code), raw/ (an earlier pass of the same code before the prog-PACE half-context point was added).
