# E-0051 smoke (exec_3, 2026-12-09)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0051):
`3110aed3f3203c9603c8cf4675fdee0e0a96cad7b4d61c7c4b9d511e8536ed29` (the code pushed to gs15 for E-0051-smoke;
E-0051-unit3-cpu ran 2f2633d7…, which differs only by code/gpu_queue.sh, added afterwards).

## Sanity test 1: 3-bit HQQ packing and the packed cache, CPU (E-0051-unit3-cpu, gs15 CPU container, code/unit51.py --device cpu)
Log: results/logs/E-0051-unit3-cpu.log (still running at the end of exec_3: the rotated half of section C;
CPU bf16 is slow, 1,701 s for the unrotated half).

| check | expected | actual | tolerance |
|---|---|---|---|
| A pack3 == hqq BitPack.pack_3bit_32 (verbatim copy), 2x8x300 tokens x 128 codes | bitwise equal | true | exact |
| A unpack3(pack3(c)) == c; hqq unpack_3bit_32(ours) == c; spare bits 30-31 zero | true | true / true / true | exact |
| A storage | 13 int32 / 128 codes | 3.25 bits / code | — |
| B codes == fake_quant's codes, 3-bit, g32 / g128, K per-channel and V per-token (bf16, 2x8x512x128) | equal | 4 / 4 equal (frac 1.0) | exact |
| B dequantised == new_pack.fake_quant output, same 4 cases | torch.equal | 4 / 4 equal (max abs 0.0) | exact |
| B the same for 2-bit and 4-bit (E-0048 layouts) | equal | 8 / 8 codes and dequant equal | exact |
| C unrotated, 4 layers (K3V3 g32 ThinK K32+V32; K3V2 g128 K16; K4V4 g128; K2V3 g32 V32), after prefill 300: K / V the decode reads vs the fake cache | frac equal 1.0 | 1.0 in all 8 tensors (max abs 0.0) | exact |
| C unrotated: ThinK K / V keep masks packed vs fake | equal | equal where present (L0 K+V, L1 K, L3 V) | exact |
| C unrotated: 100 decode steps (crosses a K flush: K quant length 224 -> 352), packed output vs fp32 fake attention, max abs diff / max abs ref | < 0.02 | 0.0038 / 0.0034 / 0.0038 / 0.0034 per layer (bf16 output rounding) | 0.02 |
| C rotated (Hadamard, kv_rotation) | frac equal > 0.999, decode < 0.02 | pending (CPU job still running) | — |

## Sanity test 2 + production scorer smoke: E-0051-smoke (queued, not started)
No gs15 GPU was free during exec_3 (all 8 GPUs held: 12-89 GB used, one process each). code/gpu_queue.sh (kit `bg`
helper E-0051/smoke-queue, pid 3885760 on the login node, ends by 12-09 15:02) launches E-0051-smoke on the first
free GPU: unit51.py --device cuda (A-C on the real kernels + D: qk3 / pv3 kernels vs torch references, T 1 / 37 /
4096 / 16384, g32 / g128, bf16 + fp16, tolerance 1e-5 relative), then run51.py llama b3_g32_t1,b2_g128_t1 and qwen3
s0le6 on 1 gov / 2 wiki / 2 json_kv / 1 niah items, then finalize.py -> results/smoke/{per_unit.jsonl, metrics.json,
...}. `python scripts/score.py experiments/E-0051 --results results/smoke` has not been run yet (no smoke output).
