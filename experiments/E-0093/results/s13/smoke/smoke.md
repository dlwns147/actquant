# E-0093 step 13 smoke (engine93hq)

Code hash at launch (code/ without `__pycache__`): `f275ede584569b3ae1ee976660524b80c2a818f9adf534287391a1fc7101c22c`

## CPU (done, this call; no GPU)
| check | expected | actual | tolerance |
|---|---|---|---|
| `unit_cpu.json`: pack3 / unpack3 codes round trip, n 32 / 64 / 256 / 4096 | equal; 3 words per 32 codes | equal; 3 / 6 / 24 / 384 words | exact |
| KV3 `quant_pack3 -> unpack3` vs e61 `fq_asym` (V) / `fq_masked` (K), 4x256x512 BF16 | 0 values differ | 0 / 0 | exact |
| W4 dequant (torch path) vs the awqclip95 formula `bf16(((c - z) * s) / sv)`, 512x1024 | 0 differ | 0 | exact |
| tiny random Qwen3.5, kv3, 16 tok, 8 prompts (5-300 tok): W4 packed vs fake | 0 values differ | 0 of 25 linears | exact |
| same: rotated K / V storage, packed vs fq | 0 | 0 / 0 (288 tokens) | exact |
| same: packed vs fake logits | step-0 gap 0; no argmax divergence | step-0 gap 0.0 in 8 / 8; no divergence; max gap 0.0078-0.0156; agreement 1.0 | gap small |
| same: B 1 vs B 8 bitwise | identical | identical (8 / 8) | exact |
| tiny kv2p (PACE48 through the new device-position path), 10 tok | as above | step-0 gap 0, no divergence, max gap 0.0078-0.0156, B 8 bitwise, W4 0 differ | as above |

The CPU kv2p run at 16 tokens was stopped by my 590 s foreground limit during the packed leg (no error). It was rerun at 10 tokens.

## Known-answer contrast
3-bit words per 128-code run: bit planes = 4 x 3 = 12 words. E-0080's 10-per-word layout = ceil(128 / 10) = 13 words. Expected difference: -1 word (-7.7 %). `unit_cpu.json` gives 384 words for 4,096 codes (= 12 per 128), against 4,096 / 10 rounded up = 410 at 10 per word.

## GPU (lane E-0093-s13lane; pending at hand-over)
Gates, in order: `unit_cuda.json` (W4 Triton dequant bitwise, qk3 / pv3 vs unpack3 + fp32 matmul) → W4 export (`../w4export.json`) → `tiny_cuda_{kv3,kv2p}.json` (pass dict, incl. graph B 8 / 1 bitwise) → `acc_kv2p_n64.json` (Qwen3.5-4B, 64 tokens, B 8, graph B 8).
