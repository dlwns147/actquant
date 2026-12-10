# E-0093 step 14 smoke (exec_13): engine93sw = engine93sp3 + packed W GEMM (k93w4)

Code hash (code/ without __pycache__, `find . -type f -not -path './__pycache__/*' | sort | xargs sha256sum | sha256sum`):
`aed3deb8694c4dc3c06a77f97731553c3c8aff8b623e88804fa02fe8a3260f4d`. The smoke job ran on the same code, except `lane93sw.sh`, which was written after it.

## Kernel unit (GPU 4; random codes; `unit_sweep.log` = first run, `../unit_gpu.json` = the lane's re-run)
| check | expected | actual | tolerance |
|---|---|---|---|
| pack / unpack round trip, b 2 / 3 / 4, 4 shapes | equal | equal, 12 / 12 | 0 |
| Triton deq vs torch deq | bitwise | bitwise, 12 / 12 | 0 |
| row 5 alone vs random other rows vs permuted rows | bitwise | bitwise, 12 / 12 | 0 |
| 3 repeats | bitwise | bitwise, 12 / 12 | 0 |
| wmm vs F.linear(x, deq) | ≤ a few bf16 ulp | max rel to max abs: 2.3e-3 … 6.7e-3; frac bitwise 0.998 (S ≤ 8) / 0.59-0.63 (S 16) | none (reported) |

The tile sweep stopped at its 580 s timeout after 2 of 12 (shape, bits) cells. For 4096 x 4096, b 4 / 3, the pinned (BN 64, S 8, 4 warps, 3 stages) was within 1 % of the best. The other shapes keep the hand-picked pins in `k93w4.CFG`.

## Engine smoke (job E-0093-s14smoke, GPU 4, 55 s; w4kv2, 8 prompts of 70-3,070 tokens, 64 forced tokens, B 1 / 8)
| check | expected | actual | tolerance |
|---|---|---|---|
| packed codes rebuild every fake weight (`attach` assert) | 0 differing values | 0 in 252 / 252 linears | 0 |
| step-0 logits sw vs sp3 (prefill uses the same fake weight) | gap 0 | 0.0 in 8 / 8 | 0 |
| sw B1 vs B8, logits checksum, every step | bitwise | bitwise, 8 x 64 | 0 |
| sw vs sp3 forced, 64 steps | small, argmax ties only | max 0.69-4.91, median 0.25-0.50; 3 disagreements at ref margins 0.0 / 0.25 / 0.0 | none (reported) |
| NaN | 0 | 0 | 0 |

**Known-answer contrast (weight bytes).**
- Prediction for an all-W4 g128 config: packed bytes = params × (1/2 + 2/128 + 1/128), i.e. codes + bf16 scale + uint8 zero.
- Linear params = 13,891,534,848 / 2 = 6,945,767,424, so the prediction is **3,635,675,136 B**. Measured `packed_linears` = **3,635,675,136 B**, an exact match.
- Difference vs the bf16 fake linears: 13,891,534,848 − 3,635,675,136 = 10,255,859,712 B saved (ratio 0.2617).
