# Facts for the ideas round (2026-12-22)
Mechanism test: per write, residual E = stored - exact state. X = remove its future-read part (oracle, rank 8); R = equal energy, random; V = the same with a basis from PAST
reads (causal, usable in serving). Every removal arm carries a dense accumulated correction (diagnostic, not deployable). Values: share of forced-window KL rescued; n = 4 histories each.
| model, codec | KL no removal | X | V | V read-error reduction |
|---|---|---|---|---|
| Qwen3.5-4B, plain RTN 7 bit | ~0.02-0.03 | 0.88 | 0.54 | - |
| Nemotron-3-Nano-4B (Mamba-2), RTN 10 bit | - | 0.86 | 0.89 | - |
| Qwen3.5-9B, RTN 8 bit | 0.0167 | 0.965 | +0.84 | 0.317 |
| Nemotron-Nano-9B-v2 (Mamba-2), RTN 8 bit | 0.0872 | 0.94 | +0.92 | 0.862 |
| Qwen3.5-9B, rank-1-scale codec + 2-bit dither + 8-slot fp8 queue, 3 bit | 0.0259 | 0.85 | -2.40 (worse than none) | 0.330 |
| same, histories 0-3 (energy gate failed) | 0.0184 | 0.885 | -1.06 | 0.295 |
Puzzle 1: with the same model and nearly the same total read-error reduction, V rescues under RTN 8 bit and does 2-3x harm under the 3-bit codec. The two differ in scale structure,
queue and width; at 3 bit no dither is active (dither only on 2-bit heads). E-0188 (Qwen3.5-4B, deployed codec): removal along the CURRENT query was harmful too.
Puzzle 2: the deployed codec does not run on Mamba-2 (2-bit scale groups of 32 columns vs value dimension 80; dither key assumes < 64 heads; no zero offset).
Related: in free generation (E-0187, 634 items) exact state 92.4 % vs deployed 83.8 %; state error mainly lengthens reasoning until the cap.
