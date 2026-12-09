# E-0076 — low-bit weights (W2 / W3) with AWQ asymmetric + clipping and AutoRound on Qwen3.5-4B (measurement)
kind: measurement / comparator (user 12-09 20:00: "2비트의 경우는 AWQ asym clipping ... 아니면 autoround 같은 학습형"); no win /
kill predictions, no claim decided. Where: gs15 GPUs 0, 4, 5, 7; <= 24 GPU-h.

## Why
E-0068: W3 made by AWQ (no clip) + GPTQ g128 collapses 4B reasoning (thinking 16K 0.40, 167/300 capped) while saving
0.4 GiB over W4; E-0061: W2 with the same recipe gives malformed outputs on 2B. Before the T-4 weight menu drops to W4
only, the user's two stronger low-bit quantizers are tried.

## Arms (Qwen3.5-4B; KV = KIVI KV4, state = PACE48, both as E-0068 a4; gates / norms / embedding BF16 as there)
w4 (E-0068 a4, reused results) · w3-awqclip, w2-awqclip (AWQ asym g128 with scale search AND per-group MSE clipping
search, no GPTQ) · w3-ar, w2-ar (AutoRound asym g128, 200 iterations, 128 calibration samples of 2048 tokens; the same
calibration text as E-0061's AWQ) · w3-awqgptq (E-0068 a6's weights, reused: KV4 + S8EF there, so run once with PACE48
for a matched cell). W2 arms also at g32 if g128 fails the gate below (recorded).

## Endpoints (E-0068's 300 GSM8K items and sampler seeds; paired with E-0068 a4 and a0)
1. Non-thinking 1K: greedy and sample (all arms).
2. Thinking sampled 16K, only for arms whose non-thinking greedy accuracy is >= 0.70 (cost gate, fixed now).
3. Weight bytes (packed-equivalent incl. scales / zero points), relative output error per linear type, quantization
   wall time.
Report accuracy, cap / loop rates, failure types, tokens to </think>, paired discordances vs a4 (W4) and vs w3-awqgptq.

## Use
Sets the weight part of the T-4 menu: a W3 / W2 arm stays on the menu only if it is within 0.05 of W4 on both non-thinking
greedy and (where run) thinking 16K.
