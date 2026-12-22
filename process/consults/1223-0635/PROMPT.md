You are a research partner. Answer in English, under 700 words. Judge from the facts; say what you would do and why. My own view is written elsewhere and not shown.

SETTING. Qwen3.5-4B hybrid, 24 gated-delta layers x 32 heads, each head a 128x128 recurrent state S_t = A_t S_{t-1} + b k v^T, stored in 2/3/4/6/8 bits after every write (7 MB total). Rounding rule RSR (error shaped away from future-read directions) is fixed. We need per-head widths from a benchmark-free cost; accuracy on 634 long-output items (MATH, ZebraLogic) is the verdict only. The charter excludes KL / JSD to the teacher as an allocation COST (diagnostic use is allowed).
Accuracy so far, all with RSR, KV 3 bit: DB7 (benchmark-free DP on published GGA Eq. 8) 82.0; HX1017 (layers 10-17 favoured, partly chosen after accuracy runs) 89.6; FP32 decode state 92.4. Attempt 1, cost O = squared change of each head's delivered layer output, no residual scale: 32.5 on 166 items vs DB7 75.3 (it stripped layer 0).
Attempt 2, cost = O / mean squared residual-stream norm at the layer (norm 0.5 at layer 0, 2,117 at layer 23): plan W5S, mean bits per layer [5.2,2.6,2.6,2.6,3.0,3.3,3.2,3.8,3.5,3.2,3.6,3.6,3.6,3.5,3.3,3.0,2.4,2.2,2.3,2.3,2.2,2.5,2.2,2.4].

FROZEN FALSIFIER for attempt 2: 10 equal-byte exchanges between layers from W5S; the scaled cost must have the right sign of forced-KL change on >= 6 of 10 and the summed change must be > 0 with CI above 0; otherwise W5S is not generated.
RESULT, 8 of 10 read: right on 2 (X_4_21 +0.00002, CI across 0; X_10_21 +0.00102 [0.00048, 0.00155]); wrong on 6 (X_0_12 -0.00177 [-0.00269, -0.00087]; X_0_21, X_0_23, X_2_15, X_6_23, X_8_19 between -0.0002 and -0.0005, CIs across 0). It fails whatever the last two say.

SEEN AFTERWARDS (18 forced texts of 6,144 tokens; KL per token to each plan's own exact decode state):
           all      0-1024   1024-3072  3072-6143
  W5S      0.0373   0.0160   0.0330     0.0473
  HX1017   0.0407   0.0256   0.0383     0.0473
  DB7      0.0441   0.0352   0.0461     0.0457
W5S - DB7 -0.0067 [-0.0093, -0.0040]. The predicted exchange effects were mostly under 0.8 % of the base cost; the measured CI half width is about 2 % of the base KL.
Other facts: the late scaled cost is W5S 309, DB7 726, HX1017 756. In 127 of 768 heads the measured width curve inverts late (example layer 0 head 16: 4 bit worse than 3 bit in 8 of 8 long histories). An earlier method halved forced KL without better free generation.

QUESTIONS
1. The frozen rule says do not generate W5S. Is there any honest route by which W5S may still be tested on accuracy, or should it stay dead? What would you register, exactly?
2. All plans reach the same late KL, yet HX beats DB7 by 7.6 accuracy points. Name the most likely root causes of the late level and of the inverted width curves, and for each one the cheapest intervention whose outcome differs between causes (not a one-knob sweep).
3. What should the next benchmark-free width cost be, if any, and which observation would show that width allocation is not worth more work and the effort should move to the joint KV x state plan?
