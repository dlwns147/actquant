# E-0128 p73 — Why does HG7 beat both H7 and the gradient head plan at 4.45 bits/value? Separate the factors, then test causally
User (12-17 18:5x, G-64): "아 그니까 왜 그룹 보정이 이기는지 분석을 하라고" / "실험 결과만 띡 내놓지 말고 잘안되면 원인을 분석하든가 해야 개선을 하지".
Groups stay rejected as a method (G-62); this probe only explains HG7's win so the HEAD-level cost can be fixed.
Executor: sonnet. Budget <= 6 GPU-h. Rules: JSD only; no stride 1; never a quantized base; bits/value in reports.
Lanes: gs15 GPUs < 100 MiB twice 40 s apart; never 3, 6. p71 holds 0/1 till ~19:15 KST, p72 may hold 2, p70 holds 4/5/7.
Profile first; state wall-clock; one smoke with the setup checks (ref vs ref = 0, cast-only ~ 0, widths monotone > 2 SE).
Accuracy (MATH p12 dev, K3, n=120, 3 seed sets each): HG7 53.5 / 52.9 / 53.8; gradient DB7 46.7 / 44.8 / 45.4; H7 37.9 / 36.0.
PI reading so far (results/p69/costs69.npz = p69 head costs, fp32, W4, stride 128, KV off, one head; results/p65_costs.npz =
p65 costs: 8 heads jointly, bf16, stride 16, K3 KV on; bits in results/p69/dp/bits_{H7,HG7}.npy, results/p52/bits_DB7.npy):
 - mean bits H7 2.95, HG7 2.98, DB7 2.93. HG7 moves bits from layer 0 (H7 5.1 -> 4.0) to layers 11-15 (H7 2.5-2.8 -> 3.0-3.4);
   fewer 8-bit heads (24 -> 9), more 3/4-bit. Same width as H7 on 74% of heads.
 - ratio p65/(sum of p69 heads), median by layer band 0-5 / 6-11 / 12-17 / 18-23 at w2: 0.5 / 1.3 / 3.9 / 0.3; at w4:
   0.5 / 2.3 / 12.6 / 3.4. So the p65 setting prices layers 12-17 far higher (relative to layers 0-5) than p69 does.
 p65 differs from p69 in four factors at once: stride 16 vs 128, K3 KV on vs off, bf16 vs fp32, 8 heads jointly vs one.
Task:
 A. Factor separation (single heads only, p69 fp32 harness, 32 windows): 4 heads per layer band x 4 bands, widths {2,3,4}.
    Switch ONE factor at a time from the p69 setting: (1) stride 16; (2) K3 KV on; (3) both. (bf16 skip: p68 floor.)
    Report per band the cost ratio vs p69 and whether it reproduces the band pattern above (layers 12-17 up vs 0-5).
    Reuse p71's stride-16 layer cells (gs15 E-0128 p71/cells_s16) where they already cover a head/width.
 B. Causal test on accuracy: hybrid plans at the same state bytes as H7 (6998368): (i) H7 with layers 10-17 taken from HG7,
    (ii) H7 with layer 0 taken from HG7, re-balanced to equal bytes by moving the cheapest p69-cost steps; MATH p12 dev,
    K3, seeds 6-9 (code/p52acc.sh, add lines to p52/accjobs.txt), paired vs H7 and HG7. Which part of HG7 carries the gain?
 C. From A+B: the head-level cost change that reproduces HG7's allocation (e.g. price at stride 16 with K3 on), rebuild
    head DP at 4.45 and 5.78 bits, list the width changes vs H7 / HG7. Accuracy of that plan only if A+B point to it.
Write results/probes/p73.md (Korean) + report.md p73 section; answer first; per factor: differs/same and the number.
