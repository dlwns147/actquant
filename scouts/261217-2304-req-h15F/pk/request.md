User (12-17 23:0x, verbatim): "그니까 긴풀이를 어케 재냐고 왜 gradient는 긴거 안쓰는데도 어느정도 잘되고" /
"그니까 그걸 다재려하니까 오래 걸리지 아오 그게 현실적이라 생각해?"
Request: a REALISTIC way to price 768 GDN state heads x widths {2,3,4,6,8} for long reasoning generation (16K tokens), without
measuring every head x width by forward JSD on long traces (p76: ~75 s per cell, 768 cells per width = 16 GPU-h per width).
Facts: Qwen3.5-4B hybrid, W4 AWQ, K3 KV, GGA+PW state codec. Accuracy (MATH dev, 4.45 bits/value): head DP from short
WikiText forward JSD costs 37.9%, from Eq. 8 gradient costs (writeback adjoint, WikiText 32x2048) 46.7%, a plan with more bits
in layers 10-17 53.5%. Failure = non-termination (95% of wrong answers hit the cap). Long-trace forward JSD (p72 MATH traces,
p76 non-bench DeepScaleR traces, 16-token chunks, PW, K3) orders these plans as accuracy does; the plans separate only after
2K tokens. Gradient costs correlate 0.93 with head memory length 1/(-log decay) (p29). p29 also found whole-plan JSD at
stride 1 ordered two 82 MB joint plans opposite to accuracy. Constraints: no stride 1 cost measurement, no head groups,
no bench data in calibration, never a quantized base.
