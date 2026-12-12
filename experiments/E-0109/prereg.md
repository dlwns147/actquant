# E-0109 — GGA+PW state at other bit budgets (quick test; user 12-13 04:1x "간단히 테스트 해봐 ggapw는")
kind: quick measurement. Suite v1 deviation: vLLM fake-quant runner (D-088); MATH e90 (200, Levels 3-5) + ZebraLogic (100), cap 16,384.
- Question: does re-planning GGA at a larger integer budget (5, 6 bits nominal; + PW queue) give intermediate state levels with a better
  memory / long-output trade-off than GGA@4+PW (5.78 b) and fp32, on top of KV3 g128?
- Arms: K (KV3 + fp32), K3S5 (KV3 + GGA@4+PW, existing E-0098 x17 / E-0108 rows), K3G5 (KV3 + GGA@5+PW), K3G6 (KV3 + GGA@6+PW); optional
  K3G3 (GGA@3+PW) if time allows.
- Read: accuracy (MATH) / cell accuracy (ZebraLogic) by A0 output-length bin and pooled, bytes per sequence (state bits per value from the
  plan's bytes_formula + PW queue), cap rate.
