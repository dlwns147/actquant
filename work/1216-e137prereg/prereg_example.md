# E-0136 — state-only allocation: OUR DP head-mixed state plan vs GGA+PW's own mixed-precision state allocation, same codec, same state bytes (user 12-15 15:0x)
- User: "우리 state dp 기반 state mixed precision 이랑 GGWPW 기반 state mixed precision 성능을 비교하라고" (D-122).
- Both arms use the GGA+PW state codec (GGA quantizer + pure-write queue); only the per-head width allocation differs. KV is identical in every arm (bf16 KV, no cap, no eviction: D-121), so any difference is the state allocation.
- Arms per state budget B in {9.09 MB (= GGA@4 uniform bytes), 20 MB, 30 MB}:
  (A) ours: DP allocation over head groups x widths from measured unit costs (E-0118 DP plans S-9 / S-20 / S-30, and the E-0128 v1-cost DP at the same bytes);
  (G) GGA+PW's allocation rule as in arXiv:2610.39931 (its mixed-precision / bit-allocation recipe; Table 7 5.784 b setting), reproduced at budget B; plus GGA uniform at the matching width (GGA@4 at 9.09 MB);
  (R) reference: fp32 state.
- Metrics: strided chunked JSD vs the ORIGINAL bf16 Qwen3.5-4B (D-123) (stride 128, 40 traces, last512 + 0-2K/2-4K/4-8K/8-16K windows; no decode replay, D-108) for every arm; accuracy on fresh 120 MATH (E-0132 pilot_fresh120) x 2 seeds, cap 16,384, uncapped memory.
- Read-out: per budget, A − G in JSD and accuracy (pt ± paired SE); which allocation wins at which budget and length window. Exploratory, no lock.
- Budget <= 8 GPU-h.
