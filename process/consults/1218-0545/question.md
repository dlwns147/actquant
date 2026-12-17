# Consult: 16K gradient pricing of the GDN state
User (verbatim, 2026-12-18): "16k gradient 는 재봤나? 이전 세션에서 좀 밀던거던데 프로세스 밟아보든가"
(= Was the 16K gradient measured? An earlier session was pushing it; take it through the process.)
Standing user rule D-137: focus on gaps of the latest best research and mathematical modeling; no new GPU experiment to discover.

## Facts (files here)
- E-0138 p1 (E-0138_report.md, e138_p1.md): at 6,998,368 B state, K3 KV, MATH fresh120_p12 seeds 6-9: A = 2K Eq. 8 gradient prices
  (DB7) 46.67%; B = A x window correction c(tau_h/2, W) (arXiv:2612.12939) 37.92% (-8.75, SE 2.04); C = Eq. 8 adjoint on 24
  non-bench 16K traces 27.92% (-18.75, SE 2.62); also worse on < 4K-output items; loss = more cap hits (50.8 / 59.8 / 68.3%).
  C's prices are reproducible (split-half 0.992). Price path = bf16 W16 teacher forcing on reference traces, no codec (differs from deployed).
- E-0138 p3 (offline): C's plan change is not a layer-scale effect: A and C have no common within-layer optimum in 24/24 layers.
- E-0138 p2: horizon-resolved adjoint prices H = 2048 (E) and H = 4096 (F4) at 10 write positions per trace, done (768 heads; mean
  cost per width in the logs); plans + decode cancelled (DEC-1218-j), no offline comparison with C done yet.
- E-0139 p1/p2: replay injection 0.4-0.7% of one-step; per-head price must be layer-output error; cross terms rarely flip signs.
- E-0142 p1: fp32 state from 4K recovers +29.9 points over the carried 7 MB state; layer 22 head 16 at 2 bits blows up (3,824x).
- Readings: e138_p1_reading.md, e138_p3_reading.md. Derivations: lht1 (long-horizon state cost; plans retired), srp1 (in revision).
- Frontier 2026-12-18 (frontier.md): GGA+PW Eq. 8 (one-write cost on a clean trajectory), window-corrected Fisher 2612.12939, STEPQuant, PACE.

## Decision it serves
Whether 16K (long-horizon) gradient pricing is closed, or there is a version worth carrying into the state cost model (srp1) or an
analysis on existing data (no GPU); and if so which, with what it would decide.
