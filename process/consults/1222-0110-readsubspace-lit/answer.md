# Literature scout (Claude agent, web), 2026-12-22: is the future-read-subspace finding published?
Verdict: not found as published. Nearest priors (full text read: 2609.30950, 2609.38169 STEPQuant, 2611.38968; others abstract only):
1. 2609.30950 Low-Bit Recurrent States in Hybrid LMs: per-channel weight = DIAGONAL of expected observability Gramian over future transported queries; deployed proxy drops query term; bit allocation only; Qwen3.5 + Nemotron-3-Nano-4B. Ours: off-diagonal low-rank structure, direction controls, oracle vs causal gap.
2. 2609.38169 STEPQuant: key-row readout energy E[(A^T q)_i^2], coordinatewise, calibration-static (= our static / r=Aq baseline).
3. 2503.24358 SQuat: KV, query-orthogonal error from prompt queries.
4. github thymeed/ssm-state-quantization (Mamba-2 130M/370M): projecting RTN error out along CURRENT C_t HURTS ppl (+13.4) -- must reconcile (off-grid?).
5. 2610.15709 Preserving Updates: update-swamping, low-rank bypass, bounded directional rounding (update direction, not read).
6. 2611.38968 Joint KV+State: full-precision error feedback; no direction analysis.
7. 2610.15139 dynamic scaling feedback loop; 8. 2611.01864 LoReS (stochastic rounding, value-axis scales); 9. 2610.11245 ReadKV; 10. 2608.04074 NOVA-KV; 11. 2612.28739 / 2611.36893 / 2609.33051 low-rank state; 12. 2510.02823 COMPRESSM (not opened).
Ideas: full-matrix observability Gramian (online EMA low-rank) to shape residual; read-subspace-restricted error feedback with re-snap; lookahead/learned pseudo-queries (FBQ 2611.33679) transported through predicted A; memory-length-aware calibration windows (2612.12939); direction-aware rounding.
