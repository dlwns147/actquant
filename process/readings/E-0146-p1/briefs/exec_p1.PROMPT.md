# E-0146 p1 — C-0177 (V35K K3) PARK feasibility: expected first-disagreement probability E[W] of one screened 2<->4 state exchange over deployed-length outputs
Basis: committed scouts/261218-0218-V35K K3 re-gates (regate_K3_claude.md and regate_K3_codex.md, both PARK moderate; Claude's `missing` line verbatim is the measurement; Codex's `missing` (precision per GPU-h on 32 dev problems) is its conditional second step, not run here). Read candidate K3 in scouts/261218-0218-V35K/candidates.md in full (pair nomination rule, replay screen, coupling definitions).
Follows: E-0144 p1 (clean / OP Eq. 8 costs and 7 MB plans, experiments/E-0144/results/), E-0139 p3 / E-0142 (divergent heads (19,14), (19,15), (22,16), (22,17) = the replay screen list).
Differs: teacher-forced per-step post-sampler TV d_t between two plans that differ by one legal 2<->4 exchange, instead of accuracy.
Already measured: E-0144 (OP vs clean widths 4.2% / 3.3%), E-0145 (K3 code flips ~100x first-order response).
Grounding: none — PARK feasibility measurement fixed by both re-gates (D-138: measurement a model needs).
Analysis: W = 1 - prod_t (1 - d_t) is the chance two assignments ever disagree along a deployed-length output; the candidate's weighted estimator has variance ratio <= ~W against direct coupled selection (arXiv:2502.01754), so a large W removes its advantage.
Derivation: none (candidate's coupling identity; regate_K3_claude.md).
Prediction: none — the one missing fact is mean W over 32 dev traces for the nominated pair.
Stop if: no legal surviving 2<->4 exchange exists in the screened 7 MB Eq. 8 plan under the candidate's nomination rule -> report that, no measurement.
Executor: sonnet. gs15 GPUs (check `nvidia-smi --query-compute-apps` first; no co-location), <= 1 GPU-h.
Setup check: the two plans are byte-equal (packed state bytes identical) and differ only in the nominated pair; with identical plans d_t = 0 exactly on one trace.
Work:
 1. Screened 7 MB Eq. 8 plan (clean 2K Eq. 8, draw s0, the four divergent heads held >= 4 bit as the screen; reuse E-0144 plan files if valid). Nominate ONE legal 2<->4 exchange by the candidate's rule BEFORE any trace is run, from calibration data only; write it to results/pair.json with the reason.
 2. 32 A0 dev traces with A0 length >= 4K (non-benchmark dev items, as the candidate names), teacher-forced through both assignments with the deployed sampler, K3 g128, GGA+PW; log d_t per step and W per trace.
Results (decided before the run, from regate_K3_claude.md): mean W >= 0.8 -> retire the weighted selector (C-0177 closed; direct coupled selection is an application of 2502.01754); mean W <= 0.5 -> report; the 32-item cost and second-moment pilot (Codex's missing) is the next step after a reading; 0.5-0.8 -> report; pilot decided after the reading.
Write results/probes/p1.md (Korean) + report.md (answer first; W distribution per trace; differs/same). Commit only experiments/E-0146. Clean temp files.
