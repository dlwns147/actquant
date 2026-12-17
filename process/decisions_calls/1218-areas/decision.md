# Decision: the areas of the next scout batch (12-18 01:2x) — Codex picks the areas itself (PROCESS "Decision review": a batch's areas)
User, verbatim, 12-18 01:2x: "그니까 관련 최신 연구를 바탕으로 계속 gap 으로 모델링 제안을 하라고 프로세스를 밟아서"
(= keep proposing modeling gaps grounded in the latest related research, through the process).
Context: D1 (joint KV + recurrent-state allocation on Qwen3.5-4B, W4 fixed; user G-65: STATE ONLY until a state method is
settled; D1 also asks for a mathematical model of mixed-precision state/KV quantization cost, deliverable: math).
Current tests (all from user-request co-proposal batches, no scout batch since 12-16): E-0138 (2K Eq. 8 vs 2612.12939 correction vs
16K-trace adjoint vs cap prices), E-0138 p2 (corpus vs horizon), E-0139 (exact codec replay vs one-step residual ranking), E-0140
(backward-free prices: forward R x layer sensitivity, 2609.30950 Gramian). Derivations: cak1 valid, lht1 valid with scope.
Recent papers in the literature map (2026-09..12): 2612.12939 (memory-length-aware state pruning; Table 5 quantization), 2609.30950
(forward Gramian state weights), 2610.39931 GGA+PW, 2609.38169 STEPQuant, 2609.04098 (why GDN survives 4-bit), 2611.38968 joint
KV/state, 2612.11997 (compression breaks long CoT), 2612.13272 (paired-world revision damage), PACE, LeapQuant, ReplaySSM.
Choose the areas (2-4 slice keys, ';'-separated short terms that match the literature map) for ONE larger batch whose candidates
must be mathematical models / methods grounded in the newest papers' limits, for the state side of D1. Say which frontier rows /
paper limits each area targets, and whether the frontier or the literature slice needs a refresh (literature reader) first.
