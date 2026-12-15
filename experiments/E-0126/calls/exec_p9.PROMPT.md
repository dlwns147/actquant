# E-0126 p9 — make the D3 result solid (gs15 GPU 7 only)
Read experiments/E-0126/prereg.md and report.md "probe p8" (K2S5 6,858, JK128L16 6,466, S20 6,010 serving tok/s; CUDA attention attn126c E126_ATTC=1, fused flush fl126; S20 needed E98T_MARGIN=4, late-window ~5,400).
WORK THROUGH ALL STEPS; stop only when done or the budget (5 GPU-h) is used; no questions.
1. Defaults: E126_ATTC=1, E126_PACK=1, E126_CONV=1, fused flush on (record the amendment). Oracle: top-1 vs the vLLM teacher (bar 98%) for K2S5, JK128L16, S20 with the new attention; 120-item accuracy spot check only if below.
2. `_sts` state-codec kernel (30-36% of device time; 0.39 of roofline): fused update reading codes + aux once, writing once; decay-queue term folded in; codec oracle (state after N steps vs exact codec; top-1 >= 99.5% vs current engine on 128 items, D-081 tolerance). Target >= 0.6 of roofline.
3. Serving tok/s (600 s, 2,048-item pool, continuous admission), 2 repeats each: K2S5, JK128L16, S20, and the new candidate arm K3-LS20 (K3 KV, fp32 state switching to S20 when the cap binds; code in experiments/E-0132/code/fq125.py, ls132.sh — wire the switch into the packed engine as a one-way state re-encode, oracle: tokens equal before the switch). Report mean and spread; D3 bar 6,000 for every arm.
Korean section "probe p9".
