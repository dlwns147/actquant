# Facts (measured, with files)
- Goal G-80 (user): state and KV mixed-precision cost models that beat the best published modeling; state first, then KV (G-81). Criterion: better than published modeling; acceptance D1: paired win at equal measured memory vs the best static KV x state cell and KIVI g128 / GGA+PW / PM-KVQ.
- Incumbent state: DP over GGA's 2K Eq. 8 costs beats the GGA+PW rule at 7-9 MB (MATH p12 dev 9.09 MB +3.7+-1.2; 7 MB +16..+19) - allocator gain (experiments/E-0128/report.md). Joint KV+state DP ties incumbents (72 -1.4, 82 +1.8, 93 +1.1).
- Math target lines: state - precision cost capturing finite-horizon error growth (E-0148: L22 h16 R 8,831 at 2 bit, 33.1 at 3 bit over 4K tokens); open step: carry feedback vs exogenous accumulation (csx1), 4-bit path (stc1). KV - long-generation K/V exchange cost differing from KVTuner / gradient rivals in a pre-decidable case.
- E-0149 p1 (experiments/E-0149/results/probes/p1.md): one non-benchmark 16K doc, W4, fp32 state, teacher-forced: JSD to bf16 KV K3V3 3.75e-3, equal-byte odd-layer K4V2 6.03e-3, diff +2.28e-3 [+1.83,+2.76]e-3, 16/16 blocks; 0.147 GPU-h/doc for 3 paths.
- No systematic held-out prediction test exists for Eq. 8 (state) or any KV cost model; cak1 ranking certified only for KV 3-4 / state 6-8 bit; unit sums over-predict whole JSD (0.61-0.76).
- Closed today: state candidates C-0175..C-0177, csx1, stc1 (PARK); KV ksm1 (known), kvl1 (known).
- Ruled out (user): stride 1 (G-51), 2-bit-base costs (G-57), head groups in state costs (G-62).
