# Facts
- Goal (G-80): a state mixed-precision cost model better than the latest published one (state: GGA+PW / PACE / STEP). Not met. Incumbent: GGA Eq. 8; our DP over its costs beats GGA's rule at 7-9 MB (+3.7 +- 1.2 points at 9.09 MB, MATH dev), an allocator gain.
- E-0152 p2 (experiments/E-0152/results/probes/p2.md): 24 equal-byte swaps of two heads' widths, two 16K documents; Spearman of three Eq. 8 forecasts with the change D of JSD to the fp32-state reference: 0.02, 0.19, 0.17, CIs span 0. 14/24 within 2 SE.
- E-0152 p3 (.../p3.md): D = M + P, M = JSD(B,A) mean 0.0120, P mean -0.0112, D 0.00075; base JSD 0.0267. Between-document Spearman: M 0.92, P 0.93, D 0.05. SD of D over exchanges 0.0005 (doc 1) and 0.0013 (doc 2). M against the index of the earlier changed layer: -0.95 (about 0.017 for layers 0-1, 0.012 for layer 9, 0.005 for layers 16-18); no Eq. 8 forecast or width-energy rule ranks M. P close to -M follows from small D.
- The replay is deterministic: the reference against itself gives JSD 0. The state, the KV (K3) and bf16 arithmetic all round after every step.
- E-0147 p2: one 2<->3 swap moved outputs by TV 0.06 and the distance to the reference by 0.0005 or less.
- Math target: a state precision cost that predicts long-horizon output damage; blockers csx1 (feedback vs exogenous accumulation), stc1 (4-bit path to 16K).
- Ruled out: stride 1, 2-bit-base costs, head groups in state costs (user); gradient costs as our own method.
- Readings: process/readings/E-0152-p2, process/readings/E-0152-p3 (its next = option 1).
