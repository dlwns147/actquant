# E-0140 report

## p1 (status: probed) — answer: RETIRE backward-free state pricing under K3. results/probes/p1.md (Korean)
- Budget 6,998,368 B, 24 p76 traces, PW-queue-retained whole-plan JSD: B 1.60e-2; arm 2 (R x forward FD s_l) 2.35e-2 (+7.5e-3, z 8.7); arm 4 (2609.30950 weights x forward s_l) 2.31e-2 (+7.1e-3, z 8.5). Same verdict under the queue-reset scorer. R is not retired on its own (arm 3 - arm 1 = +7.7e-4, z 6.2; small against the gap to B).
- Side observation (3 plans): queue-retained replay ranks A < B < C like E-0138 accuracy; the p76 queue-reset scorer ranks C < A < B. A few heads' state diverges at 2-3 bits under the retained codec (cause not established).
- Not exact: ref vs ref 4.5e-10 (retained), 8e-6 (reset). FD eta/2 check off on layers 1, 3, 4, 6, 7, 20. E-0138 A's matrix is W16 without KV quantization (brief said K3 on). Over budget: ~5.8 of 5 GPU-h.
- Code in code/ (harness h140.py, hook140.py, fq140.py, ana140.py), numbers in results/ (read1.json, read2.json, state_blowup.json, plans/). Large outputs: gs15 /SSD/actquant_rloop/E-0140/{out,logs}. That folder also holds files dated before this call (R_c24.npz, FD8.json, FD6/R24/wt2 logs) from another session; not used here.
- Lanes used: gs15 GPU 0, 1, 2, 4, 5, 7 (all released).
