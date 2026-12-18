# E-0145 p2 — records-only check: can existing E-0145 p1 traces bound the K3 correction on the L1 h25 / L12 h6 exchange below its OP margins?
Basis: reading process/readings/E-0145-p1/reading.md (its `next`, first_step verbatim: "보고된 상위 창의 지배를 만든 기존 네 셀의 paired dL 행과 OP scalar 선형 응답에 같은 K3-read clamp 또는 decoded-write 동일성 정보가 남아 있는지 대조한다. p1의 가격과 ΣσN은 총차의 기준으로 쓴다.").
Follows: next (the reading's first_step) on E-0145 p1 saved outputs (results/probes/p1.md, report.md, per-window rows); read-only, CPU only.
Already measured: E-0145 p1: M_K1 +0.094 +- 0.139 (s0), +0.669 +- 0.526 (s1); top-3 windows 56% / 83% of sum |M|; K3-off linear ratio 1.03.
Grounding: none — records check named by the Codex reading (D-138: no new experiment).
Analysis: a below-margin certificate needs, per window and cell, either a K3-read clamp or decoded-write identity record paired with the dL rows; without such traces the exchange cannot be decided and closes as PARK.
Derivation: k3b1 (A4).
Prediction: none — the one missing fact is whether the saved p1 outputs contain paired clamp / decoded-write identity information for the dominating windows.
Stop if: the saved outputs hold no per-window paired clamp or decoded-write identity data -> report "absent", nothing else.
Executor: sonnet. CPU only, read-only on experiments/E-0145; no GPU.
Work: list what p1 saved per window and cell (dL rows, OP linear responses, code-flip counts, decoded payload hashes, clamp flags); for the top-3 windows of each draw say which of these exist; if clamp or identity data exist, compute the certified bound of the K3 correction per draw against 0.002131 / 0.002772.
Write results/probes/p2.md (Korean) + report.md p2 section (answer first). Commit only experiments/E-0145.
