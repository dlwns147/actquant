# E-0138 p4 — offline (CPU, existing tables): does the adjoint horizon (2K / 4K / 16K) flip same-byte same-layer width exchanges, reproducibly?
Basis: review process/consults/1218-0545/answer.md (Codex consult `next` + `drop_if`; PI position pi.md agrees: offline only, no decode)
Follows: consult next verbatim: "기존 p2 로그의 write 위치 일치를 확인하고, p3의 동일 바이트 4비트 이상 교환을 E/F4 전량 및 반분 가격표에서 비교한다."
Differs from p2: no plans, no decode, no GPU (user D-137: no new GPU experiment).
Already measured: results/probes/p1.md (16K Eq. 8 plan C -18.75 vs 2K A), results/probes/p3.md (A vs C no common within-layer optimum in 24/24 layers; split-half 0-6%), p2 runs E_h2048 / F4_h4096 (768-head horizon-resolved price tables, done) — leaves open whether the horizon itself, at matched write positions, flips exchanges.
Grounding: none — offline re-analysis of existing price tables for a consult question; theory = lht1 / srp1 derivations.
Analysis: C (16K) differs from A (2K) in corpus, loss window and snapshot positions at once. E (H=2048) and F4 (H=4096) share write positions per trace, so E vs F4 vs C isolates the horizon. If no equal-byte >=4-bit exchange flips sign reproducibly between horizons (split-half), horizon-based allocation analysis closes.
Derivation: lht1 (horizon truncation); srp1 open assumption "a short adjoint window can change an equal-byte width exchange".
Stop if: no sign reversal between E and F4 (and C where positions match) that reproduces in both split halves, or exchange margins not identifiable from the stored tables -> close horizon-based allocation analysis; write it.
Executor: sonnet. CPU only (no GPU at all). Budget: small.
Setup check: confirm the write positions per trace of E and F4 are identical (from the p2 logs / .pt files) and say how C's positions relate.
Work:
 1. Load /SSD/actquant_rloop/E-0138/p2_E_h2048.pt, p2_F4_h4096.pt (convert to npz if needed, container python), and C's table (p1).
 2. Take p3's equal-byte >= 4-bit exchanges (results/probes/p3*.json) plus all equal-byte 4<->6, 6<->8 same-layer exchanges.
 3. For each: margin under E, F4, C (full tables and each split half). Report the count and share of sign reversals E vs F4, F4 vs C,
    E vs C; how many reproduce in both halves; by layer band (0-5, 6-11, 12-17, 18-23); the 10 largest reproducible reversals.
 4. Per-width Spearman E vs F4 vs C over the 768 heads; within-layer top-set overlap.
Write results/probes/p4.md (Korean) + report.md section; answer first; differs/same per comparison. Commit. Clean temp files.
