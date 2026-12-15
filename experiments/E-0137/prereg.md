# E-0137 — D1 confirmation at 93 MB

**Stage 1.** On Qwen3.5-4B AWQ W4 (awqclipstd), compare held-out MATH accuracy for D vs G at 93 MB. Both use KIVI g128 K3 KV and the GGA+PW codec and queue at identical state bytes (~20 MB). D allocates head widths by E-0118 cost-based DP and G uses the GGA+PW rule.

**Lock and measure.** Freeze plans and PM-KVQ thresholds from the dev ledger before decoding. Accuracy runs use the vLLM fake-quant path of E-0128 p12 (run131 / fq125, the path all dev numbers come from). Per-run peak = the deployment ledger (E-0128 sched121, as in every dev table): stored state bytes of the frozen plan + PW queue + (n_in + n_gen) × K3 g128 KV bytes per token incl. scale/zero metadata, from each row's own n_in and n_gen; it is the memory a packed deployment holds, not the fake-quant process footprint. The packed engine (E-0126, accuracy-equivalent per E-0126 p11) loads both frozen plans and measures its arena bytes for one 2,048-token request per arm, after verifying the loaded plan, the resident state dtype and every persistent buffer (PW queues) per arm. Gating peak per row = packed arena(2,048) + (n_in + n_gen − 2,048) × K3 g128 KV bytes per token; the per-arm mean over rows gates. The ledger stays the dev-comparable report. Require gating D peak ≤ 96 MB and gating G peak ≥ gating D peak − 3 MB (one-sided: a lower D peak only disadvantages D); analyze137.py reads the arena bytes from an input file and returns 'unconfirmed (memory)' if either bound fails. Report dev-to-held-out peak errors.

**MATH.** Use Suite v1 decoding and scoring, cap 16,384, no eviction or memory cap. From the E-0118 pool exclude pilot118, smoke20, fresh120, fresh120_p12 and all other dev IDs. Count eligible items in frozen A0 length bins (2–4K, 4–8K, 8–12K, 12–16K). Draw 60/bin from sorted IDs without replacement (seed 137), taking all in any short bin. Freeze manifests and report shortfalls.

**Decision.** Average shared seeds 0–3 per item in stage 1. Bootstrap the mean paired D−G difference within strata (10,000 draws, seed 137). Accept the claim if memory qualifies and the one-sided 95% lower bound is >0; a qualified MATH upper 95% bound ≤0 defeats it; otherwise unconfirmed. Scope: the claim is the state-allocation contest at K3 KV, 93 MB (D1 acceptance for that method at that budget); the joint KV:state-split claim (D-126) stays open. At 240 items × 4 seeds, paired SD ≈18.6 pp (1.7×√120, p11 fresh120), SE ≈1.2 pp and 80%-power MDE ≈3.0 pp vs +4.4 pp observed.

**Suite.** CHARTER 3b Suite v1, MATH part only for the claim: same decoding, scorer and 16,384 cap; deviations: (a) held-out items from the E-0118 A0-length-stratified pool instead of a fixed set, so strata are equal-sized (the gain sits in long items); (b) a fixed-budget two-arm contest instead of the joint grid, because the claim is the state allocation at one budget (scope line); (c) RULER at 32K only (stage 2, report-only).

**Verdict of record.** score.py cannot express the stratified bootstrap rule: the locked analyzer `code/analyze137.py` writes `results/verdict_record.json` (inputs, each gate, the action) and is the verdict of record; finalize.sh runs it.

**Stage 2 (separate claim, does not gate stage 1; own launch after stage 1).** RULER-hard uses D93 vs KIVI K3+fp32 at measured peaks, greedy string match on 50 new 32K items per E-0106 task (seed 137). For paired loss (reference−D), pass if loss + 1.645×task-stratified paired SE ≤5 pp. Report the measured SE and bounds; with 200 items this resolves a margin of about 5 pp only, so it is reported as a non-inferiority estimate, not a gate.

Secondary arms (own launch after stage 1, report-only): MATH D−G at 82 MB (~9 MB state), PM-KVQ+rule at both state budgets and KIVI K3/K4+fp32 and PM-KVQ+fp32 at measured floors (PM-KVQ all-2-bit). Report ZebraLogic cell accuracy for D/G at both state budgets and KIVI K3+fp32 on up to 120 Suite v1 items drawn from sorted IDs without replacement (seed 137), excluding zebra120 and all dev IDs. Use shared seeds 0/1 for secondary comparisons. Report peak MB, per-stratum accuracy, cap-hit counts and mean `n_gen` per arm.

**Budget.** Stage 1 ≤4 h wall on 6 GPUs (≤24 GPU-h), stage 2 ≤16 GPU-h with RULER first, total ≤40 GPU-h. At a cutoff, report completed cells and shortfalls.
## Review dispositions
- Review 1 issue 1: accepted — primary narrowed to D93 vs G93 (stage 1, 4 seeds, MDE ≈3.0 pp); 82 MB and PM-KVQ reported only.
- Review 1 issue 2: accepted — guardrail is a one-sided non-inferiority bound (loss + 1.645·SE ≤ 5 pp), stage 2.
- Review 1 issue 3: accepted — one-sided tolerance (G peak ≥ D peak − 3 MB); probe p1 (results/probes/p1.md): eligible items 196–854 per bin (≥60), dev-ledger vs measured peak −4.7..+3.0 MB.
- Review 1 issue 4: removed — the static-cell clause.
- Review 1 issue 5: accepted — ZebraLogic report-only.
- Review 1 issue 6: accepted — per-stratum accuracy, cap hits and mean n_gen per arm registered.
- Review 1 issue 7: accepted — the result decides D1 acceptance at 93 MB; 82 MB stays a secondary estimate.

- Review 2 issue 1: accepted — stage-1 MATH alone decides the claim; the RULER guardrail is a separate reported non-inferiority claim.
- Review 2 issue 2: accepted — one-sided D peak ≤ 96 MB.
- Review 2 issue 3: accepted — scope line: state-allocation contest at K3, 93 MB; joint-split claim stays open.

- Launch check 1 issue 1: accepted — ledger is the dev-comparable report; gating per review_3 issue 1.
- Review 3 issue 1: accepted — gating peak = packed arena(2,048) per arm (plan, dtype, buffers verified) + per-token K3 KV extrapolation per row; analyze137.py gates on it.
- Launch check 1 issue 2: accepted (code) — smoke adds same-input reference rows (fix round).
- Launch check 1 issue 3: accepted — verdict-of-record line; finalize runs analyze137.py.
- Launch check 1 issue 4: accepted — stage 2 and secondary arms are their own later launches (body lines).
- Launch check 1 issue 5: accepted — Suite line with deviations.
- Launch check 1 issue 6: accepted (code) — smoke bin labels fixed (fix round).

## Revision history
- Revision 1 (12-16 01:4x, Codex author): r1 (prereg.r1.md) had a min over 4 pairs at 2 budgets, two-sided 3 MB matching, a static-cell clause and a 2 pp point guardrail; superseded per review_1.
- Revision 2 (12-16 02:0x, PI applying review_2 fixes verbatim): guardrail no longer gates acceptance; one-sided D peak; scope line.
- Revision 3 (12-16 02:1x, before any data, PI per launch_1): registered peak = ledger report + packed-arena gate (review_3), Suite line, verdict-of-record line, stage-2/secondary launches separate.
- (superseded) Fix-checked: fixcheck_2, sha256 e6f48e3fdcfd613f
- Fix-checked: fixcheck_3, sha256 a5d396ec65cff400
