## Decisions

1. **Accept, power.** The fresh-set gain was +1.5 pp at 82 MB and +4.4 pp at 93 MB. Use only D93 vs G93 for confirmation. The four-seed records give an 80%-power MDE of 3.0 pp at 240 items.
2. **Accept, guardrail.** Replace the noisy 2 pp cutoff with one-sided non-inferiority for D93. Set the margin at 5 pp, the reviewer’s material-loss case. The 2.5–3 pp SE is a planning estimate because E-0106 lacks the exact pair.
3. **Accept, memory match.** G93 used 4.1 MB more than D93 in p18, which would invalidate a conservative comparison under the old rule. Use the one-sided tolerance and report peak errors and eligible counts.
4. **Accept, static cells.** Delete the clause. F3 measured 121.5 MB and the proposed K2 cell has no registered peak.
5. **Accept, ZebraLogic.** Make it report-only. The 2 pp threshold is smaller than the roughly 3 pp SE, and 157–195 of 240 runs hit the cap.
6. **Accept, diagnostics.** Register accuracy by stratum, cap hits and generation length. D82 had 46 cap hits and 8,059 mean tokens versus G82’s 59 and 8,884.
7. **Accept, decision.** The locked comparison decides D1 acceptance at 93 MB. The 82 MB gain stays a secondary estimate.
8. **Accept, wall clock.** Run only D93 and G93 in the first four-hour cycle. Put the guardrail and reporting arms in stage 2.

# E-0137 — D1 confirmation at 93 MB

**Stage 1.** On Qwen3.5-4B AWQ W4 (awqclipstd), compare held-out MATH accuracy for D vs G at 93 MB. Both use KIVI g128 K3 KV and the GGA+PW codec and queue at identical state bytes (~20 MB). D allocates head widths by E-0118 cost-based DP and G uses the GGA+PW rule.

**Lock and measure.** Freeze plans and PM-KVQ thresholds from the dev ledger before decoding. On the packed engine, measure mean per-run peak bytes through `n_in + n_gen`, including state, queue, KV payload and metadata. Require D within 3 MB of 93 MB and G peak ≥ D peak − 3 MB. Report dev-to-held-out peak errors.

**MATH.** Use Suite v1 decoding and scoring, cap 16,384, no eviction or memory cap. From the E-0118 pool exclude pilot118, smoke20, fresh120, fresh120_p12 and all other dev IDs. Count eligible items in frozen A0 length bins (2–4K, 4–8K, 8–12K, 12–16K). Draw 60/bin from sorted IDs without replacement (seed 137), taking all in any short bin. Freeze manifests and report shortfalls.

**Decision.** Average shared seeds 0–3 per item in stage 1. Bootstrap the mean paired D−G difference within strata (10,000 draws, seed 137). Accept D1 at 93 MB if memory qualifies, the one-sided 95% lower bound is >0 and the guardrail passes. A qualified MATH upper 95% bound ≤0 or a guardrail lower bound >5 pp defeats D1. Otherwise D1 is unconfirmed. At 240 items × 4 seeds, paired SD ≈18.6 pp (1.7×√120, p11 fresh120), SE ≈1.2 pp and 80%-power MDE ≈3.0 pp vs +4.4 pp observed.

**Stage 2.** RULER-hard uses D93 vs KIVI K3+fp32 at measured peaks, greedy string match on 50 new 32K items per E-0106 task (seed 137). For paired loss (reference−D), pass if loss + 1.645×task-stratified paired SE ≤5 pp. Report SE (planned 2.5–3 pp) and bounds.

Report MATH D−G at 82 MB (~9 MB state), PM-KVQ+rule at both state budgets and KIVI K3/K4+fp32 and PM-KVQ+fp32 at measured floors (PM-KVQ all-2-bit). Report ZebraLogic cell accuracy for D/G at both state budgets and KIVI K3+fp32 on up to 120 Suite v1 items drawn from sorted IDs without replacement (seed 137), excluding zebra120 and all dev IDs. Use shared seeds 0/1 for secondary comparisons. Report peak MB, per-stratum accuracy, cap-hit counts and mean `n_gen` per arm.

**Budget.** Stage 1 ≤4 h wall on 6 GPUs (≤24 GPU-h), stage 2 ≤16 GPU-h with RULER first, total ≤40 GPU-h. At a cutoff, report completed cells and shortfalls.