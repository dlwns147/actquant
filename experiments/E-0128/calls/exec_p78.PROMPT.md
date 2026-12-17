# E-0128 p78 — Lifetime-weighted JSD: short JSD per injection x error lifetime measured from the real recurrence on long traces
Basis: reading process/readings/E-0128-p76a; user 12-17 23:1x: "jsd로는 그냥 긴거 재는고말고 오차가 얼마나 남는지 못해? 아니면 다른
score 를 제안을 하든가". Runs next to p77 (long-trace gradient); both are scored against the same 192 measured heads.
Model (PI): a GDN head's state error injected at token t evolves as E_{t+1} = a_t (I - b_t k_t k_t^T) E_t (gate a_t, write
strength b_t, key k_t; the new write itself is exact). Per-token rounding injects fresh error every token, so the long-run
damage of a head = (damage of one injection, read on the output) x (how long an injection survives). Score:
  C(h, w) = J_short(h, w) x L_h / L_ref,  L_h = sum_{d>=0} E_t || Phi_h(t+d, t) e ||^2 / || e ||^2  (truncated at 16K),
Phi_h = product of the per-token transition maps of head h along the trace, e = a random unit error (or the GGA rounding
error pattern of width w if cheap). J_short = existing short JSD costs (p69 fp32 KV off, and p75 K3 where available);
L_ref = the effective window the short JSD saw (state it).
Executor: sonnet. Budget <= 3 GPU-h. Lanes: gs15, after p76 / p77 free a GPU (never 3, 6); the lifetime part needs only
one forward per trace to record (a_t, b_t, k_t) per head and then cheap 128-dim recurrences.
Steps: 1. Record per-token a_t, b_t, k_t of all 768 heads on the 24 p76 DeepScaleR traces (gs15 E-0128 p76/c24_traces.json;
fp32 state, W4, K3). 2. L_h per head (mean over traces and start positions t sampled every 256 tokens; also L_h by start
position band 0-2K / 2-8K). Compare with the gate-only memory length of p29 (exp(A_log), dt_bias) - Spearman.
3. Validation: Spearman of C(h, 2) with p76's measured long-trace 2-bit JSD (layers 0-5, 192 heads), next to J_short alone
and to p77's long-trace gradient if ready. 4. Head DP at 4.45 / 5.78 bits/value from C (widths 2,3,4,6,8 from J_short x L_h);
whole-plan long-trace JSD (p76 harness) vs H7 / DB7 / HG7; if it orders at least as well as p77's plan, the held-out
accuracy (mathheld76, K3, seeds 6-9) joins p77's chain on the same items.
Write results/probes/p78.md (Korean) + report.md p78 section; answer first. Commit.
