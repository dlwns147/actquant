**E-0070 passes audit with a HOLD verdict.** At 20–40 layer-0 half-lives, repairing historical attention KV saves more than the registered 0.002 nats/token on both 4B sources. PG-19 clears both thresholds for KV dominance. FreeLaw clears the reciprocal-carriage threshold, but its removal fraction is 0.682 with a 95% interval of [0.463, 0.803], spanning the required 0.500. The registered action is to advance the KV pricing term to a matched-cost method test.

I verified the full-run rows, matched all 16,560 document-window excess values to the output records, and recomputed all 96 source-specific stream means. The largest discrepancy with the aggregate was \(2.4\times10^{-9}\) nats/token. I recomputed the flag intervals exactly and inspected the reported paired-bootstrap intervals without rerunning the bootstrap. The [completed audit](/SSD/actquant_rloop/work/rloop/experiments/E-0070/calls/audit_1/audit_template.md) includes all 32 model, source, perturbation and window combinations, token examples, validity gates and publication comparisons.

```audit
pass: true
verdict: hold
interval: "WIN 0 [0,0]; KILL 0 [0,0]. 4B KV-removable NLL in nats/token: PG-19 0.005553 [0.004503,0.006644]; FreeLaw 0.004115 [0.002103,0.005645]."
full_run_verified: true
scope: "Teacher-forced Qwen3.5-4B after 1,024 layer-0 RTN4 state writebacks and FP state restoration. At 20–40 median half-lives, historical KV repair clears the pricing floor on both sources. Dominance is established on PG-19 and unresolved on FreeLaw. Both sources meet dominance at 5–10 half-lives."
published:
  - {ref: "Gramian four-bit allocation", published: "3.3–27.9× excess-NLL reduction", ours: null, diff: "undefined", status: "not comparable", note: "No Gramian allocation or corresponding baseline denominator."}
  - {ref: "PACE-4/8 vs DAMP INT4, 4B at 6.44 bits/value", published: "MATH-500 62.6 vs 58.2; RULER-32K 100 vs 100", ours: null, diff: "undefined", status: "not comparable", note: "No periodic buffer or matched benchmark evaluation."}
  - {ref: "GGA Table 7, GGA@4+PW-S8 vs STEP@4+PW-S8", published: "69.83% vs 63.67%", ours: null, diff: "undefined", status: "not comparable", note: "No gradient allocation, eight-write window or seven-task reasoning score."}
blocking: []
nonblocking:
  - {class: V, flip: "hold -> hold", bound: "FreeLaw removal 0.682 [0.463,0.803]; reciprocal carriage 0.525 [0.330,0.638].", finding: "The recorded phrase 'priceable but not dominant' overstates what FreeLaw establishes.", fix: "Record PRICE on both sources, DOMINANT-KV on PG-19 and MIXED (dominance unresolved) on FreeLaw."}
```