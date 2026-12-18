status: ready

# E-0149 report (p1)
**Answer:** Step 1 found no reusable equal-byte mixed-width long-replay data (E-0128 has mixed per-layer plans but only <=2K positions, E-0126 8K, and state plans co-vary; E-0137/E-0108 are uniform-width, no distributions or K/V tensors). So step 2 ran: one 16,384-token non-benchmark document (Python `pydoc_data.topics` text), W4 AWQ, fp32 state, teacher-forced replay on the vLLM fake-quant path (E-0126 jsd126, unmodified).
- Mean JSD vs bf16 KV: uniform K3V3 **3.75e-3**, mixed (odd full-attention layers K4V2) **6.03e-3** nats. Difference mixed - uniform **+2.28e-3**, block bootstrap (16 blocks of 1,024) 95% CI **[+1.83e-3, +2.76e-3]**; all 16 blocks positive. Top-1 agreement 96.65% vs 94.99%; NLL of trace token 1.7072 vs 1.7015 (mixed slightly lower).
- Per-1K-block JSD (e-3), K3V3: 1.15 1.70 2.31 2.46 5.16 3.66 2.79 6.18 4.44 4.23 5.62 3.38 4.13 5.37 3.24 4.11; mixed: 1.81 2.75 3.77 4.63 6.51 7.08 5.05 10.34 7.18 8.26 8.55 5.48 6.32 7.44 5.25 6.03.
- Cost per document: process time 143 s (bf16 teacher) + 195 s + 191 s = about 529 s = 0.147 GPU-h; fixed setup about 22-27 s per path; engine loop 120.7 / 168.4 / 166.3 s (about 7.4 / 10.3 / 10.1 ms per token).
- Versus expectation: no number was predicted. On this document the K4V2 exchange is clearly worse than K3V3, but it is one document and one seed; document-to-document variance is unmeasured, so the CI covers only within-document block variation.
- Not delivered vs the request: per-layer K/V errors (no hook in the tool), top-20/top-p 0.95 post-sampler distributions (used top-128 + tail-bin JSD), measured arena bytes (equality shown by the ledger `plan_tok`, 6,656 B/token for both), packed-engine path (fake-quant replay path used; the packed engine supports per-layer {2,3,4} per E-0126 but was not run).
- Stop condition not triggered (mixed widths ran). Details/table: results/probes/p1.md (Korean).

## Calls
- 2026-12-18 · exec_p1 · step 1 table + step 2 pilot · results/, code/, report.md

## Cleanup
Scratch files in the session scratchpad; GPU 0 released.
