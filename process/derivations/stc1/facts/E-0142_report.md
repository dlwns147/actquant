# E-0142 report
Status: p1 done (2026-12-17). FF - QQ = +29.9 points [+22.6, +37.1] (clustered by MATH item); "estimate >= +5 and LB > 0" met -> stopped. The full contest (RQ / QE / QK / QZ) is a PI decision.

## p1: fp32 state vs carried 7 MB DB7 state on generations still open at 4,096 tokens
- 201 traces (P52DB7 seeds 6-7, 107 MATH items), K3 KV, cap 16,384, finalize87. Accuracy: QQ 35.3, FF 65.2, original 35.8. Cap hit: QQ 63.2, FF 31.8, original 61.7. FF-only correct 63, QQ-only 3.
- differs: GDN matrices at t0 and state precision after t0. same: first 4,096 tokens, K3 KV and conv state from the QQ path, W4, sampler, position-keyed RNG, cap.
- Gain sits in originally capped traces: +42.7 (n 124); 8k-16k +16.2 (n 37); 4k-8k +2.5 (n 40). Every level 2-5: +26 to +33.
- Observed: the carried state of GDN layer 22 (model layers.29; mostly head 16, 2-bit) is far larger than the fp32 rebuild at 4,096 tokens (max per-head norm ratio: median 3,824x, > 10x in 99.5 % of traces; median of that maximum in other layers 1.1-2.1x). Not tested as the cause.
- Limit: FF also removes all quantization after t0 (about 50 MB state), so the span does not separate accumulated error from later write-back error and does not show that a one-time rebuild recovers it.
- Setup check: replayed state = live carried state bitwise (1 item, solo); 64/64 next tokens equal the solo free run. NOT met against the original 480-row batch run (17 % of units match 64 tokens): tokens depend on batch composition (unmodified run131 solo also leaves the original at token 254). QQ accuracy matches original: -0.5 [-4.8, +3.8].
- Cost: about 1 GPU-h of 3 (gs15 GPUs 1, 7).

Details: results/probes/p1.md (Korean), results/{ana.json, units.json, transcripts.md}, code/{run142.py, hook142.py, run142.sh, units142.py, ana142.py}. Raw rows: /SSD/actquant_rloop/E-0142/out.
