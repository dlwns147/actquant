**The strongest candidate is pricing the residual produced by the live recurrent codec.** E-0194 isolates a benefit on fixed texts. A contribution to joint dynamic allocation remains unproven.

### What the borrowed pieces leave unresolved

| Borrowed piece | Remaining loss in our setting |
|---|---|
| **GGA squared-gradient price and integer program** | **Measured.** Even with deployed residuals and equal window weights, answer slip is 14.3 versus 7.0 for HX1017. In the least-damage plan, 55 heads carry failures that appear at full residual size and disappear at half size. The optimizer minimizes the supplied price, which misses this damage. |
| **PM-KVQ gradient pricing and demotion when full** | **Measured mechanism, unproven trade.** On fixed text, KV damage tracks what is stored now, while recurrent errors carry forward. At the caps tried, spending KV savings on a wider state has yet to improve accuracy over KV-only. |
| **Downshift profiled demotion order** | **Unmeasured gap.** A fixed order cannot condition on the current recurrent state or its precision history. We have no matched result showing that changing this order improves accuracy. |
| **Static KV × state grid** | **Measured history effect.** After narrowing at 2K–6K tokens, state damage was 0.67× that of running narrow throughout, even 1K–2K tokens later. A grid indexed by current widths cannot represent that difference. Its value for scheduling remains unproven. |
| **Kitty / KVSink prefix protection** | **Measured baseline strength, unmeasured residual opportunity.** At 60 MB, protecting early blocks made static KV competitive with progressive demotion. Any further gain from choosing protection based on the recurrent state is conjectural. |
| **BDR compensated state writes** | **Measured residual loss.** With compensation held fixed, head placement still changes answer correctness, and the recorded accumulated-to-independent state damage ratio is 1.7. How much of that carryover BDR itself removes lacks a matched estimate here. |

### Candidate and cheapest falsifier

**Mathematical claim.** For candidate width \(b\), keep GGA’s price \(\sum_t\langle g_{h,t},e_{h,t}(b)\rangle^2\) and allocator, but take \(e_{h,t}(b)\) to be the actual compensated write residual on the codec’s own recurrent trajectory, since earlier quantized writes change the input to later writes.

The nearest verified base is **GGA Eq. 8, including GGA+PW**. Its calibration rounds reference snapshots, with FP32 historical state in the PW reference. The difference is the source of the residual. Step 129 held write locations, adjoints, and bytes fixed and reduced slip from 24.6 to 18.8, a 5.8-point drop [3.0, 8.9]. That establishes a fixed-text allocation effect. QBitDelta’s full text remains unchecked, so priority is open. [GGA](https://arxiv.org/abs/2610.39931) · [E-0194 log](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md)

**Use the E32–D32e pair already running in Step 132.** They share equal window weights, codec, compensation, state bytes, and KV schedule. Read paired natural-generation accuracy first and enforced-answer accuracy alongside it. A natural-accuracy confidence interval wholly at or below zero kills the claimed generation benefit for this candidate. An interval crossing zero leaves it open. A win would support the residual change, with joint acceptance still requiring a win over KV-only and prefix-protected static at equal measured peak memory. [Step 132 plan](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/plan.md:1012)