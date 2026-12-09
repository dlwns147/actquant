# K1 gate review: should protecting upstream GDN q/k weights beat spending the same bytes on stored attention K?

**Verdict: PARK, class moderate.** The question is real and not a parent's subset. But the main test probably cannot decide on the units proposed, and one design choice sets the answer.

## Nearest published results
- **arXiv:2612.01267 (abstract, fetched).** It says upstream recurrent layers "carry context via local shifts and recurrent state transport to assemble target keys", and global attention then does the matching and copying. So the part of K1 that says "the key is built upstream" is already published. What the paper does not test is whether quantizing those upstream projections damages the key, and whether that matters more than storage rounding at the same byte count. The K-only transplant is therefore close to a predicted result: rescue confirms the published account, and the surprising outcome would be no rescue.
- **arXiv:2611.38968 (abstract, fetched).** It says "retrieval is bounded by the KV cache and reasoning by the state," and that 4-bit KV costs at most 0.03 nats. That was measured with BF16 weights, so it says nothing about low-bit producers. K1 is right to treat the storage-first view only as an extension of this paper. But no paper claims that low-bit q/k projections form adequate keys, and the weight-quantization literature routinely treats q/k projections as sensitive. The rival is therefore close to a **strawman**. The stronger rival is a sensitivity-driven allocator that already spends bytes wherever the marginal loss is highest. The design partly covers this by locking the strongest published comparator.

## Nearest internal records
- **C-0148 / E-0056 (running, Transformer).** This is the same idea on Qwen3-8B: restore local W_q/W_k or restore head-matched K cache at matched bytes, scored on copy divergences. K1 adds a new term: the producer is an upstream recurrent layer, and the effect must pass through prefill K into another layer, tested by the transplant. C-0148 did not test that, so this is **not a MERGE**. K1 should still wait for E-0056's sign before its prior is set.
- **G-0167.** Byte-matched key-subspace restores recovered at most 26% (upper 95% bound) of first-divergence events. This weakly favours the producer side over storage.
- **G-0164 and the parked C-0145.** E-0047 found 6/200 wrong records at 4-bit state, only 5 in excess of FP. The graveyard entry was closed with a revive condition of ≥10% excess wrong-record rate in some regime. K1's units come from this same regime, which the project has already judged too thin.
- **E-0057 (ready).** It measures the wrong-record rate under state writeback at 32K. That is the feasibility fact for the state axis, not for this low-bit weight + K base at 4K.

## Strongest case against
1. **The frozen exchange rate sets the answer.** Shared weight bytes are paid once; K-cache bytes grow with slots × context.
   - Rough estimate (my assumptions: about 24 GDN layers, about 4K q+k rows each, at 2560 hidden): raising all GDN q/k rows by 4 bits costs on the order of 100+ MB.
   - Raising stored K by 2 bits in the roughly 8 full-attention layers costs on the order of 10 MB per 4K request.
   - At one slot, the producer arm can upgrade only a few percent of rows, so Δ ≈ 0 and the interval spans zero. At many slots or long context the producer arm becomes relatively cheap.
   - So the sign of Δ at one frozen batch and 4K context is a **knob**, not a finding. The deployment answer is a crossover curve in slots × length.
2. **Eligible units are unproven.** At 1,024 items the claimed half-width of 1.9 points assumes 10% discordance. The only measured rates are 3–5% whole-wrong records (E-0047), from a regime closed as too thin (G-0164). Querying straight after prefill at 4K is the easiest setting there is. The shared-anchor distractor is meant to raise failures, but nothing shows it does. The transplant arm also needs enough recipient failures to rescue.
3. **The mechanism half is largely published** (2612.01267). Winning both arms adds the quantization consequence, not a new account.

## If it wins / if it loses
- **Win (my wording of the contribution):** "In GDN hybrids, quantized retrieval fails mainly because upstream recurrent projections mis-assemble attention keys, not because stored K is rounded, so the K-cache precision recipes carried over from Transformers spend bytes in the wrong place." A main-venue reviewer would rate that moderate, provided it holds across exchange rates.
- **Lose:** it confirms the storage-first view that HybridQuant and 2611.38968 already imply, which is not much news.

## What must be settled before testing
These need data from the 2B development set:
- The whole-record failure rate and the discordance between the two arms of the frozen base on shared-anchor 4K dictionaries. The test needs at least about 10% discordance and a recipient failure pool large enough for transplant rescue to be estimated.
- A re-statement of the allocation estimand as Δ over at least two slot × length exchange rates, or as the crossover point, instead of one frozen batch size.

```gate
gate:
- {id: "K1", verdict: PARK, class: moderate, pattern: "strawman-rival", parent: "", nearest: "arXiv:2612.01267 (abstract: upstream recurrent layers assemble target keys); arXiv:2611.38968 (abstract: retrieval bounded by KV cache, BF16 weights); C-0148/E-0056 (running, Transformer W_q/W_k vs K cache); G-0167; G-0164; C-0145 (parked); E-0047; E-0057", reason: "Not a MERGE: the upstream recurrent producer and the K-only transplant are terms C-0148 did not test. But the key-assembly mechanism is already in 2612.01267. The storage-first rival is not a published position (2611.38968 used BF16 weights). The intact Δ depends on the frozen slots x context exchange rate (shared weight bytes vs per-request K bytes; at one 4K slot only a few percent of q/k rows can be upgraded, so Δ≈0 by construction). The needed ≥10% discordance is unsupported: E-0047 measured 3-5% whole-wrong records, and G-0164 closed that regime as too thin. Missing facts: discordance and recipient failure rate of the frozen base on 2B shared-anchor dictionaries, and Δ re-stated over at least two exchange rates or as a crossover.", contribution: "In GDN hybrids, quantized retrieval fails mainly because upstream recurrent projections mis-assemble attention keys, not because stored K is rounded, so Transformer-derived K-cache precision recipes spend bytes in the wrong place."}
```
