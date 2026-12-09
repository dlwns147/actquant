## K1: "Does quantization damage a retrieval key before it reaches the KV cache?"

**Verdict: REJECT. Class: incremental.** I found no internal or published result that kills the question outright. It fails because it revives a graveyard line without meeting that line's revival condition, and because the internal record shows the effect is too small for the test to reach a decision.

**Nearest published result.** I checked the cited papers.
- **arXiv:2612.01267, abstract:** "upstream RNNs carry context via local shifts and recurrent state transport to assemble target keys, while global attention handles matching and copying." It also extends a Ruiz-scaled state codec to centred K/V. The paper already supplies the producer→key mechanism, so K1 adds no new mechanism.
- **arXiv:2611.38968, abstract:** "retrieval is bounded by the KV cache and reasoning by the state," and 4-bit KV costs at most 0.03 nats. This predicts that storage precision decides retrieval. The 16K needle numbers and the full-precision-prefill detail in K1's source come from the paper body, which I could not see in the abstract, so I have not verified them.

**Nearest internal record.**
- **C-0145 (parked):** wrong records caused by quantizing the Address chain (the upstream GDN layers that form keys) versus matched-NLL quantization of other GDN layers. This is the same key-formation question.
- **G-0164 (graveyard):** in E-0047, 6 of 200 lookups gave wrong records at 4-bit state, 5 of them beyond FP. The Address arm was at **0.005 against 0.010 for the control**: quantizing the key-forming chain gave fewer wrong records, not more. Its condition for revival is "≥ 10% excess wrong-record rate in some state-bit / length / record-count regime."
- K1 cites rates of 5.0% (2-bit KV) and 3.0% (4-bit state writeback) from the same E-0047 data. That is below the 10% bar, and K1 brings no new data that meets it. CHARTER §2b lists "repeats of graveyard items without a met revive_if" as weak for this project.

**What K1 adds, and why it does not rescue the question.**
1. **Packed state between prefill chunks (STEPQuant-style).** This is a deployment schedule, not a new mechanism. K1's own first pass admits that one-shot state-precision changes cannot test it. That leaves weight precision as the only producer lever under both schedules, which is C-0145's Address-chain arm with weights in place of state. Pattern: **split**.
2. **Crossover with length.** At batch one, the producer upgrade costs a fixed number of bytes while the KV upgrade grows with context. Matched resident bytes therefore force the comparison to shift toward the producer side as context grows, whatever happens to keys. In Qwen3.5-4B only a few layers are full attention, so a 2→4-bit KV upgrade at 4K buys only tens of MB, a small slice of GDN projection weights. The "sign reversal" mostly tracks which weight slice fits the byte budget, not key construction. Pattern: **wording-only**: the key-formation story predicts nothing beyond byte accounting except through the transplant diagnostic, and that diagnostic does not enter the estimand.

**The test cannot decide (settled from the records, so no PARK).**
- The producer side can recover at most the excess wrong-record rate. E-0047 puts that at about 0.5–3 points, and the Address arm's excess was 0.
- K1's own planning half-width is 3.1 points at 10% paired discordance and 4.4 at 20%.
- C > 0 needs both simultaneous lower bounds above zero, which requires effects well above about 3 points in opposite directions at 4K and 16K. The records rule this out.
- In the expected case the intervals span zero, and K1's own rules then leave the allocation decision unresolved.
- The verdict cells also need about 21M prefill tokens. The run fits the 64 GPU-hour cap only if the packed path reaches roughly 91–122 tokens/s, which K1 itself says must be timed first. At 100 tokens/s it comes to about 74 GPU-hours and needs PI escalation.

**If it won:** "in hybrids, protecting key-forming upstream weights beats extra KV precision at long context under chunked prefill." That depends on the schedule and repeats 2612.01267's mechanism, so it would be read as incremental. **If it lost:** nothing changes, because the 2611.38968 account already predicts that outcome.

The underlying question (does T-4 account (b), "KV dominates retrieval," fail at long context?) is still live under T-4. It needs a regime where the excess wrong-record rate reaches the G-0164 bar before any allocation trial.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "split", parent: "C-0145 / G-0164", nearest: "arXiv:2612.01267 (upstream RNNs assemble target keys; Ruiz state->KV codec); arXiv:2611.38968 (retrieval bounded by KV); C-0145 parked; G-0164 (E-0047 address arm 0.005 vs control 0.010, revive_if >=10% excess wrong-record rate unmet); E-0047", reason: "Producer-side key-damage mechanism is C-0145's Address-chain question, graveyarded in G-0164 with an unmet revive_if (cited rates 3-5%, address arm below control). The new parts (chunk-boundary writeback, length crossover) are a deployment schedule plus byte accounting: at batch one a fixed-cost producer upgrade versus a KV cost that grows with length moves toward the producer at long context whatever happens to keys, so the key story adds no prediction to the estimand. Settled by derivation: recoverable producer effect <= ~0.5-3 pp versus the design's own 3.1-4.4 pp simultaneous half-width, so C>0 cannot be shown and the expected result is 'unresolved'; the run also needs ~91-122 tok/s on the packed path to stay inside 64 GPU-h.", contribution: "If it won: under chunked prefill with packed state, protecting the upstream weights that form keys beats extra KV precision at long context in hybrids. This depends on the schedule and repeats 2612.01267's mechanism, so it is incremental; a loss confirms 2611.38968 and changes nothing."}
```
