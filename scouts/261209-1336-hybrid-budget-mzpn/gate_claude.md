I recommend rejecting K1. Its experiment is close to decided before it runs, its rival is a strawman, and the score it would lead to mostly already exists in the gradient scores it says it would replace.

## K1: are early-layer errors in hybrids carried by stored caches and states, or by the current token's forward path?

**Nearest published results**
- **arXiv:2611.38968** (Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs). Its abstract says per-layer state sensitivity is "concentrated in the first layer" and does not follow the decay half-life. It also says retrieval is limited by the KV cache and reasoning by the state. It says nothing about depth amplification, so the rival the candidate attributes to it is the candidate's own reading.
- **arXiv:2604.15409** (The Illusion of Equivalence). This is about FP16 numerical drift between cached and cache-free decoding in Transformers, not about quantization damage spreading across layers. Its finding that "patching the entire residual stream fails to recover the cache-free trajectory" is a different phenomenon. It gives the stored-memory account only analogy-level support.

**Nearest internal records**
- E-0059: answer-Fisher rows in layers 0–3 recover failures. It used RTN, and CHARTER §2a flags it as RTN-specific until re-checked.
- E-0058: kill. The 11 of 19 key-producer rescue feeds C-0149, which is parked.
- E-0044 / E-0056: the weight-vs-cache ties, which were kill / hold.
- C-0149 (producer-weight restore vs K-cache upgrade) and C-0150 (spike-writer restore vs output-Fisher), both parked. They are the closest internal questions.

**The case against it**

1. **The lookup arm is settled by how attention works.** On an 8K lookup item, the record the model must retrieve lives only in the K/V entries and states written at the context positions.
   - In the clean-current-path arm, the few answer tokens still read memories written from the damaged stream. They cannot recover the record.
   - In the clean-stored-memory arm, the entire 8K-token context is clean. Only the answer-time forward pass at a few tokens is damaged.
   - So a stored rescue of at least 0.6 and a current-path rescue of at most 0.3 is close to guaranteed. This can be settled now without data, so PARK is not needed.
   - The "rival" predicts that a single query-token pass reading corrupted context will recover a retrieval answer. No one holds that view for retrieval.

2. **The two accounts are not exclusive.** A later layer's stored K/V or state at a context position is made by that token's own forward pass through layers 0 to L−1. So "depth amplification" is exactly how layer-0 error gets into stored memories. The test splits where the error is read (context positions vs the query position), not whether it is amplified or stored. "Explains the layer-0 null against decay theory" is not a new prediction either. Any effect from a layer with a 1.36-token half-life has to pass through the residual stream into later memories; the decay theory only described how long the state itself persists. This is the `wording-only` pattern.

3. **The GSM8K arm cannot cleanly separate the paths.** In long thinking traces, each generated token becomes stored memory for the next token. The current-path vs stored-memory split falls apart, and "termination before the cap" mixes both paths.

4. **The claim about what would change is overstated.** Gradient-based scores such as GGA and answer-Fisher already backpropagate through attention reads of cached positions and through the recurrence, so they include the stored-memory path. The candidate's real criticism of GGA is that it is teacher-forced on WikiText rather than measured on generated decoding. This test does not touch that. Whichever arm wins, the next step is the same: build a read-weighted memory-error score and compare it with GGA / answer-Fisher at matched bytes. The diagnostic does not choose between scores; only that direct comparison can. This is `cannot-fail` with respect to action.

5. **Damage source (b) is RTN W3.** CHARTER §2a moved hybrid weights to calibrated quantizers (AWQ+GPTQ, with Hadamard+GPTQ as the next comparator). Early-layer concentration under RTN may be an outlier effect that calibration removes, so the shared weight-plus-state mechanism may not exist under the stack the project actually uses.

**If it wins:** "In hybrids, early-layer quantization error harms retrieval through contaminated context memories rather than the query token's pass." A main-venue reviewer would call that expected from how attention works.

**If it loses:** keep Fisher / Jacobian scores, which is the status quo.

**What would be worth testing instead:** the score itself, proposed as a method. That is a read-weighted error score on the memories later layers store, measured on generated (not teacher-forced) traces. It should be tested against GGA and the strongest calibrated hybrid quantizer at matched resident bytes on fresh items. That comparison is a different question and would have to be submitted as a new candidate.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "strawman-rival", parent: "", nearest: "arXiv:2611.38968 (first-layer concentration, retrieval KV-bound); arXiv:2604.15409 (FP16 cache divergence, different phenomenon); E-0059 (RTN-specific), E-0058, C-0149, C-0150", reason: "On 8K lookup the record exists only in memories written at context positions, so clean stored memory must rescue and a clean query-token path cannot; the verdict follows from how attention works and the rival is a strawman. Stored-memory error at layer L is itself same-token depth propagation at context positions, so the two accounts are not exclusive. On GSM8K thinking, generated tokens become stored memory and the arms blur. Either outcome leads to the same next step (test a memory-error score vs GGA/Fisher), and gradient scores already include the cached-read path, so the claim that they must be replaced does not follow. The weight arm uses RTN, which the charter flags as non-standard for hybrids.", contribution: "Early-layer quantization error in hybrids harms retrieval through contaminated context K/V and state memories rather than the query-token forward path (expected from how attention works; incremental)."}
```
