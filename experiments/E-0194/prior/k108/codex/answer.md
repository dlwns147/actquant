```text
VERDICT: GO — Whether coding each write once improves correctly completed answers enough to justify the extra factor table under the same peak memory cap remains unmeasured, size unknown.

The proposed steps
1. As KV storage grows, reduce historical state precision.
2. Encode each incoming pure write once as an FP8 pair.
3. Carry subsequent decay and erase operations in an 8 × 8 coefficient matrix, leaving stored vectors unchanged.
4. Read the combined state, then merge the oldest write and round history.

Closest published work

GGA+PW, October 2026, https://arxiv.org/pdf/2610.39931
Appendix B.4, Eq. 24: “After propagation at each step, existing left factors are re-encoded and their scales updated”. It already implements steps 2 and 4 with eight writes. Step 3 differs. Appendix B.3 freezes widths.

Gated DeltaNet, December 2024, https://arxiv.org/pdf/2412.06464
§3.3: “By UT transform, we have the matrix form”. The following inverse triangular matrix combines decay and key interactions. This supplies the algebra behind step 3 for chunkwise training. It does not demonstrate rolling eviction with immutable quantized vectors.

LeapQuant, September 2026, https://arxiv.org/pdf/2609.38166
§3, after Eq. 3: “buffer the p tuples (αi, ki, ui) in higher precision.” It buffers state-dependent corrections and rounds at whole-window boundaries, typically every 16 tokens.

Joint KV/state quantization, November 2026, https://arxiv.org/pdf/2611.38968
§4.5: “measuring L on a grid of (bkv,bs) pairs”. It chooses a joint operating point at a given length. It does not progressively change the live state.

PM-KVQ, May 2025, https://arxiv.org/pdf/2505.18610
§3.1: “gradually shrinking the bit-width of the KV Cache”. Step 1 applies that principle to recurrent history.

Local candidates (* indicates listing or project notes only)
2610.39931 | part | Re-encodes propagated vectors.
2412.06464 | part | Triangular propagation within chunks.
2609.38166 | part | Flushes entire buffer.
2610.29545 | part | Periodic state rounding.
2610.15709 | part | Periodic low-rank bypass merge.
2611.38968 | part | Fixed joint allocation.
2505.18610 | part | Progressive KV precision.
2609.38169* | part | Propagation-aware allocation.
2608.27513* | part | Decay-based precision allocation.
2609.30950* | part | Propagation-weighted state allocation.
2610.13778* | part | Replay buffered inputs.
2612.14411* | part | Deferred state materialization for branches.
2611.36893* | part | Encodes state changes.
2612.28739* | different | Adapts low-rank basis.
2612.07603* | different | Compresses inactive states.
2608.30386* | different | Compresses checkpoints.
2611.07552* | different | Fixed state projection.
2612.02307* | different | Shared value basis.
2611.14246* | different | Online SVD.
2605.22791v2* | different | Changes learned erase gates.
2612.04321* | different | Deletes selected records.
2603.08727* | part | Budget-constrained KV management.
2612.18060* | part | Runtime KV downshifting.
2612.14202* | part | Runtime KV precision policies.
2402.02750* | part | Recent high-precision KV window.
2611.40077 | different | Changes forgetting rate.
2611.01864* | different | Changes rounding and scaling.
2609.39185* | different | Dithers state rounding.

Need and decisive comparison

Hybrid-model operators already benefit from protecting recent writes. GGA+PW Table 7 reports 69.83% versus 67.23% for GGA alone at 5.784 versus 5.678 bits/value on 4B. That 2.60-point gain does not measure repeated FP8 rounding.

Compare published GGA+PW against immutable writes under identical fixed and falling widths. Charge 256 bytes/head for a dense FP32 table, 12.1% above the 2,112-byte queue. Verify exact propagation against unrounded replay, including whether quantized keys reproduce the intended erase.

Settings that matter
Weights and stopping — GGA+PW uses BF16 weights, 100K output and repetition stops. W4 transfer unknown.
Sampling, inherited — GGA+PW matches 1/20/.95. Engine unverified.
Correction, inherited — Clip .5 and lambda .05 remain unverified.
Forgetting — https://arxiv.org/pdf/2611.40077 Table 1, κ=2 cuts total tokens 3.1–21.7%.
PM-KVQ — Table 4, equivalent versus direct shrinking gives 38.33% versus 12.08%. Restore its optimizer and scaling.
Joint baseline — §6, KV4/S6 feedback raises GSM8K 10.0% to 55.5%, costing another 16 state bits/value.
Items, cap, KV coding, exact window and completion metric — Hold common, verify measured peak and fresh held-out outcomes.
```