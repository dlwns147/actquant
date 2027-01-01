# Codex: GO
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

# Claude: GO
```
VERDICT: GO — nobody has measured what GGA+PW (2610.39931) loses by re-coding each of its 8 queued write factors to FP8 at every step, or what changes if the state's width falls as the text grows. Size unknown: this is the first measurement.

Closest works (full text opened unless marked)
- GGA+PW, https://arxiv.org/html/2610.39931 (2026-10). Shares: the queue of the last 8 writes, and folding the oldest write into the state when it leaves. App. B.4: "existing left factors are re-encoded and their scales updated" at each step (Eq. 24). App. B.5: "the window length and the bit width of every head are frozen." §6 lists queue precision as not ablated. Differs at "coded once", "exact 8x8 table" and "width falls with length".
- PACE, https://arxiv.org/html/2610.29545 (2026-10). Shares: keys and values are stored once (8-bit uniform; 4-bit keys / bf16 values mixed, §5.1) and the state is rounded only at a flush, "advanced once per flush" (§3.1). Differs: it buffers a block and flushes every dP tokens rather than keeping a sliding queue. It does not say how erase is applied at the flush, and widths are fixed. Table 3, Qwen3.5-4B INT4: dP=1 gives 76.7, dP=8 gives 84.1, dP=32 gives 86.0.
- LeapQuant, https://arxiv.org/html/2609.38166 (2026-09). Buffers (α, k, u) in BF16 and quantizes the state "only at ℓ = p" (p=16, §3.2). The erase is folded into u, with no p x p table. Widths fixed at 4, 6 or 8.
- DeltaNet WY/UT form, https://arxiv.org/html/2406.06484 (2024-06), §3.2 Eqs. 6–11: P = I − Σ w kᵀ and T = (I + tril(diag(β)KKᵀ))⁻¹diag(β). This is the exact small table of factors. It comes from chunked training and has no quantization.

Ids from the files
- 2610.39931 part (re-coded queue, frozen widths)
- 2610.29545 part (coded once, block flush)
- 2609.38166 part (BF16 buffer, fixed p)
- 2505.18610 part (falling widths, KV only)
- 2611.38968 different (uniform widths, grid)
- 2610.15709 different (rounding rule)
- 2609.38169 different (no queue)
- 2608.27513 different (static)
- 2612.29580 different (16-bit rounding)
- 2611.12127 different (same as 2612.29580)

Is the need real: yes. Serving a hybrid under a memory cap is real, and today people use GGA+PW, PACE or DAMP at fixed widths. PM-KVQ lowers KV widths as the text grows, but not the state's.

Strongest comparison: GGA+PW, and PACE with dP=8 at equal bytes. Warning: PACE shows that rounding the state less often gains +7.4 points at INT4. Your sliding queue rounds the state at every step once it is full, so it may lose to a block flush even if coding once helps.

Settings
- Queue length 8 (inherited from GGA+PW): PACE shows the period matters (dP 8 to 32: +1.9 points at INT4, Qwen3.5-4B).
- Queue precision FP8: PACE uses 8-bit keys and values, or 4-bit keys with bf16 values; no effect size is given per precision.
- PM-KVQ widths, exact window (first token exact) and no error feedback (2611.38968: 4-bit state .045 → .345): already marked in the file.
- The rest (sampling, cap, items, metric): no published work sets them otherwise.

Seen only in a search listing, not opened: STEPQuant (checked only through its note in near.md), Gated DeltaNet 2412.06464, Flash-GDN2 2612.14177.
Partly read: GGA+PW (first 100k characters) and DeltaNet (first 100k characters).
Not found: how PACE applies the erase at a flush.

Sources: https://arxiv.org/html/2610.39931 https://arxiv.org/html/2610.29545 https://arxiv.org/html/2609.38166 https://arxiv.org/html/2406.06484 https://arxiv.org/pdf/2609.38169 https://arxiv.org/pdf/2412.06464v3 https://arxiv.org/pdf/2612.14177
```

