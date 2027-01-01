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
