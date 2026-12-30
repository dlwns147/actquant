```
VERDICT: GO — no published work measures damage under a buffered state write rule, or ranks cuts to recurrent-state and attention-cache precision by damage per byte freed at runtime. Size unknown: the first measurement is ours (arm X) against G, N and S at an equal cap.

Closest works (full text opened, except where marked)
- GGA+PW, arXiv 2610.39931 (2026-10): https://arxiv.org/html/2610.39931v1
  Shares the write queue and a gradient-weighted per-head cost solved by DP.
  Differs on the damage step: Eq. 8 costs per-step rounding on reference snapshots, "The old state is updated and quantized at every step" (§4.3.2). It has no queue term.
  Differs on scope: KV is excluded ("weights, full-attention KV caches… excluded", App. B.5). Allocation is offline ("used only for offline calibration", §4.2.3).
  Table 1, 4B @44: 69.83 vs 63.67 (STEP+PW). Only the HTML opened, and only its first 100k characters were read; the PDF would not open.
- PM-KVQ, arXiv 2505.18610 (2025-05, ICLR 2026): https://arxiv.org/html/2505.18610v1
  Shares the "when memory fills, cut" step: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy" (§3.1).
  Shares the gradient-weighted cost s_{i,b} with a 0/1 integer program (Eqs. 5–8).
  Differs: it covers KV only, whole blocks, with no state and no write rule. Table 2: AIME24 40.00 vs 32.08 for KIVI.
- Joint KV-cache and state quantization, arXiv 2611.38968 (2026-11): https://arxiv.org/html/2611.38968v1
  Shares one budget over state and KV.
  Differs: widths are uniform ("We leave a mixed-precision scheme to future work", §7.2). The split is read off a measured grid (§4.5), with no buffering and no runtime change. It claims the two memories "can be allocated almost independently" (§7.1), which is a result our plan must test against.
- LeapQuant, arXiv 2609.38166 (2026-09): https://arxiv.org/html/2609.38166
  Shares buffered writes, rounded "only once per 16-token window" (Fig. 3). Its error recursion is Eq. 9 and is qualitative only.
  Differs: no allocation, no KV, no runtime change ("cap the number of concurrent requests", App. D).
- DAMP, arXiv 2608.27513 (2026-08): static per-channel state precision, no buffering, KV not allocated (§5.1).

Ids from the files
- 2610.39931: part (damage step)
- 2505.18610 / PM-KVQ arm: part (no state)
- 2611.38968: part (uniform widths)
- 2609.38166: part (no allocation)
- 2610.29545 PACE: part (buffer, no allocation)
- 2609.38169 STEPQuant: part (per-step error propagation only)
- 2610.15709: part (write-only criterion)
- 2610.15139: part (per layer, teacher-forced)
- 2611.01864: part (error accounting, no allocation)
- 2612.12939: part (GGA calibration window)
- 2612.28739: part (head rank, state only)
- 2611.07552: part (state ranks, no KV)
- 2609.02029: part (per-head KV, state native)
- 2502.04420: part (KV only)
- 2610.19605: part (keys only)
- 2603.08727: part (demote under a cap, KV only)
- 2612.18060: part (KV only)
- 2611.29497: part (KV actions)
- 2609.07966: part (chosen at admission)
- 2611.35589: part (weights)
- 2611.12127, 2612.29580, 2604.12374, 2606.15007, 2510.10964, carrykernel, 2607.16892, Q-Mamba: different (cost step)
- All other ids: different (no allocation step)

Is the need real?
Yes. Serving hybrids at a hard cap means deciding where bits come off. Today people use a static GGA table for the state with KV fixed, or PM-KVQ for KV with the state left at BF16, or uniform widths as in 2611.38968.

Strongest method to compare with
GGA+PW with DP over the bytes left beside the KV (arm G), plus PM-KVQ shrinking (arm N).

Settings
- PM-KVQ steps 16>8>4>2 in the paper; ours 4>3>2 (inherited, from you). Its gain of up to 8 points was measured at 2 bits.
- Write queue: GGA uses m=8 (inherited). LeapQuant uses p=16 with a BF16 buffer; 16 vs 1 lowers state error 100× (Fig. 3).
- GGA keeps 32 FP16 pivot heads (App. B.1); our menu has none.
- 2611.38968 shows error feedback matters: 4-bit state .045→.345 on GSM8K. Ours leaves it out (inherited).
- PM-KVQ calibrates long keys with positional interpolation; ours does not.
- No published work sets the others (items, cap, exact window, signs, metric) otherwise.

Seen only in a listing: DASC (2608.30386), Run Exact Rest Compressed (2612.07603), the hybridquant repo.
```

Sources:
- https://arxiv.org/html/2610.39931v1
- https://arxiv.org/html/2505.18610v1
- https://arxiv.org/html/2611.38968v1
- https://arxiv.org/html/2609.38166
- https://arxiv.org/html/2608.27513
- https://github.com/skytinstone/hybridquant
- https://arxiv.org/pdf/2608.30386
- https://arxiv.org/pdf/2612.07603
