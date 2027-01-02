# Codex: GO
```text
VERDICT: GO — Whether encoding each waiting write only once improves correct, naturally completed answers under a fixed memory cap when head precision falls remains open. Size unknown. Measure this first.

The proposed steps
1. Round the historical recurrent matrix after every token.
2. Encode each new write once in FP8 and retain eight writes.
3. Account for subsequent state transitions without re-encoding waiting writes.
4. Merge only the oldest write before rounding the matrix.
5. Continue unchanged when a head loses bits during generation.

Closest published work

GGA+PW, October 2026
https://arxiv.org/html/2610.39931
Algorithm 1 implements steps 1, 2 and 4. Appendix B.4 says “existing left factors are re-encoded and their scales updated”. Appendix B.5 says “the window length and the bit width of every head are frozen.” These settle the differences at steps 3 and 5. Section 6 explicitly leaves queue precision insufficiently tested.

DeltaLog, August 2026
https://arxiv.org/html/2608.15533
Section 3.1, Eq. 5 stores update factors and their insertion-time decay, allowing subsequent decay without rewriting them. At merge, “the physical representation contains only the dense base.” It clears the entire log and skips intermediate matrix writes.

LeapQuant, September 2026
https://arxiv.org/html/2609.38166
Figure 2 says “the full state is quantized only once per window”. It preserves recent updates but changes steps 1 and 4.

PACE, October 2026
https://arxiv.org/html/2610.29545
Section 5.1 describes “holding the tokens generated since the last rounding in the decode buffer”. Table 3a raises INT4 accuracy from 76.7 to 84.1 at period eight, increasing resident bits from 4.60 to 5.28. It changes the rounding schedule.

ReplaySSM, October 2026
https://arxiv.org/html/2610.13778
Section 3 says a flush “writes the new checkpoint to HBM, and clears the buffer.” It retains inputs for replay but merges them together.

File IDs (* = local listing or notes only)

2610.39931 | part | Re-encodes waiting left factors and freezes widths.
2609.38166 | part | Quantizes at window boundaries.
2610.15709 | part | Low-rank bypass merges every m steps.
2610.29545 | part | Periodic matrix rounding.
2610.13778 | part | Flushes the whole input buffer.
2611.38968 | part | Joint precision grid and error feedback, no rolling write queue.
2609.38169* | part | Allocates recurrent precision without protected writes.
2609.30950* | part | Weights recurrent rounding errors without delayed writes.
2608.27513* | part | Decay-based mixed precision without a rolling queue.
2612.02307* | different | Adaptive residual uses a shared value basis.
2611.14246* | different | SVD compresses accumulated state.
2611.36893* | part | Compresses changes between checkpoints.
2612.14411* | part | Logs transitions for branching and replay.
2608.30310* | different | Replays a suffix for prefix caching.
2612.07603* | different | Compresses inactive states.
2505.18610* | part | Shrinks KV precision during generation.
2402.02750* | part | Protects recent KV entries.
2608.23599* | part | Freezes precision after KV window exit.
2612.22714* | part | Quantizes the oldest complete KV page.
2612.18060* | part | Changes KV precision under memory pressure.
https://veloxquant.dev/docs/algorithms/age-tiered* | different | Reassigns precision by age.
https://github.com/HallerPatrick/StateQuant | part | Implements published GGA+PW.
https://github.com/HallerPatrick/StateQuant/blob/main/docs/methods.md | part | Documents Algorithm 1 and FP8 queue storage.

Need and strongest comparison

Hybrid-model serving engineers already have StateQuant’s GGA+PW implementation. GGA+PW Table 1 reports Qwen3.5-4B macro accuracy rising from 50.92 to 69.83 with PW-S8. That measures adding the window. The incremental benefit of immutable writes remains unknown.

Compare published PW-S8 against immutable writes with identical transitions, widths and measured peak bytes, separately under fixed and falling widths. Charge any extra transition records. Report natural completion, correctness and latency. Since every proposed arm already uses PW, explicitly vary queue maintenance to isolate the contribution.

All five cited full texts opened.
```

# Claude: STOP
```
VERDICT: STOP
Every step of the method is already published. The one combination nobody has
published (a write queue that slides forward every token, with each queued write
coded once) still rounds the state matrix at every token. The opened papers
measure that per-token rounding as the largest avoidable loss. Their answer is
to keep the same once-coded buffer and flush it into the state every p tokens.

Closest works (opened through a page summariser, so quotes are as it extracted them)
- LeapQuant, arxiv.org/html/2609.38166 (2026-09), §3: "we keep the quantized
  boundary state S^0 fixed and buffer the p tuples (αi, ki, ui) in higher
  precision"; "the full state is never re-quantized within the window". In
  Table 2 (Qwen3.5-9B), INT8 rounding every token scores AIME 7.1; INT8 rounding
  once per window scores 82.4. Table 3 gives p=8: 87.1 and p=16: 87.9.
  Shared: each write is stored once as rank-one records and only scaled by the
  cumulative decay afterwards. Differs: it flushes in blocks and does not slide a
  window; its width is fixed.
- PACE, arxiv.org/html/2610.29545 (2026-10), Fig. 2: "At each flush, the packed
  state is dequantized, advanced over the tokens held in the decode buffer"; the
  buffer keeps keys and values at 8 bits. Table 3 (INT4, 4B): dP=1 76.7,
  dP=8 84.1 (+7.4). Differs: block flush, widths fixed "once per checkpoint".
- GGA+PW, arxiv.org/html/2610.39931 (2026-10), App. B.4: "existing left factors
  are re-encoded and their scales updated"; §4.3.2: "The old state is updated
  and quantized at every step." Shared: the queue of 8 that slides every token.
  Differs only at "coded once". §6: queue precision and window length were not
  ablated.

Ids from the files
2609.38166 part (coded-once buffer; differs at the fold schedule) | 2610.29545 part (same) |
2610.39931 part (same schedule; differs at re-encoding) | 2609.30950 part (per-head width
changes at write-back during decode) | 2610.15709 part (low-rank bypass merged every m steps;
notes only) | 2402.02750 KIVI part (exact recent window in KV, coded once when it leaves;
notes only) | 2611.38968 different (error feedback) | github carrykernel different (residual
feedback) | 2612.29580, 2611.12127, 2604.12374, 2606.15007, 2608.27513, 2610.15139,
2611.01864, 2609.39185, 2609.38169 different (rounding rule or allocation, not buffering) |
all KV-allocation ids in near.md (PM-KVQ, ARKV, ThinKV, Geodesia, RDKV, Downshift, LoopKV,
HeadWiseKV, etc.) different (no state buffer).

Is the need real: yes. It comes from serving GDN hybrids under a memory cap.
Today people keep an FP32 or BF16 state, or FP16 with stochastic rounding
(Nemotron). Research codecs use LeapQuant- or PACE-style periodic flushes.

Strongest comparison: a once-coded buffer of 8 writes flushed every 8 tokens
(PACE dP=8 / LeapQuant p=8) at the same bytes, against GGA+PW.
If you go on anyway, one cell of that comparison is the thing to run first.
Block flush has not been measured at 2–3 bits (PACE tested INT4, LeapQuant
INT8/BF16). Nobody has measured how much GGA+PW loses by re-encoding its queue
(size unknown).

Settings that published work sets otherwise
- State codec "FP8 queue of 8, slides every token": LeapQuant uses BF16, p=16,
  block flush (p=8 → 16: +0.8 AIME). PACE uses 8-bit, dP=8
  (+7.4 over per-token). Set by you, following GGA+PW.
- Exact KV window of 128: PM-KVQ also keeps the first 128 tokens at 16 bits
  (from the file notes). Inherited from your KIVICache.
- The others (W4 AWQ, sampling inherited from the model card, the cap by ledger,
  KIVI code, the metric): no opened paper sets them in a way that would flip
  the comparison.
Seen only in file notes, not opened: 2610.15709, 2402.02750, 2609.30950.
The last 21K characters of GGA+PW were not read.
```

