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
