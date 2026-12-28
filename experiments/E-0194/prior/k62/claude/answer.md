```
VERDICT: GO. No published work makes the combined choice at the cap: state width per head, write-buffer length per head, and KV width, all priced by predicted damage per byte freed. Size unknown. The nearest measured sign is GGA+PW Table 7 (4B): @44+PW-S8 at 5.790 bit/value has higher macro-averages than @55 at 5.677. So, at similar bytes, buffer length against width matters. The first measurement is arm X vs arm G at the same cap.

Closest works (full text opened unless marked):
- GGA+PW, arxiv.org/abs/2610.39931 (2026-10). Shares per-head state widths from a gradient cost (Eq. 8, DP, §4.2.3) and an FP8 queue of m=8. Differs at the online step and on buffer length. App. B.5: "both the window length and the bit width of every head are frozen". §6 "mainly considers a fixed window configuration". KV is not in the budget (B.5).
- PM-KVQ, arxiv.org/abs/2505.18610 (2025-05). Shares a trigger at the cap. §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy". Differs: KV only, a fixed 16>8>4>2 order, no damage-per-byte term (only Eq. 7 as a constraint), and a fixed 128-token window (§4.1.2).
- Joint KV+state, arxiv.org/abs/2611.38968 (2026-11). Shares one budget split between KV and state (Eq. 14). Differs: two uniform widths, fixed in advance and read "off the Pareto frontier" (§4.5), no buffer-length choice. The EF buffer costs "16|S| bits per active request" (§4.3).
- LeapQuant, arxiv.org/abs/2609.38166 (2026-09). Shares a high-precision buffer of recent writes. Differs: p=16 is fixed "for all models and tasks" (§4.1). Table 3 varies p only as an ablation (saturates at 16) and never sets it against width at equal bytes.
- Gossamer, arxiv.org/abs/2611.29497 (2026-11). Shares picking an action when the cache is over the cap (Eq. 8: argmax over evict/merge/quantize utilities). Differs: KV tokens only, weighted scores with no per-byte normalisation, no state.
- Downshift, arxiv.org/abs/2612.18060 (2026-12). Online KV demotion ranked by "blocks freed", layer order "of an offline damage profile" (§3.4, §5.2). No recurrent state (§6).

Ids:
2610.39931 part (online step, buffer length) | 2505.18610 part (KV only, fixed order) | 2611.38968 part (static uniform) | 2609.38166 part (fixed p) | 2610.29545 part (fixed buffer; listing only) | 2611.29497 part (no per-byte, no state) | 2612.18060 part (KV only) | 2603.08727 ARKV part (KV actions under cap; listing only) | 2609.07966 MetaKV part (chosen once at admission) | 2611.07552 SPARE part (static per-head state rank) | 2612.28739 FastRebase different (rank, fixed buffer of 4) | 2612.12939 part (calibration length of the GGA cost; abstract only) | 2510.10964 part (evict vs quantize, dense models) | 2612.07603 StateTier different (live state stays fp32, §3.2) | 2611.35589 different (static weights) | 2612.29580, 2611.12127, 2610.11245 different.

Is the need real: yes. StateTier keeps the live state fp32; Downshift and PM-KVQ demote only KV when memory runs out. Hybrid serving today either fixes the state widths offline (GGA+PW) or does not compress the live state at all.

Strongest comparator: GGA+PW with its DP at the bytes left beside a uniform KV width (arm G). Also the 2611.38968 uniform pair on the same menu (arm S), plus PM-KVQ demotion at the cap (arm N).

Settings:
- Exact KV window 128 tokens: PM-KVQ keeps "the first and most recent 128 tokens in INT16" (§4.1.2). Our first-token departure is already noted. KIVI's residual sweep (32–128, GSM8K) is not monotone (64 worst; snippet only).
- PW m=8 fixed in every arm: inherited from GGA+PW. LeapQuant uses p=16 and reports accuracy rising up to 16 (Table 3). Because buffer length is the decision variable in X, a fixed m=8 in G is a fair source default, but one m=16 G row would close the rival-tuning gap.
- PM-KVQ order: paper 16>8>4>2, ours 4>3>2 (user, inherited).
- 2611.38968 EF left out: its buffer costs 16|S| bits a request (§4.3), which agrees with our exclusion.
- The rest (Hadamard KIVI codec, sampling, metric, cap ledger) were not checked against any source.

Not opened (listing or snippet only): PACE, ARKV, 2612.12939, the KIVI ablation. The first PDF fetches of GGA+PW, PM-KVQ, StateTier and Downshift failed; all four were read in their HTML versions.
```
