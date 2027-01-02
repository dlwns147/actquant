```
VERDICT: GO — nobody has measured whether choosing, head by head, between "fold one write per token" (GGA+PW) and "flush once per 9 tokens" (PACE/LeapQuant) beats using one rule for every head at the same bytes. Size unknown, so that is the first measurement. PACE's own bound predicts that flushing never does worse on any head. Run flush-all vs fold-all vs per-head on the same 8-slot queue first. If flush-all wins everywhere, the per-head choice has nothing to win.

Closest works (full text opened):
- PACE, arxiv.org/html/2610.29545 (2026-10). §3.2: "E_h = e_h/(1−a_h^(2dP)) … A longer period lowers E_h, because more decay separates two roundings." Table 3, 4B INT4: dP=1 76.7 at 4.60 b, dP=8 84.1 at 5.28 b, dP=32 86.0 at 7.64 b. Buffer bytes are counted. Shares: the flush rule, the 8-token period and a per-head decay score. Differs: one dP for all heads. The score sets widths "once per checkpoint", and widths are fixed.
- LeapQuant, arxiv.org/html/2609.38166 (2026-09). §4.1: "we use a window of p=16 tokens" for all. Table 2: INT8 per-step 7.1 vs per-window 82.4 AIME. Table 3: p=8 87.1, p=16 87.9. Differs: uniform p, no per-head rule, fixed width.
- GGA+PW, arxiv.org/html/2610.39931 (2026-10). App. B.4: "existing left factors are re-encoded and their scales updated" every step. App. B.5: "both the window length and the bit width of every head are frozen." This is the fold rule, used for every head. It has no comparison with a flush rule at equal bytes. I read only the first 100k of 121k characters.
- 2609.30950 (HTML). Abstract: "With less frequent write-backs, gains diminish and depend on the model and budget." One interval C for all heads. Widths are updated per head at each write-back from decay.

Ids:
- 2610.29545: part. It decides the per-head score; the per-head rule choice is missing.
- 2609.38166: part. Uniform period.
- 2610.39931: part. Fold rule for every head.
- 2609.30950: part. Uniform C; widths change with decay.
- 2610.15709: part. Buffer merged every m steps, uniform.
- 2610.13778 ReplaySSM: part. Flush every 16 tokens, uniform. Notes only.
- 2612.29580: different. The stall, at bf16.
- 2611.38968: different. Uniform widths.
- 2608.27513, 2609.38169, 2610.15139: different. Static allocation, or scale feedback.
- 2612.02307: seen only in a listing.

Is the need real: yes. Anyone storing a low-bit GDN state chooses one schedule today: per-step with a queue (GGA+PW) or periodic (PACE dP=8, LeapQuant p=16). No one opened mixes the two.

Baseline to beat: PACE-style flush on every head, with the same FP8 queue, GGA widths and the same falling width schedule, at equal packed bytes. Also fold-all (arm G).

Settings that published work sets otherwise:
- Queue/period 8: LeapQuant's best is p=16 (87.9 vs 87.1 at 8, Table 3). PACE's default is dP=8, and dP=32 gives +1.9 avg.
- Fold re-encode every token: PACE dP=1 vs 8 is −7.4 avg at 4B (Table 3). That comparison is at unequal bytes, so it is inherited.
- Widths fixed in all three papers vs our falling widths: untested anywhere.
- Exact window 128: PM-KVQ also keeps the first 128 tokens (inherited).
- Others (weights W4, KIVI code, sampling, metric): no published work sets them otherwise.

Seen only in listings: 2612.02307, 2612.14177. 2609.30950's PDF would not parse; I used the HTML.
```

Sources:
- [PACE 2610.29545](https://arxiv.org/html/2610.29545)
- [LeapQuant 2609.38166](https://arxiv.org/html/2609.38166)
- [GGA+PW 2610.39931](https://arxiv.org/html/2610.39931)
- [Low-Bit Recurrent States 2609.30950](https://arxiv.org/html/2609.30950)
- [Preserving Updates 2610.15709](https://arxiv.org/html/2610.15709)
- [DAMP 2608.27513](https://arxiv.org/pdf/2608.27513)
- [Joint KV/State 2611.38968](https://arxiv.org/pdf/2611.38968)
