# Codex: GO
```text
VERDICT: GO — Whether choosing the write rule per head beats the better uniform rule at equal stored bytes as widths fall remains open. Size unknown.

The proposed decision
1. Estimate each head’s memory half-life and the fraction of small updates lost at each prospective width.
2. Choose sliding or periodic writeback for each head using those estimates.
3. During generation, lower widths as memory fills. Keep eight FP8 write slots in either case. Merge the oldest write each token or flush every ninth token.
4. Count correct answers that finish naturally within both limits.

Closest published work

GGA+PW, October 2026
https://arxiv.org/html/2610.39931
Fig. 3 says “the oldest branch is merged into history before requantization”. Appendix B.5 says “both the window length and the bit width of every head are frozen.” Supplies the sliding rule.

PACE, October 2026
https://arxiv.org/html/2610.29545
§5.3 says “We hold the heads that retain rounding error longest at eight bits and the rest at four”. It chooses precision per head and uses a common rounding period. Appendix A, Table 3, Qwen3.5-4B INT4, shows 76.7 versus 84.1 average accuracy at periods one and eight, costing 4.60 versus 5.28 resident bits.

LeapQuant, September 2026
https://arxiv.org/html/2609.38166
Table 2, Qwen3.5-9B AIME, reports “INT8 per-step | 7.1” and “+ Per-window | 82.4”. Supplies periodic writeback with a BF16 buffer.

Preserving Updates, October 2026
https://arxiv.org/html/2610.15709
§3.1 says “Every m steps, LRB merges the bypass into the quantized state.” Appendix Table 8 trades retained rank against merge interval at equal peak storage. It preserves small residuals across merges.

Cannot Forget, Cannot Stop, December 2026
https://arxiv.org/html/2612.29580
Table 1 reports “Slowest 10%” removing 88% [77,99] of excess budget hits on Qwen3.5-9B. It protects those heads in FP32.

ID assessment († means file notes only)
2609.38166 | part | periodic writes
2610.29545 | part | persistence selects precision
2610.39931 | part | sliding writes
2610.15709 | part | thresholded periodic merges
2612.29580 | part | stall and decay identify vulnerable heads
2608.27513 | part | decay selects protected channels
2609.38169† | part | persistence selects head widths
2609.30950† | part | propagated error determines allocation
2609.39185† | part | dither preserves small writes
2611.01864† | part | stochastic rounding changes error accumulation
2610.15139† | part | controls scale feedback
NeurIPS2026-LCFM-173810† | part | same scale-feedback study
NeurIPS2026:173810† | part | same scale-feedback study
2611.12127† | part | rounding prolongs reasoning
2609.04490† | part | measures lost writes and uses feedback
2612.12939† | part | memory length guides pruning
2608.15533† | part | buffered updates and periodic flush
2610.13778† | part | periodic input replay
2611.38968 | part | joint static state and KV grid
2505.18610 | part | progressive KV precision
2612.18060† | part | workload-driven KV demotion
2609.33536† | part | shortage-driven KV demotion
2611.40077 | different | changes actual forgetting
2612.07603† | different | compresses resting states
2611.36893† | different | compresses checkpoints
2612.02307† | different | adaptive residual representation
2611.07552† | different | projects state
2609.33051† | different | approximates reads
2612.27978† | different | hardware scheduling

The need is real for operators serving long reasoning traces. First compare against both uniform schedules, GGA+PW-S8 and periodic nine-token merging, with identical width trajectories and measured peak bytes. Include a shuffled head assignment and a decay-only selector.

Settings that matter
Sampling inherited from br185 matches GGA §5, 1/20/.95. Engine behavior remains unverified.
Inherited clip .5 and lambda .05 lack a verified effect.
PACE disables thinking. Its 7.4-point gain cannot establish natural completion.
PM-KVQ §4 uses BF16 weights and protects the first token. The simplified port omits allocation and scaling.
https://arxiv.org/html/2505.18610
Joint quantization restores eight-bit GSM8K from .345 to .600 with feedback, omitted here.
https://arxiv.org/html/2611.38968
Doubling forgetting shortens MATH-500 thinking 11.7–18.6%, Table 3.
https://arxiv.org/html/2611.40077
Remaining item, cap, window, codec and stopping choices lack isolated effect estimates here.

Listing only: StateQuant and vLLM ReplaySSM documentation. All five closest full texts opened.
```

# Claude: GO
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

