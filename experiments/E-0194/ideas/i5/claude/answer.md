**Short answer.** With these units and these caps, I find no room left for a better score or search order. The bound below shows it. What can still help is lowering the bytes of the lowest setting, i.e. the codec at the floor.

## 1. Competing explanations

**(A) X's price ranks units wrongly.**
- For it: on unseen head sets, the price ranks lost right answers at Spearman .05, while replayed KL ranks them at .905 (step 235).
- Prediction: a better-ranked price would win.
- Against it: prices refitted from replays lost to X where X actually operates. They were −23 % and −15.9 % in summed KL at the .50 end state, and gained only +5.4 % at .60 (steps 236b, 240b, 243).
- X's state order is worth a lot: shuffling the state heads costs 22.8 to 36.8 points (steps 262, 269). Its KV order is worth little: shuffling within K and V costs only 1.6 / 2.6 on the counters task (step 273).
- So the mis-ranking is real for large damages that X never chooses, not at the cuts it makes.

**(B) No room is left at this level.**
- At .50, the point where everything is lowest is set by bytes alone. X and any other order end at the same token.
- Ceiling for any better order (step 257): use .80-cap quality, counted at the tight cap's reach. It gives +1.5 / +3.2 / −3.2 points at .50 and +1.0 / +1.5 / −1.2 at .60. No interval is above 0, and 400 paired texts resolve about ±5 points.
- More memory barely helps at .60: X at N16 scores 68.5 at .60, 70.0 at .70 and 67.2 at .80. On the counters task X at .60 equals nothing cut (70.6).
- This is the best-supported explanation.

**(C) The gains left inside the cap work by forgetting or by ending sooner.**
- Measured examples: XW +21 (but right answers among ended texts fall from 96.7 to 84.4, and the lost puzzles are broken key names, not wrong deductions); XF3/XG +8.8 / +14.8, but −1.0 at N16; raising heads at `</think>` +15.
- By the user's words of 12-29 15:1x these are not credited to allocation. Forgetting may enter only if it helps long-output tasks in general (15:2x).
- On the counters task, which needs old values and where ending is not the issue, the forgetting recipe costs −21.2 (step 268). So it fails that bar.
- What stays open: whether XG's gain from 3-bit writes from the first token (+14.8 over lowering the same heads later, XN) comes from a shock at the moment of the cut or from forgetting. A cut shock would hold on the counters task; forgetting would lose there. Running XG against XN on the counters task at .50 (100 texts, under 2 GPU-h) settles it. If XG ≤ XN there, it is forgetting and is dropped.

**The question to ask instead:** not "which unit next" but "what sets the bytes of the lowest setting". At .50 the wall stops 32 to 40 % of X's texts. Going from .50 to .60 recovers 9.2 / 8.1 / 5.1 points from texts that end beyond the wall.

## 2. What follows: price the floor itself

**Points per MB.** A step of 0.1 of the nothing-lowered memory is 5.43 / 8.98 / 16.08 MB at 4K / 8K / 16K. This comes from 14.6 MB state + 1.11 MB per 128 tokens × L + the 4.2 MB window. Dividing the gains above by these sizes gives about **1.69 / 0.90 / 0.32 points per MB** freed at the floor. That is a linear interpolation, the only sourced conversion I have.

**Lever 1: KV metadata at 2 bit (inside the limits).**
- The 2-bit codes take 8 layers × 4 heads × 2 (K, V) × 256 dims × 128 tokens × 2 bits = 0.524 MB per 128 tokens. The remaining 0.066 MB of the .59 is fp16 scale and zero: 32 KB for K (per channel) and 32 KB for V (per token).
- Method: add one more step to X's own queue, below 2-bit, for each KV unit: the same 2-bit codes, with an E4M3 scale and an 8-bit integer zero point. Integer zero points are used in GPTQ/AWQ; [MX formats](https://arxiv.org/abs/2310.10537) use 8-bit shared scales.
- The step is priced by X's unchanged price, damage per freed byte. The code width stays 2 bit, so no new score is introduced. It saves 32 KB per 128 tokens.
- That saving equals exactly the cost of holding 8 KV units at 3 bit instead of 2 (8 × 4,096 B). Eight or more units above 2 bit is where the excess recall errors on the counters task fall from 4.3 to 1.0 per 100 lines. So the queue can choose between more reach and keeping recall.
- Reach forecast at the .50 wall (about 29 / 59 / 119 blocks of 2-bit KV): 0.95 / 1.93 / 3.9 MB, about **+1.6 / +1.7 / +1.2 points**. This is before any quality loss, which is unknown and has to be measured first.

**Lever 2: state metadata at 2 bit.**
- 2,112 B of the 7,488 B per head is queue and scales, 1.62 MB in total. The queue (PW) must stay.
- The split between queue and scales is not in the records, so measure it before forecasting. If all of it were halved, the upper bound would be +1.4 / +0.7 / +0.3 points.

**Lever 3: the exact window, 4.2 MB at bf16.**
- Stored at fp8 it would free 2.1 MB, about +3.5 / +1.9 / +0.7 points.
- This touches the user's "at most 128 exact tokens" (12-28 01:15) and possibly 23:41 on token positions. It needs the user's yes; I am not recommending it.

**Cheapest test that can kill it:**
1. Ledger reach of the new floor at each cap: no GPU, exact arithmetic.
2. KL of the scale/zero step on 40 calibration texts, set against X's price of the last cut at the wall (under 1 GPU-h). Stop if its damage per byte is higher than every cut X makes before the wall.
3. N4 at .50, 400 texts, 2 seeds. Kill if the paired lower bound is ≤ 0. Lever 1 alone (+1.6) cannot be resolved at this size; levers 1 + 3 (forecast about +5) can.

## 3. Against the record

- **No score or search change recommended.** The step 257 ceiling and the counters result (.60 equal to nothing cut) stand against one. Ranking by replayed KL is still useful as a diagnostic, but it did not win at the operating points.
- **XF3/XW are not recommended.** The forgetting quotes stand against them, and XF3 fails at 16K. The counters test above is what remains testable.
- **Nearest work:** [MX](https://arxiv.org/pdf/2310.10537) and NVFP4-style 8-bit scales fix the metadata format statically. KIVI keeps the window exact. None of them puts the precision of the metadata into a joint state + KV queue under a fixed memory as the output grows. The 8-bit scale itself is published and serves only as a base.
- **Not claimed:** the lead over rivals comes from their poor use of memory (12-28 15:50).

Requirements:
- 12-29 23:41 (no token positions): units stay one state head / one KV head's K or V; the window lever is only put to the user as a question.
- 12-29 17:00 (better, measured against X): no score claimed; the floor step is tested against X with a kill bar.
- 12-29 15:1x / 15:2x (forgetting only if it holds on long-output tasks in general, weighed against its cost): XW/XF3 not credited; the counters test decides.
- 12-28 07:49 (text ends when everything is lowest and memory is full): the wall is the binding constraint; no going past it.
- G-97 12-19 (codec changes at equal bits, hardware-friendly): 2-bit codes kept; the scale is decoded with a single conversion instruction.
- 12-27 03:23 (KV widths 2/3/4): code widths unchanged; only the metadata format changes.
- 12-28 08:28 (PW in every arm): queue untouched.
- 12-28 21:44 / G-89 (no right/wrong labels in the score): X's price from calibration is reused unchanged.
- 12-28 01:15 (at most 128 exact tokens): the window precision is left to the user.
- 12-26 20:31 (a published method is a base, not the result): MX/int-zero formats are the base; the priced floor step is the extension.
