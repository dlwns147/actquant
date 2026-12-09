# E-0067 — feasibility check for C-0153 (zero-byte Weyl dither vs buffered GDN state codecs, ~4-5 b)
kind: feasibility (PARK from the value gate; no win / kill predictions; not a result on C-0153)
source: scouts/261209-1315-hybrid-alloc-QkQ0 K2 (Codex PARK strong; Claude PARK moderate)
Where: gs15 GPUs 2, 3, 5, 6, 7 (released when this check ends)

## Question it prepares
C-0153: on Qwen3.5-4B at a ~4-5 b recurrent-state codec (GGA@44, arXiv:2610.39931), is most of the recent-write
buffer's (PW-S8) gain over RTN removal of sub-step rounding bias (zero-byte Weyl closes >= 70% of PW-S8 - RTN, and
PW+Weyl - Weyl is small, within an equivalence bound), or exact recent writes (recency: PW+Weyl - Weyl ~ PW - RTN,
concentrated early in decoding and in short-time-constant heads)?

## What this check measures (development data only: GSM8K TRAIN items; no test item is run)
1. Implement, from the papers, with every stored byte counted (scales, pivots, buffer, phase counter):
   GGA@44 state codec (arXiv:2610.39931 recipe) with rounding RTN and Weyl (E-0064's index-recomputed phase, no
   table); GGA@44 + PW-S8 (recent pure writes kept as FP8 vector pairs, propagated through the GDN transition,
   merged into low-bit history when they leave the window) with RTN and Weyl; PACE-4/8 (arXiv:2610.29545) as a second
   buffer comparator. Sanity: reproduce one published GGA@44 and GGA@44+PW-S8 number on its published endpoint
   (closest cheap one; within the published interval or explained), and unit tests (Weyl phase identity, buffer
   merge = exact sum when quantization is off).
2. The gaps under the protocol a verdict would use: Qwen3.5-4B, weights and KV BF16, only the GDN state quantized
   (conv state BF16), GSM8K train dev items (100), E-0064 sampler and token-level scorer, thinking caps 4,096 and
   8,192 (one 8K run, 4K read as truncation where valid) — final cap follows the protocol E-0066 fixes. Arms: fp,
   gga-rtn, gga-weyl, gga+pw-rtn, gga+pw-weyl, pace48. Report accuracy, cap rate, failure types, paired discordances
   for (gga+pw-rtn vs gga-rtn), (gga-weyl vs gga-rtn), (gga+pw-weyl vs gga-weyl), (fp vs gga-weyl).
3. Recency signature measurability (Claude gate): per item, the first decode position where each arm's greedy
   continuation diverges from fp (teacher-forced on fp's tokens: per-position KL to fp, binned by decode position),
   and per head the GDN decay time constant (from the gates) vs the per-head state error of each arm; say whether
   "PW's gain is early-decode / short-time-constant" is distinguishable from "uniform" at 300 items.
4. Throughput per arm on gs15, projected GPU-h for 300 test items x 6 arms at each cap.

## Decision after it
A prereg for C-0153 (primary estimand: the interaction (gga+pw-weyl - gga-weyl) with an equivalence bound; closure
C secondary; recency signature as the discriminator) is written only if (a) the dev paired gap gga+pw-rtn - gga-rtn
is >= 0.15 at some cap where fp caps on <= 25% of items, (b) fp - gga-weyl headroom is >= 3 paired SE projected to
300 items, (c) 300 x 6 arms fits <= 64 GPU-h. Otherwise C-0153 parks with the measured numbers.
