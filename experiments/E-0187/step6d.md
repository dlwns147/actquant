# E-0187 step 6d: which part of the arriving error is it - old content re-rounded, or the increment kept badly? (plan for review, 2026-12-22)
Known: 6b, same text: later writes +1,422 [1,091, 1,743] tokens; error already stored does not lengthen. From ideas i4: CHURN (B) vs increment under-recorded (A); rival: read noise at decisions.
Against CHURN, from our own record (E-0184 09:17, emulator, nearest rounding, invalid as a copy of the codec): 85-88 % of elements keep their code at a write, and per-step nearest re-encoding is
nearly idempotent. In HX only the 2-bit heads carry quad dither (fresh phase each write); 3-bit and wider heads use nearest. So churn can only be large in the 2-bit heads unless the refitted scale moves.
## Split of one write (matrix O behind the 8-slot queue; Q = HX's own codec, same phase in both calls)
delta = -a beta k (k^T O) + (oldest queue item). e = Q(aO + delta) - (aO + delta) = e_con + e_inc, exactly:
e_con = Q(aO) - aO (nothing but decay happened); e_inc = [Q(aO + delta) - Q(aO)] - delta (what the codec does to the change).
## Stage M0: offline replay on the recorded kernel inputs (replay187.py; about 13 s per history; no generation)
New layouts, each with HX's queue, at every width: CON (O' = Q(aO) + delta), INC (O' = aO + Q(aO + delta) - Q(aO)), LAZY (codes held; decay goes into one scalar per head; only delta is rounded, stochastic,
unbiased; full re-encode when the scalar has halved or a code saturates), LAZYN (same, nearest: loses small increments), HOLDQ (LAZY's held grid, but every element re-encoded with quad: isolates the grid).
Outputs per head x width: read error against exact on the same inputs (rerr, all writes and writes >= 16), share of codes that change per write, share of elements with |delta| / spacing < 0.092,
re-encodes per 1,000 writes, share of writes where HX's fitted scale changes. Summary at HX1017's own widths, by width class, bootstrap over histories.
Rules (frozen): (1) LAZY / HX total read error at own widths: CI lo >= 1 -> this construction is dropped, whatever the cause. CI hi < 1 -> it may go to the engine, only after stage G. Else UNRESOLVED.
(2) If in the 2-bit heads CON's read error is < 1/3 of HX's and INC's >= 2/3, churn is not the main read error there. M0 alone does NOT confirm churn: read error and KL have not predicted length (Q9).
Scalar bytes (768 x 4 B) are charged; byte parity is required before any accuracy claim.
## Stage G: generation, step-6b harness (80 items x 3 seeds, HX text to the boundary, 8,192 more tokens)
Arms from the boundary, starting at HX's own state: ST and HX (existing rows), HXs (HX simulated by the hook: parity), CON, INC. All else as 6b; R and bootstrap as 6b.
Valid only if HXs - HX has CI inside +-470 (a third of 1,422). With D = HXs - ST:
- CHURN: CON - ST >= D/2 with CI lo > 0, and CON - INC CI lo > 0. -> write rule that leaves unchanged content alone.
- INCREMENT: INC - ST >= D/2 with CI lo > 0, and INC - CON CI lo > 0. -> the write must be kept better; LAZY is not the answer.
- BOTH if each is >= D/3 with CI lo > 0 and neither is larger by CI. Else UNRESOLVED. Kill of churn: CON - ST < D/3 and INC - ST >= 2D/3.
The parts need not add up (closed loop); no share is claimed from their sum.
## What follows
CHURN and LAZY alive -> engine LAZY at equal bytes, against HX, GGA+PW with 3 bit, and LeapQuant (2609.38166) shrunk to the budget. Otherwise the storage rule is dropped, and named so.
Nearest published: LeapQuant (whole state re-quantised every 16 tokens, recent writes buffered; bytes ~8 KiB per head do not fit 7 MB at 768 heads), LoReS 2611.01864 (SR on the full state each step),
2611.12127 (bf16, no split of stored / arriving / kind). Its loss and ours concern the same failure; the split is ours, the failure is not.
## Limits and cost
Zebra, one model, one plan. M0 ~0.3 GPU-h; G ~3 GPU-h if the hook runs near 6b speed (smoke on 1 item decides; profile first). Budget 40 -> 44.

## AMENDED after review v7 (frozen before any output; replaces CON / INC layouts, rule (2), the LAZY veto in rule (1), and stage G)
Why: on a unit grid aO = 0.49, delta = 0.02 gives e_con = -0.49, e_inc = +0.98: the parts can cancel, and closed-loop CON / INC arms are other codecs, not parts of HX.
M0: HX's trajectory is never altered. C <- A C + e_con, I <- A I + e_inc, P = the queue's own error; C + I + P must equal HX minus exact on identical inputs (relative residual <= 1e-3, else INVALID).
Report ||C'q||^2, ||I'q||^2, ||P'q||^2, all cross terms, and cancellation = 1 - ||(C+I)'q||^2 / (||C'q||^2 + ||I'q||^2); (a) each Q call fits its own grid, (b) both use the full write's grid.
Split is USABLE if the larger of C and I is the same in (a) and (b) and cancellation < 0.5 (total, own widths). Otherwise the churn / increment wording is dropped: the grid refit or the joint rounding is the object.
LAZY / LAZYN / HOLDQ read errors are reported beside HX, with re-encodes from saturation and from decay apart; no veto from read error alone.
Stage G (only if USABLE): HX updates normally in every arm; one accumulated part is subtracted from the read before normalisation, on that arm's own inputs, from the 6b boundary:
HXs (hook, nothing removed: parity, HXs - HX inside +-470), -C, -I, -(C+I) (queue error kept). Horizon, items, seeds, R, bootstrap as 6b. D = HXs - [-(C+I)].
- D CI lo <= 0: the matrix error is not the cause here; look at the queue. Else:
- CHURN: -C shortens by >= D/2 (CI lo > 0) and more than -I by CI. INCREMENT: the reverse. JOINT: neither alone reaches D/3, both together do. Else UNRESOLVED.
CHURN -> LAZY to the engine at equal bytes. INCREMENT -> how the write is kept. JOINT -> the grid refit.
6c result used here: stopping the later writes still helps 4,096 tokens on (+630 [458, 798]), so the boundary start of 6b is kept.
## Added 2026-12-22 22:5x, before the full M0 run, AFTER seeing one CPU smoke (history c000T, 40 heads not in plan proportions)
Seen there: on grid (b) the old content of 8-bit heads falls outside the full write's grid and is clamped (C and I 237 x the read error), which alone would make the total NOT_USABLE; C larger at 2 bit, I larger
at 3+ bit; LAZY 11.4 x HX read error, LAZYN 1.4 (0.51 at 2 bit), HOLDQ 4.4; blocks saturate in 99.8 % of LAZY writes and their spacing only grows.
- The total rule stays as frozen and its verdict is reported first. Cancellation < 0.5 is required on both grids (stricter reading).
- Added: the same USABLE rule per width class. The churn hypothesis is about the 2-bit heads (fresh phase at each write); if the 2-bit class is USABLE while the total is not, stage G removes the parts in the
  2-bit heads only, and any claim is about those heads. This choice was made after the smoke, so it is reported with c000T left out as well.
- LAZY as built is a candidate only if its full-data read error is not worse than HX's by CI, or a variant with stated extra bytes / range removes the saturation; else it is dropped as a construction. Q9's
  lesson (lower read error did not help) does not make a many-fold HIGHER read error acceptable. LAZYN at 2 bit is biased (loses small increments): report, do not promote on read error alone.
Hardware: RTXPro6000 (offline replay on recorded inputs; HX parity against replay187 is tested on the same GPU).
