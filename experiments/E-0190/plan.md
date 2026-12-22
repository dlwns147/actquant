# E-0190 plan (2026-12-22): steer each write's rounding error out of the directions future reads use, at unchanged bits
## What I take from ideas i1, and what I set aside
- Taken: design (read-shaped rounding, RSR) and outside (coordinate the errors of different rows; keep widths fixed). Two blind authors moved away from my rotation question for the same reason: moving bits
  into 8 rows is paid by donor rows, the trade E-0188's sidecar lost; choosing up / down per element costs no bytes and uses exactly the cross-row term that diagonal costs (STEPQuant, 2609.30950) drop.
- Taken from decision: weight directions by the full observability Gramian (read energy times how long an error survives erase and decay), and a raw-row control.
- Set aside: rotation + widths per row group (the original question). Kept only as the statistic in 0a; reopened if 0a shows large concentration gain and RSR fails.
- Set aside: outside's pairwise sign diagnostic: RSR's greedy choice contains it, on legal codes.
## Theory
A write error E injected at step t is read later as E^T g, g = A_{t+1} ... A_s q_s; summed squared read error = tr(E^T W E), W = sum g g^T (cross terms between different writes left out).
Nearest rounding minimises tr(E^T E), blind to W. RSR minimises tr(E^T (I + lam W_hat) E) over the legal codes, W_hat = top-r part of the calibrated W, normalised to trace 1 on its r directions.
Per value column, over rows j = 1..128: take the in-range level (of the two around x_j on the unchanged fitted grid, quad phase included at 2 bit) that minimises e^2 + lam |z + e u_j|^2, then z += e u_j.
Bytes, widths, scales, decoder unchanged; the encoder needs a table U (128 x r, shared by all requests).
Nearest published: GPTQ / Lybrand-Saab (sequential rounding under an input second moment, weights, once, offline); sigma-delta noise shaping; LinQuant (rotation invariance). Different here: at every re-encode of
a recurrent state, weighted by the covariance of what will be read through the delta rule. To check before any claim: full text of 2611.38968's error feedback; a search for read-weighted rounding of KV / states.
## Stage 0: offline replay (24 calibration histories of E-0187, recorded inputs; no generation)
0a statistic: share of future read energy (64 reads) in the best 8 RAW rows against the best 8 calibrated directions, both fitted on the other half of the histories.
0b layouts, HX queue and widths, own grid each write: HX; RSR-W (W from calibration, r = 8); RSR-Q (E[qq^T], r = 8); RSR-16 (W, r = 16); RAND (same rule, random orthonormal U, r = 8: same inflation, same
diffusion); DIAG (same rule with only diag(W): cannot use cross-row signs, equals nearest up to clipping: sanity). lam in {2, 8, 32}.
Two-fold by history: W fitted on 12, evaluated on the other 12; lam chosen on the fitting fold only. Closed loop: each layout carries its own state; read error at engine timing, all writes and >= 16.
Report also: error energy inflation m, share rho removed inside U per write, clip share, by width class.
Rules (frozen): PASS if RSR-W / HX read error (total, own widths) CI hi < 0.8 AND RSR-W < RAND by CI. FAIL if CI lo > 0.95 or RSR-W is not better than RAND by CI. Else UNRESOLVED (one change allowed: r or W).
A PASS shows only that error can be steered with no bytes. Read error has not predicted accuracy (Q9), so nothing is promoted on it.
## Stage 1 (only after PASS): behaviour first
Step-6b harness of E-0187 (80 Zebra items x 3 seeds, same text to the solved grid): RSR against HX and ST. Continue only if RSR shortens by >= 470 tokens (a third of 1,422) with CI lo > 0.
Forced KL reported beside it, not a gate.
## Stage 2 (only after stage 1): accuracy at equal bytes
634 items, HX1017 + quad widths, RSR against HX (83.8) and exact (92.4), MATH and Zebra apart; then GGA+PW with 3 bit and a budget-shrunk LeapQuant.
## Kernel risk
The greedy loop is sequential over 128 rows, parallel over 128 columns x heads x requests. About 20-25 multiply-adds per element per write. Fallback: blocks of 8 rows. Speed is measured only after stage 1.
## Cost
Stage 0 ~1 GPU-h; stage 1 ~3; stage 2 ~7. Budget 24.
## Prior-work check (2026-12-22, before any run)
- 2610.15709 (BDR): the nearest. Chooses rounding per element on a delta-rule state, toward the sign of the WRITE when nearest would lose or reverse it; no read statistic, accepts larger error, merges every m steps.
- 2611.38968 error feedback: nearest rounding, a 16-bit residual per element kept between steps (about 25 MB per request at 4B by our arithmetic); no choice by reads. Does not fit 7 MB.
- 2611.01864 notes that a fresh rounding error's effect depends on its alignment with the query; it describes this, it does not steer rounding.
- So choosing the rounding of a rewritten state by a calibrated covariance of future reads was not found. The principle (sequential rounding under a second moment) is GPTQ's. Claim no more than that.
- If stage 0 passes, BDR's rule at our widths is added as a control before stage 1.
## Implementation choices accepted before any GPU output (2026-12-22)
W per value head; eigenvalue weights sum to r (lam here = plan lam / r); errors in real units; the 1 % of 2-bit elements where the codec does not take the nearest decoded level are left as HX does (so arms differ
from HX by the lam term only); DIAG = that effect alone; RAND picks its own lam on the fitting fold; folds not stratified. Added readouts: the rule applied to HX's own states (m_same, rho_same), ratio without
the top-10 heads (they carry 56 % of HX's read error in M0). The frozen rule stays on the total. If the total passes only through the top-10 heads, that is said beside the verdict.
Seen before the run: a CPU smoke, 1 history x 12 heads, RSR-W 0.57, RAND 1.30 at lam 8, 91 % of the error in head (18,4). Not evidence.
## AMENDED after partner p1 (2026-12-22, before any GPU output)
- RAND is replaced by FLIP = D W D with a fixed random +-1 diagonal D per head: same eigenvalues, same row importance, same work, only the cross-row signs broken. RAND's equal weights did not match W's. The frozen
  rule reads "RSR-W < FLIP by CI". W = FLIP, both better than HX: a common rounding effect, no claim about read directions. W = Q (E[qq^T]): no ground to model erase and lifetime.
- Added for HX and RSR-W: read error if each write's error acted alone, beside the accumulated one (queue error out of both). Reason: E-0186 found a rule that cut each write's error 29 % and raised the
  accumulated one 46 %. Independent not reduced -> direction or greedy choice is at fault. Reduced but accumulated not -> correlation between writes is the next target, not rank or rotation.
- Third pattern, added before any GPU output (seen in the 12-head CPU smoke): accumulated falls while independent does not -> the gain is cancellation between writes, not smaller errors in the read directions; then the
  theory above (one write at a time) is not the explanation, and is not claimed.
## AMENDED after partner p2 (2026-12-22, before any full-run output)
The writes reading is taken from code/cross190.py: paired per history, d_ind and d_cross = change of (accumulated - independent), over HX's accumulated error; they add up to the change in accumulated error.
Independent falls, cross not worse -> the one-write direction model explains it. Independent flat or up, cross falls enough -> temporal cancellation: BDR comparison first, the one-write theory revised. Both fall ->
both sizes reported. A term whose CI crosses 0 stays open. Replaces score190.py's reading line. FLIP is tracked too in the full run. The frozen performance rule is unchanged.
## After stage 0 = PASS (2026-12-22): stage 1 as frozen above, with these settings fixed before any generation
- Rule RSR-W, r = 8, lam 32 (picked in both folds; the grid's edge, not extended), W fitted on all 24 calibration histories (MATH and JSON; no Zebra text). RSR-16 is not switched to (0.615 vs 0.647).
- What the split says: about 40 % of the drop is smaller single-write error in the read directions, about 60 % is more cancellation between writes; FLIP also gains cancellation, so that part is not specific to the
  read directions, while the single-write part is (RSR-W - FLIP: -0.611 single, +0.144 cross). The one-write theory explains the difference from FLIP, not the whole gain.
- E[qq^T] alone does not work: the weight must carry erase and decay. This is the difference from the KV-cache methods, if it holds in generation.
- BDR (2610.15709) offline at our widths runs beside stage 1's build, and is an arm of stage 1 if its read error is not worse than HX's.
