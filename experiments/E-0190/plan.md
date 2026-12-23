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
## BDR offline control: reading fixed before its GPU run (2026-12-22)
Code replay190b.py / score190b.py. Rounding rule of BDR only (Eq. 9), at our cadence, widths, queue and grid; their low-rank bypass is absent, so this is not a comparison with their full method.
Main layout = BDR (their split: s = decayed state, erase inside the update); BDR-R and BDR-N / HXN are variants, reported, never picked after the fact. eps_B from the fitting fold.
- RSR-W / BDR total read error, CI hi < 1: the read covariance adds something the write direction alone does not give. CI crosses 1: no advantage over the published rule may be claimed. CI lo > 1: BDR replaces RSR as the stage-1 lead.
- BDR enters stage 1 as an arm if BDR / HX CI lo <= 1 (not shown worse than HX).
Seen before the run: a CPU smoke, 1 history x 12 heads, BDR / HX 0.88-1.04 over eps_B 0.1-0.4, 91 % of the error in one head. Not evidence.
## After the BDR control (2026-12-23), before any generation
- RSR-W / BDR 0.693 [0.660, 0.729]: reading met. BDR / HX CI lo <= 1: BDR (main layout, eps_B 0.2, quad kept) is a stage-1 arm. BDR-N had the lowest BDR-family read error; it is not swapped in (not picked after the fact).
- Read error prefers nearest to quad at 2 bit (0.890), against the accuracy order on record. So the stage-0 PASS carries little weight for behaviour; the stage-1 length rule decides and is not relaxed. If RSR fails there,
  the first suspect is its larger state error (1.284 x HX), which later re-encodes and scale fits see.
## AMENDED after partner p3 (2026-12-23 00:3x; stage-1 files partly written, none opened or scored)
Taken, and recomputed by me (code/cross190l32.py, 24 histories): stage 0 compared RSR at lam 32 with FLIP at its own pick, lam 2; generation runs both at lam 32. At lam 32: write-error energy 1.559 / 1.555, state error
1.284 / 1.276 (RSR / FLIP, x HX), read error 0.647 / 1.289. RSR - FLIP over HX's accumulated error: single writes -1.224 [-1.353, -1.107], cross-write +0.571 [0.445, 0.704]. So FLIP is matched on state error and differs
twofold in read error; the calibrated directions act through single writes, and cancellation favours FLIP. RSR - HX (-0.148 single, -0.234 cross) stands. This replaces the earlier RSR - FLIP numbers (-0.611, +0.144).
Reading of stage 1 beside the frozen rule (which stays on HX - RSR alone):
- RSR shorter than FLIP (CI lo > 0) but the gate missed: protecting read directions reaches behaviour, not enough; look at the shared cost, larger state error.
- RSR and FLIP not separated, with a CI half-width < 470: read error does not predict closing; state error is NOT the first suspect (withdraws the line written after the BDR control). Wide CI: open.
- Both shorter than HX by similar amounts: a shared rounding effect, no credit to the directions.
Forced KL promised in stage 1 is not in these specs. If the gate is missed: a short replay of one common text after the solved grid (HX, RSR, FLIP, against ST) before any new design.
## Stage 2 settings, frozen 2026-12-23 before any stage-2 output (stage 1 = CONTINUE; exploratory grid accuracy there was seen: RSR - HX +11.7 on prefixes where HX's grid was already right)
- Items, seeds, chunks (88 MATH, 7 x 78 Zebra), cap 16,384 = the exact-state arm of E-0187 (ex_00..07) and E-0189. HX1017 + quad, 6,997,856 B. Prompt prefill as HX; RSR (r 8, lam 32, table of the 24 calibration
  histories) from the first decode write, as the exact arm. 0 of the 48 calibration prompts are among the 634. L40S, the GPU type of the stored HX / exact rows.
- Primary: RSR - HX accuracy, 634 items, paired item bootstrap (10,000, rng 0). WIN: CI lo > 0. LOSS: CI hi < 0. Else UNRESOLVED (no extra seeds; report it). MATH (88) and Zebra (546) always shown apart; a task with CI hi < 0
  blocks a WIN. The pool is 86 % Zebra, and stage 1 was Zebra: a pooled WIN with MATH unresolved is a Zebra result.
- Beside it: RSR - exact, cap hits, finished-but-wrong, tokens. Wrong early closing shows as finished-but-wrong going up.
- BDR arm on the same items if its stage-1 length is not worse than HX's (CI hi of BDR - HX > 0 is allowed; excluded only if CI lo > 0). RSR - BDR is then the comparison with the nearest published rounding rule.
- Published allocation: GGA+PW, 2/4/6/8 and with 3 bit, from E-0189 on the same items (both nearest rounding, G7M3 also with quad). RSR - each of them is reported as a whole-method difference: widths and rounding differ at once.
## After BDR in stage 1 (2026-12-23): what about an error lengthens? (exploratory, no gate; does not touch stage 2)
Total read error misorders the arms (BDR 0.93 -> +1,827 tokens; FLIP 1.29 -> about HX; RSR 0.65 -> -1,258). BDR's error is not like the others': it always leans toward the sign of the write, so it may add up as a
systematic gain, where FLIP's and quad's errors have changing signs. Hypothesis H-bias: the length follows the part of the read error that keeps its direction over time (or is proportional to the exact read), not its power.
Rival H-late: BDR's error grows past the ~1,300 replayed tokens. Rival H-heads: a few heads, unseen in sums, decide.
Test: replay with the same 24 histories, arms HX, RSR-W, FLIP (lam 32), BDR (0.2): per head, (a) gain = sum <do, o> / sum |o|^2, (b) power of the running mean of do over 64 and 256 reads against total power, (c) both and
the total in 4 time quarters. H-bias predicts BDR > FLIP and HX, RSR lowest, on (a) or (b); H-late predicts BDR / HX rising over the quarters. Neither -> H-heads or something not in the read; no new score is built on this
from 4 arms: a statistic that orders them must be frozen and tested on arms not used here.
## Long forced replay (2026-12-23, before its run; exploratory, tests H-late)
Correction: the stage-0 records hold 257 reads from position 1,024, every arm starting from zero error there. So stage 0 and replay190c see only the first 257 writes of build-up; H-late is open and stage 0's ordering is an
ordering of EARLY error. Test: the same long text forced through EX (exact), HX, RSR, FLIP, BDR, each arm from token 1; KL to EX per position, 6,144 tokens. 9 texts written by HX (Zebra, seed 0) and 9 written by the exact
state, the longest of each in the stage-1 items by item order. H-late: BDR / HX KL is near or below 1 in tokens 0-256 and well above 1 after 1,000. If BDR / HX is flat near 1, KL on a common text does not explain
the length either. Reported: KL ratio to HX by position bin (paired bootstrap over texts) and log p(</think>) minus EX.
## Late KL as a predictor: forecast frozen 2026-12-23 before E-0189 is scored (its last chunk is still running; no E-0189 accuracy has been read)
Seen: on 4 arms, KL to the exact state on a common long text orders the generation lengths only after token ~1,024. Prior on record against KL: Q9 halved a SHORT-window forced KL without shorter text (E-0187); a short window
is what failed there too, so this is a claim about late KL only.
Score L(arm) = mean KL(exact || arm) over tokens 1,024-6,144 of the same 18 texts (9 HX-written, 9 exact-written, Zebra), arm applied from the prompt on. Arms: the six of E-0189 (n-G7, n-G7M3, n-DPM4, n-DB7, n-F3, q-G7M3).
Forecast: pooled accuracy on the 634 items falls as L rises. Test after both are in: Spearman over the 6 arms (HX, exact reported but not counted). HOLDS if rho <= -0.8 and no pair with an accuracy difference whose CI excludes
0 is ordered wrongly by L; FAILS if rho > -0.5 or two or more such pairs are wrong; else OPEN. Rivals computed on the same files: KL over tokens 0-256 and 0-1,024. If a rival does as well, lateness is not the point.
Limits: texts are Zebra; MATH reported apart; 6 arms; older results for G7-like and quad arms on other items (E-0177) are known to me, so the order G7 < quad is not a blind call.
AMENDED after partner p4 (before any forecast value or E-0189 accuracy was read): the reference is each plan's own exact continuation after its own prefill. Late KL is a diagnostic only (CHARTER 58); HOLDS would not make it
an allocation score, and is stated only after the decisive pair is checked against one shared reference.
## Stage 3: does RSR make a benchmark-free width plan sufficient? (agreed with Codex, process/consults/1223-0200; frozen 2026-12-23 before any output)
HX1017's widths carry accuracy-informed layer structure, so D1 still lacks a benchmark-free state plan. 2 x 2 on the 634 items: plan {HX1017, DB7 = byte-aware DP on Eq. 8, menu 2/3/4/6/8} x {quad, quad + RSR}; HX cells exist.
New arms DBQ (DB7 + quad) and DBR (DB7 + quad + RSR; table, r 8, lam 32 unchanged). Same items, seeds, chunks, cap, L40S; each job runs both arms on the same chunks. About 5.5 GPU-h.
Primary: HXR - DBR accuracy, paired. CI hi < 3 and no task with CI lo > 3: DB7 + RSR becomes the state plan and work moves to the joint plan. CI lo > 3: the plan still matters; build a width cost under RSR. Else UNRESOLVED:
one attempt at that cost, then the stronger benchmark-free plan goes on. Interaction = (HXR - DBR) - (HXQ - DBQ): negative = RSR shrinks the plan gap. Also DBR - DBQ: does RSR carry over to widths it was not tested on.
Known before: E-0169 HX over DB7 by 14.1 MATH, 9.8 Zebra (other items); DB7 nearest 67.5 here.

## Stage 4: first KV x state cells (agreed with Codex, process/consults/1223-0300, corrected after p5; frozen 2026-12-23 before any output beyond a 3-item x 96-token smoke)
Same 634 items, seeds, cap 16,384, W4, L40S. Cells: KV {2, 3 bit KIVI g128} x state {FP16 stored after every write with unquantized prefill (F2, F3), S7 + quad + RSR on the width plan stage 3 selects (R2; KV3 cell exists)}.
Budget length 16,384: F2 100.5 MB (without rings, see amendment), S7/KV3 116 MB, R2 82.5 MB, F3 134 MB (6,000 tokens reported beside). F3 is over the 116 MB ceiling: interaction only.
Primary (budget): F2 - S7/KV3 accuracy, paired. Observed >= 0 -> FP16 + KV2 is the design at the 116 MB ceiling; S7/KV3 ahead by >= 3 -> compressed state first; else both stay. CI always reported.
Second: R2 - F2 and R2 - S7/KV3 (what 18 and 33.5 MB buy). Interaction (R2 - F2) - (S7/KV3 - F3): |observed| >= 4 -> calibrate costs conditional on the KV width; below, separate curves provisionally. No equivalence claim (half CI about 2.9).
Limits: F arms differ from S7 arms also in prefill (unquantized vs quantized pieces); that is part of the deployed method, not a single-factor effect. Failures split into cap / unparsed / parsed wrong.
Cost about 2 GPU-h per arm. F2 and F3 do not depend on stage 3 and start now; R2 after stage 3 is scored.

Stage 4 amendment (after partner p6, before any F2 / F3 accuracy was read): the memory figures above omitted the packed KV rings (8.39 MB, same in every cell; packed98.py, seq_bytes). Corrected, tokens = prompt + output:
16,384: S7/KV3 124.4, FP16/KV2 109.1, S7/KV2 90.9, FP16/KV3 142.6 MB; 18,432 (Zebra capacity): 138.1 / 118.5 / 100.3 / 156.2; 6,000: 55.3 / 61.2 / 43.0 / 73.5. Crossover S7/KV3 = FP16/KV2 at about 8,870 tokens, unchanged.
"116 MB ceiling" now reads "the footprint of S7/KV3 at the declared length"; the accuracy rule is unchanged. The FP16 arm is a numerical emulation (FP32 slab in the GPU), its bytes are computed, not allocated; the RSR table (3.5 MB, shared) is extra.
R2 runs the plan stage 3 selects: tag R2 = DB7, tag RH2 = HX1017 (specs made; each run asserts spec plan = plan file).

## Stage 5: a benchmark-free width cost under RSR (triggered by stage 3; one attempt; review 1223-0345 D1 + D2's structure check). Written 2026-12-23
Loss: DB7+RSR 82.0 vs HX1017+RSR 89.6. HX1017 moves +60 bits into layers 10-14 except layer 9-side donors (per layer HX - DB7: L9 -18, L12-L14 +13 / +14 / +13); 229 heads differ. HX1017's layers 10-17 were chosen after accuracy runs.
Costs, both measured on the 24 calibration histories (no MATH-500 / Zebra verdict item), each head replayed closed loop at 2/3/4/6/8 bit with quad + RSR feeding its own rounded state: (R) accumulated squared read error;
(O) finite difference of the head's delivered output after normalisation, gate and output projection. Long subset past 1,024 writes. Check against the live engine at 2 bit first (E-0187 r31 failed there).
CPU gate before any generation: byte DP on each cost at 6,997,856 B. A cost goes on only if its plan moves bits toward layers 12-14 against DB7 (net > 0) and its order of held-out equal-byte exchanges agrees with measured layer-output change. HX1017 is used only as this
diagnostic, never to fit a weight; passing it is not evidence of accuracy. If R and O give the same plan, R is kept.
Verdict: one plan, 634 items (development evidence), against DB7+RSR and HX1017+RSR. Success: recovers at least half of the 7.6 points with CI lo > 0 against DB7+RSR; then a fresh item set. Neither cost passes the gate -> no generation, name the failed assumption.

Stage 5 amendment (partner p7, before any code or output): (1) the gate "moves bits toward layers 12-14" is DROPPED: HX1017 agreement would leak accuracy into the choice; it is reported only. (2) Cross-fit: RSR basis and width costs from fold A, exchanges judged on fold B
histories, and the reverse (stored fold bases out/basis); refit on all 24 only after the cost is chosen. (3) Deciding CPU test: held-out equal-byte exchanges on which R and O disagree, against the measured change of the layer's combined projected output (cross-head cancellation included):
O better -> O; agree -> R; neither -> check cancellation before any generation. (4) Verdict reports both tasks; MATH or Zebra CI hi < 0 against DB7+RSR stops the plan even when pooled passes.

Stage 5, fixed before any replay output (code: replay190w.py, rec190w.py, gate190w.py, run190w.sh): the exchange test is tilted toward O by construction (it measures O's own output space plus cross-head terms, inside one layer). So "O better" means only that per-head O adds up and carries to unseen
histories; it is no evidence for accuracy, and trades BETWEEN layers stay unvalidated. "O better" -> the O plan is generated; O and R disagree on < 5 % of exchanges -> R; R better or neither -> no generation until cross-head cancellation is read. The 634-item run alone decides whether the cost is good.
Inputs come from HX1017 runs (records, start state); HX1017 enters no fit or pass rule. Fixed-input replay failed once at 2 bit (E-0187 r31): the live check covers arithmetic, not that.

Stage 5 gate read (results/gate190w.json; 24 histories, no accuracy): O chosen. O right on 90.7 % [86.0, 91.4] of 2,312 held-out within-layer exchanges where O and R disagree. Its plan W5O takes bits from layers 0-9 (layer 0: 4.7 -> 2.7 mean bits) and gives them to layers 21-23: O adds ABSOLUTE output change over layers.
Consult process/consults/1223-0515 (blind): keep the frozen rule, generate W5O; both sides expect little of it. Fixed before any W5O output: chunks 07 (88 MATH) and 00 (78 Zebra) first; futility stop if W5O - DBR (DB7+RSR) accuracy on these 166 items has CI hi < 0 -> attempt 1 is a LOSS; otherwise all 634.
ATTEMPT 2, registered now, before any W5O accuracy (a second attempt, counted as such): C = O_layer / mean squared norm of the residual stream that layer's output is added to, measured on the same 24 calibration histories. Reason: every later block normalises the stream, so relative change is the common unit. No fitted constant, no verdict data.
Falsifier before generation: held-out equal-byte exchanges BETWEEN layers (layer 0 against 21 / 23, early against middle), both layers active in a live forward, teacher-forced KL to the exact state, clustered by history; attempt 2 must win the majority of the exchanges on which it disagrees with O. KL is a falsifier here, not the cost
(Charter section 3 excludes KL as an allocation metric; Codex proposed KL itself as the unit: not taken for that reason, left open).

Forecast test (written before W5O accuracy): absolute O predicts W5O better than DB7, residual-scaled O predicts it clearly worse. W5O's first 166 items decide between the two units. If W5O is not worse than DB7 + RSR (CI across 0 or above), attempt 2's unit is refuted and attempt 2 is not generated.

Attempt 2 falsifier, fixed before any KL is read (plans from mkexch190.py; rebuilt once with all 24 residual norms): base W5S (attempt-2 plan); 10 equal-byte 64-unit blocks from an earlier to a later layer; on each, absolute O predicts less harm, scaled O more. Measured: teacher-forced KL per token to the plan's own exact decode state on the 18 long texts (6,144 tokens),
exchange minus base, paired, bootstrap over texts. Scaled O passes if it has the right sign on the majority (>= 6 of 10) AND the summed change over the 10 is > 0 with CI lo > 0. Fails otherwise -> attempt 2 is not generated. DB7 and HX1017 run beside as a report. Limits: KL is a falsifier only; the reference carries each plan's own prefill error; texts are Zebra traces from HX and exact runs.
Weakness to keep in view: a base chosen as the optimum of scaled O favours it on in-sample costs; the KL is out of sample.
Pass -> W5S on chunks 07 and 00 with the same futility rule (stop if CI hi < 0 against DB7 + RSR), then all 634.

ATTEMPT 2 OUTCOME (2026-12-23 06:33): FAIL, 3 of 10 right (rule: >= 6), summed change -0.0028 [-0.0082, +0.0023]. Attempt 2 stays failed whatever follows.

POST HOC EXPLORATORY RUN, registered before any W5S accuracy, AFTER seeing the failed falsifier and the whole-plan forced KL (consult 1223-0635; Codex blind, same proposal). It departs from the line "fails -> W5S is not generated"; it is a new question, not a rescue: does lower EARLY forced error (tokens 0-1,024: W5S 0.016, HX1017 0.026, DB7 0.035; equal after 3,072) buy free-generation accuracy?
Fixed: plans/W5S.pt and specs as built 06:01, RSR + quad, KV 3 bit, seeds and cap as DBR, all 634 items once, no interim reading, no variant of W5S made from the result.
Primary: W5S - DB7+RSR, paired bootstrap 95 %: YES if >= +3 points with CI lo > 0; NO otherwise. Reported whatever comes: against HX1017+RSR, per task, tokens, caps, finished-wrong.
Forecast: gain over DB7 (+3 to +8); not above HX1017+RSR. YES -> a candidate only; needs independent items and a second seed before any claim. NO -> early forced error is not what the widths buy; local-error width costs stop here.
Count for any later claim: this is the third width plan taken to accuracy or a gate in stage 5 (W5O lost, W5S failed its gate, W5S exploratory).

STAGE 4 REPLICATE (registered 2026-12-23 06:50, before any replicate output). Problem: on the 88 MATH items the FP16-state arm F3 (KV 3 bit, unquantized prefill) scores 69.3 against 83.0 for EE (FP32 decode state after the HX-quantized prefill) and 86.4 for HX1017 + RSR. A near-exact state should not lose 14 points to EE. 88 items, one seed per item: either seed noise or a real effect (FP16 storage, or the unquantized prefill). No MATH statement stands until this is settled.
Runs: EE, RSR, DBR, F3 on the same 88 items with two NEW seeds per item (seed + 1e6, + 2e6), all else as the first runs. Order fixed, no interim reading; EE and F3 first.
Read on the two NEW seeds only, item-clustered bootstrap: F3 - EE. CI below 0 -> real: next split FP16 storage from prefill (EE from an unquantized prefill). CI across 0 -> the first-seed gap is not confirmed; MATH conclusions are then stated on three seeds, never on the first alone.
Also reported: RSR - EE, RSR - DBR, RSR - F3 on the new seeds (does the MATH part of the width gap, +18.2, repeat?). Forecast: F3 - EE shrinks to within +-6; RSR - DBR stays positive but below +18.

AMENDMENT after partner p9 (2026-12-23, no W5S or replicate output read):
(a) The pooled interaction rule stands (separate KV and state costs, provisional), but it is open for MATH: interaction -11.4 [-25.0, 2.3] there, -0.2 [-3.1, 2.6] on Zebra. If RSR - F3 > 0 with CI lo > 0 on the new MATH seeds, run F2 and RH2 on the same two seeds (88 items). Then, on the new seeds only: interaction <= -4 with CI hi < 0 -> costs conditional on the KV width for MATH; CI across 0 -> not shown, separate costs stay provisional.
(b) A NO for W5S retires this allocation only. It does not refute early error as a mechanism: the 18 forced texts are 13 Zebra prompts, of which DB7 + RSR already solves 13 and HX1017 + RSR 12, so the texts that showed the early advantage had no accuracy to gain. This narrows the NO sentence written above.

LATE-ERROR PROBE, 2x2 restore (registered before any output). At token 3,072 of the 18 forced texts copy from the exact row into the compressed row: state (ST, through one deployed write; short-convolution inputs go with it), attention cache (KV), BOTH, or NONE; then normal writes. Read: KL relative to NONE in windows 1-16, 17-64, 65-256, 257-1,024, 1,025-3,071 after the restore; paired, bootstrap over the 13 prompts. Plans HX1017, DB7, W5S.
ST low then regrowing -> recurrent accumulation; KV dominant -> past error held by the attention cache; only BOTH -> coupled; BOTH back at NONE within 64 tokens -> late KL is fresh-write error times late-token sensitivity, so accumulated-error costs miss it.
Validity: if the state error of ST just after its fresh write is >= 0.7 of NONE's, ST ~ NONE says nothing. Forced Zebra texts only; explains KL, not accuracy.

W5S OUTCOME: NO (80.3 vs 82.0, -1.7 [-4.4, 0.8]); the allocation is retired.

LAST WIDTH DIAGNOSTIC (consult 1223-0755; registered before any output). Codex and I agree: DB7 + RSR is frozen as the benchmark-free width plan, HX1017 + RSR stays the empirical reference (its widths used accuracy runs), and the main work moves to the joint KV x state plan. One diagnostic only: W5S demoted the 6 / 8-bit heads that both HX1017 and DB7 keep in layers 1-6. Arm W5E = W5S with those heads back at DB7's width, EXTRA bytes (diagnostic; never a candidate, no byte-equal claim). Set defined by the plans, not by hand.
200 non-benchmark prompts (E-0182 batch a), free to 16,384, seeds paired. Arms W5S, W5E, HX1017, DB7 (all RSR), EE; two seeds per prompt except EE (one).
Read: not stopped by the cap (nostop) and tokens; paired, bootstrap over prompts. Valid if W5S - HX1017 nostop > 0 with CI lo > 0 (the benchmark gap repeats here). RESCUE if W5E - W5S nostop < 0 with CI hi < 0 AND at least half of the W5S - HX1017 gap. Rescue -> local or downstream error of these heads is examined (forced, 4,096+ writes), then one cost may be proposed. No rescue -> this group is not the reason; width-cost work stops. Forecast: rescue, about half.

CORRECTION + AMENDMENT after partner p10 (2026-12-23 07:46, no diagnostic output read). The text above says "heads that both HX1017 and DB7 keep"; the code raises the heads DB7 holds at >= 6 bits: 43 heads, 32 of them also >= 6 in HX1017, 11 at 3-4 bits there; 7 heads that only HX1017 protects stay demoted. So W5E tests DB7's early allocation with extra bytes, not the shared heads.
Reading, replacing "rescue -> one cost may be proposed" (validity and rescue thresholds unchanged): report W5E - DB7 and W5E - HX1017 (nostop, tokens, prompt bootstrap).
 W5E rescued but still above HX1017 (CI lo > 0) -> it only repairs a fault peculiar to W5S; width-cost work closes. W5E rescued AND closes >= half of the DB7 - HX1017 nostop gap with W5E - DB7 CI hi < 0 -> early protection interacts with the other widths; examine that before any cost. No rescue -> closes, and HX1017's own protection stays unexplained. W5S - HX1017 not reproduced -> unresolved, closes for budget.
Tokens and nostop are read separately: W5S is 722 tokens shorter than DB7 on the 634 items yet hits the cap more (120 vs 96).

REPLICATE READ (2026-12-23 08:20, new seeds only): F3 = EE within noise, so FP16 storage and the unquantized prefill are not at fault. RSR - F3 +11.9 [5.7, 18.2] -> F2 and RH2 run on the same two seeds (amendment (a)).
NEW FACT, not forecast: HX1017 + RSR beats the exact state on MATH (+10.2, 2,182 tokens shorter, caps halved). So exact is not a ceiling at this cap, "RSR closes 2/3 of the gap to exact" is not a valid summary for MATH, and part of the gain is earlier stopping, not less error. Zebra goes the other way (90.1 vs 94.0).
CHECK registered now, before reading the 200 non-benchmark prompts of the width diagnostic: HX1017 + RSR minus EE on tokens and nostop, seed 0 (and by kind: 160 math, 40 struct). Shorter with CI hi < 0 -> the earlier stop is a property of the plan + codec, also off benchmark.

WHY HX1017 WINS: account from records, and its test (registered before any HG7 + RSR output; user 12-23: analyse the incumbent at the root, no one-by-one swaps).
Account (post hoc, 8 plans already scored; code/anahx190.py). Cost used = next-token change measured with 8 heads rounded TOGETHER and the KV cache at 3 bit (E-0128 p65), spread over heads by their single-head measure (p69); both on WikiText. Layers 10-17: HX1017 and HG7 1.88e-3, the two plans that do well; every other plan is higher (W5S / W5E 2.34, W5O 2.39, HX0 2.82, DB7 2.91, H7 2.99). Early-layer cost does not order them: W5E has early cost as low as HX1017 (3.10 vs 2.91) and was not rescued; H7 and HX0 have the lowest and lose. W5S spends MORE bits than HX1017 in layers 10-14 but on other heads (rank correlation of width with measured effect 0.33-0.55 vs 0.75-0.91).
Prediction: HG7, whose widths used NO accuracy (HX1017 = H7 + HG7's layers 10-17, chosen after accuracy runs), with RSR finishes about as often as HX1017 + RSR on the 200 non-benchmark prompts.
Rule (nostop, two seeds, prompt bootstrap): HOLDS if HG7 - DB7 CI hi < 0 and HG7 - HX1017 <= +5. FAILS if HG7 - HX1017 CI lo > 0 and more than half of the DB7 gap (> 7.2). Else open. Holds -> HG7 + RSR goes once to the 634 items as the accuracy-free plan. Caveat: its cost is a JSD, which CHARTER section 3 excludes as a new metric; used here to explain, adoption is the user's call.

AMENDMENT after partner p11 (no HG7 output read). (a) Finish rate is not yet a selector: only HX1017 separates on it; DB7 and W5S do not (W5S - DB7 +1.8 [-2.3, 6.0]). Not used to choose among accuracy-free plans until it has passed a prospective comparison. (b) The HG7 test also reports required-key retention among finished structured answers (E-0182 parser); a finish-rate gain with lost keys does not count. (c) If it is to become a selector, B2T vs HX1017 under quad on the same prompts is the adversarial control (B2T: MATH 83.5, Zebra 24.7). (d) F3 = EE is "not confirmed as different" (new seeds -1.7 [-8.0, 4.5]; three seeds -5.7 [-11.0, -0.4]), not shown to be seed noise.

HG7 TEST READ: HOLDS (55.2 vs 53.0 vs 67.5; +2.2 [-1.5, 6.0], -12.2 [-16.2, -8.5]). Now the one 634-item run, registered before output: HG7 + RSR + quad, KV 3 bit, seeds and cap as DBR, no interim reading.
Primary: HG7 - DB7 (both + RSR), pooled: WIN if CI lo > 0. Second: HG7 - HX1017: "as good" only if CI lo > -3 (half the DB7 gap is 3.8); else open or worse. Per task, tokens, caps reported. Forecast: +5 to +8 over DB7, within 3 of HX1017. Bytes: HG7 6,998,368, HX1017 6,997,856 (+512 B, 0.007 %).
Width costs here are JSD: excluded by CHARTER section 3 as a new metric. The run measures; adoption waits for the user's answer.

PLAN x KV WIDTH (review 1223-0945, both directions; partner p12; registered before any output). Question: is HX1017 / HG7 better than DB7 BECAUSE state errors are priced with a quantized cache? Then the HX1017 - DB7 gap (both + RSR) must move with the KV width.
Runs: DB7 + RSR at KV2 (R2) on the 634 items, and on the 88 MATH items with the two replicate seeds. HX1017 at KV2 / KV3 and DB7 at KV3 exist. KV4 for both plans only if this reads "open" or "moves".
Primary: change = (RH2 - R2) - (RSR - DBR), 634 items, item bootstrap. MOVES if |change| >= 4 and CI off 0; positive = as the account says, negative = the account has the wrong sign. Else NOT SHOWN: KV conditioning is dropped from the account unless KV4 shows it, and separate costs stand. MATH new seeds reported beside, same formula, not in the rule.
CPU decomposition done first (code/dec190.py, saved grids): (a) 2-bit cost, layers 10-17 over 0-9: 0.15 single heads + exact KV, 0.27 single + KV3 at stride 16, 0.32 eight together; most of the shift is there without grouping, KV and stride not separable in it. (b) the 44 heads HG7 lifts in layers 10-17 are the most expensive of the 2-bit ones by the SINGLE-head cost (AUC 0.92); the group factor alone points the other way (0.28). So single heads rank within a layer and the joint measurement sets the price between layers. (c) one factor per layer rebuilds only 11-13 of the 44, so its width dependence matters too: open.
Forecast: gap larger at KV2 (+2 to +6).
B1 of the review (L40S for a verdict): all arms compared here ran on L40S, paired; the user's 12-21 words allow Slurm as needed. Labelled development evidence until one contest on one authorised GPU type.

LETTER CASE, answer-phase rescue (partner p13 + mine; registered before output). HG7 + RSR finishes but writes wrong keys / form in Zebra answers. Replay each history to </think> inclusive, then free, K = 4 seeds; cohort: all finished-wrong Zebra rows with a JSON answer and thinking <= 7,000 tokens (19) and 19 matched correct rows. Arms from the first answer token on: R0 (nothing), exact writes in layer 0 only, layers 1-9, 10-17, all.
Outcome: official Zebra score per row; failure types reported apart (key case, key whitespace, unparsed, wrong value). Cluster bootstrap over the failed histories.
Valid if ALL - R0 > 0 with CI lo > 0. Layer 0 is the place if L0 - R0 has CI lo > 0 and >= 2/3 of ALL's gain; the early or middle block likewise; several -> distributed; ALL not above R0 -> the damage is already in the state at </think>, restore it next. Matched correct rows: ALL and L0 must not lose more than 5 points.
Forecast: ALL rescues most; L0 about half. Benchmark items: diagnosis only, no width is chosen from it.
Corrections from p13: with the official JSON extraction 21 of 35 failures are key case only and 2 more key whitespace (my 24 used a looser parser); value case never counts in the official score. And an unmoved plan gap in r67 / r68 would NOT refute KV-conditioned calibration (the ordering may be the same at KV2 and KV3): those runs only decide whether the deployed allocation must follow the KV width.
