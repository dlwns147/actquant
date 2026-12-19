Writing the remedy now: one change, at the step where the result proved an assumption false. It changes how the state is updated, not which widths it gets.

## What the result changes

A1 assumed the loss sits in heads whose state norm runs away. The trial refutes this: A1 scored −1.94 pp against DB7 where +3 was forecast (a −4.94 pp miss), and the sham beat it by 4.46 pp. E-0158 points the same way: removing the norm growth made direction error worse (0.71 vs 0.41).

What survives is the content error C1 describes. The fold rule in `lup1` corrects one detail of C1: a buffered PW-S8 head is re-rounded at **every token**, not every 8. Each step it computes U_t = A_t X_{t−1} + W_t, where W_t is the write leaving the queue at age 8, and stores X_t = Q_t(U_t). One coordinate of that write is lost when |(b−c)/Δ + w/Δ| < ½:
- b: the decayed old value
- c: the centre of the grid cell containing b
- w: the write's value
- Δ: the grid step

At width 2 (Δ = range/3), a long-memory head's per-token write is a small fraction of Δ. So most evicted writes fall inside the dead band and vanish, while the old content keeps its error. The queue only delays this by 8 tokens.

This matches three records:
- E-0054: error feedback took 8-bit state from 0.380 to 0.610 on GSM8K (fp 0.585).
- arXiv:2611.38968: round-to-nearest erases small writes, and error feedback fixes it.
- The capped rows: the model states the answer and then re-checks as if it had not.

Re-choosing widths cannot change this for 491 width-2 heads. The remedy changes how the state is updated.

## Remedy: rank-1 lost-update carry inside the PW queue

**Rule** (error feedback, as in compressed SGD, with a rank-1 compressor as in PowerSGD). Apply it to every head DB7 puts at width 2. Let C_{t−1} be the carried correction (128×128, rank 1). Each step:

1. U_t = A_t (X_{t−1} + C_{t−1}) + W_t. The carry decays and is erased with the old state.
2. X_t = Q_t(U_t): the unchanged GGA+PW-S8 encode, with the same refit.
3. R_t = U_t − X_t: the signal that rounding dropped this step.
4. C_t = σ u vᵀ, the leading singular component of R_t:
   - two power iterations, warm-started from the previous u;
   - u and σv stored in FP8 with one scale each, in the format of a queued write.
5. Make it byte-neutral by giving these heads a queue of 7 writes plus 1 carry entry. The ledger stays at 6,998,368 B, the same widths as DB7, and every other head unchanged.

A write lost at t stays in C. It accumulates over the next steps until it crosses half a grid step and enters the codes, as in Kahan compensated summation. The norm, the scale and the width are untouched.

**Worked case** (the dead-band rule from `lup1`): offset (b−c)/Δ = 0.10, write w/Δ = 0.30.
- DB7: |0.40| < ½, so X = c and the write is lost. The same happens on every later step with a similar write; the coordinate never moves.
- Carry: C holds 0.40Δ. At the next step 0.10 + 0.30 + 0.40 = 0.80 > ½, so the code moves one step toward the writes and C becomes −0.20Δ.

At answer level, item 1072 is the target pattern: DB7 states −665 and then re-checks until the cap.

**Build gate (non-verdict, before any scoring).** On the 23 E-0168 p3 forced traces, measure the dead-band-lost share of evicted-write energy on width-2 heads, with and without the carry. Stop if the carry does not cut it by at least 50%.

**Predicted** (E-0168 units: 930 MATH × 2 seeds, 546 ZebraLogic × 2):
- Carry: about 59 ± 4% MATH and 75 ± 5% ZebraLogic, i.e. +6 and +8 pp over DB7 (guess). This takes about a fifth of the about 30 pp C1 share; rank 1 cannot hold every lost direction.
- Cap share falls by at least 5 pp.
- DB7: 53.23% / 66.85%, as measured in E-0168 p4.
- Control: DB7 ± 2.5 pp. The trial's sham shows that any perturbation moves about 2.5 pp.
- If the cause is wrong: carry ≈ control ≈ DB7 + 0–2.5 pp.

**Falsifier.** On MATH, the simultaneous upper bound of carry − control is below +2 pp, or the carry's cap share is not at least 3 pp below the control's. Either retires lost updates as the cause.

**Control.** The same 7+1 queue, but the slot holds a rank-1 matrix of random sign and the same σ as the real carry. It perturbs the trajectory equally and carries no lost information.

**Closest published method.** Preserving Updates (arXiv:2610.15709) decides how recent writes reach a 4-bit state:
- LRB keeps the *writes* in an FP16 low-rank bypass, at 0.38–0.76 extra bits;
- BDR nudges rounding toward the update at zero bytes.

This remedy instead keeps the *rounding residual itself* as feedback, in one FP8 slot of the existing ledger, at width 2. The joint-quantization study's error feedback (arXiv:2611.38968) keeps the full FP16 residual (16 bits per state element, about 25 MB live); this carries rank 1 at no net bytes.

**Cost:**
- Build: patch the `ref163.py` reference and the engine's `gdn126s` class kernel (add C before the encode, residual, two power iterations, FP8 slot). Then repeat E-0168 p2 parity on non-verdict inputs (about 2.5 GPU-h).
- Gate: about 1 GPU-h.
- Scoring: 3 arms × 2,952 generations × 0.00088 ≈ 7.8 GPU-h, plus RULER-hard 1.8 GPU-h. Total about 13 GPU-h of the 64 cap.
- Run time: same bytes. About 4 extra 128×128 matrix-vector products per width-2 head per token, so throughput likely drops about 20% (3,996 → about 3,200 tok/s, guess). That is below the 6,000 tok/s deployment line, as DB7 already is.
- Units: set A was read in E-0168. A fresh manifest has to be locked first: 174 set-A MATH items are left and set B has 210.

```remedies
remedies:
- name: "Rank-1 lost-update carry in the PW queue"
  cause: "C1 refined by the trial: the loss is content lost at re-rounding, not norm growth (A1 −1.94 vs forecast +3; sham beat A1 by 4.46 pp; E-0158 norm-fixing oracle worsened direction error 0.71 vs 0.41). GGA+PW-S8 re-rounds every token (X_t = Q_t(A_t X_{t−1} + W_t), lup1); at width 2 an evicted write w with |(b−c)/Δ + w/Δ| < ½ is erased, so 491 DB7 heads lose updates and keep old error, whatever the widths (E-0054 error feedback 0.380→0.610 GSM8K; arXiv:2611.38968 round-to-nearest erasure)"
  objective: "For each width-2 head: U_t = A_t(X_{t−1}+C_{t−1}) + W_t; X_t = Q_t(U_t) (unchanged encode); R_t = U_t − X_t; C_t = σ u vᵀ = leading singular component of R_t by 2 warm-started power iterations, stored as FP8 u, σv in one queue entry; queue 7 writes + 1 carry; ledger 6,998,368 B, widths = DB7"
  changed_choice: "1) take DB7 widths unchanged; 2) on width-2 heads replace queue slot 8 by the carry entry; 3) each step add the decayed and erased carry before encoding, compute the residual, keep its rank-1 part in FP8; 4) gate on non-verdict traces: lost evicted-write energy cut ≥50% or stop; 5) lock and score with DB7 and the control"
  incumbent_choice: "DB7 (GGA+PW-S8 codec): discards the residual R_t every step; a write inside the dead band is lost for good"
  example: "Coordinate with offset (b−c)/Δ=0.10 and write w/Δ=0.30: DB7 |0.40|<½ → X=c, write lost, every later step the same; carry → C=0.40Δ, next step 0.10+0.30+0.40=0.80>½ → code moves one step toward the writes, C=−0.20Δ. Answer level: item 1072, DB7 states −665 and re-checks to the cap"
  predicted: "Carry 59 ± 4% MATH, 75 ± 5% ZebraLogic (+6/+8 pp over DB7, guess: about a fifth of the C1 share), cap share ≥5 pp below DB7; DB7 53.23/66.85 (E-0168 p4, measured)"
  rival_predicts: "If the cause is wrong: carry ≈ control ≈ DB7 + 0–2.5 pp (any perturbation moves about 2.5 pp, E-0168 sham); DB7 53.23% MATH, 66.85% ZebraLogic"
  falsifier: "Carry − control simultaneous 95% upper bound < +2 pp on MATH, or carry cap share not at least 3 pp below the control's"
  control: "Same 7+1 queue with the slot holding a random-sign rank-1 matrix with the carry's σ: same perturbation and run time, no lost-update information"
  nearest_method: "Preserving Updates (arXiv:2610.15709) LRB keeps recent writes in an FP16 low-rank bypass (+0.38–0.76 bits) and BDR nudges rounding toward the update, 4-bit only; this keeps the rounding residual itself as error feedback (PowerSGD-style rank-1, arXiv:1905.13727) in one FP8 slot of the existing PW ledger at width 2. arXiv:2611.38968 error feedback stores the full FP16 residual (16 bits per state element)"
  cost: "Patch ref163.py and gdn126s class kernel plus parity (about 2.5 GPU-h), gate 1 GPU-h, scoring 3 arms about 7.8 GPU-h + RULER-hard 1.8: about 13 GPU-h of 64; same 6,998,368 B; about 4 extra 128×128 matrix-vector products per width-2 head per token, about −20% tok/s (3,996 → about 3,200, guess); needs a fresh locked manifest (set A already read)"
```
