## 1. The four proposals

**B (staged re-pricing, SPAQ).** Its strongest point: one backward pass at the plan the queue has reached gives the first-order teacher-KL term, which is zero at the exact base, for all 832 units, so the low variance that makes X win is kept. What kills it as written:
- **The cost is wrong.** At 185 s a text (facts), one pass over 32 texts is about 1.6 GPU-h, not 0.3–0.4. S=4 costs about 6.6 GPU-h, and its own test goes past 3 GPU-h.
- **The `max(0,·)` clip is a hand-set rule** that biases the price upward.
- **The kill bar is out of reach.** "<10 %" is asked where facts give "about 0 to 2 points" of room within the wall.
- **It is published in kind.** CoCurve 2607.17568 has the nonzero first order of KL at a lowered model; ScaleBITS 2602.17698 re-takes the gradient.

**C (paired continuation rollout with an incumbent).** Its strongest point: it measures the decisions the search actually picks, which is the direct cure for the optimizer's curse it names. It also uses the only on-record case where a measured price beat X: step 236b, "end state of cap .50 −23 % [−29, −18]". What kills it:
- **It can only choose between two queues, X and N.** N lost by 6.1 % on real queues (step 243), so its ceiling is max(X, N) at each release.
- **A one-release test sits at noise.** One head move is about 1e-5, the same size as batch noise (E-0174).
- **It inherits the KL problem.** Fixed-text KL "does not order state plans by answers" (facts).
- **It is published in kind:** Bertsekas rollout, LADDER 2610.28773.

**D (gradient re-taken at the reached plan, bisection, James–Stein shrinkage).** Its strongest point: it names three rival causes, each with its own prediction (A: sensitivity moves; B: lag of earlier cuts; C: errors compound beyond first order). Its costs are the honest ones. What kills it:
- **Step 275 is against it.** Re-priced KV ranked at .988 against X's order, and held-out damage fell by only 0–1.5 %.
- **Other prior evidence is against it.** E-0144 changed 3–4 % of head widths at K3. Hessians re-taken at a quantized rollout gave +0.37 [−2.31, 3.10] (2609.30820).
- **Its kill rule tests the wrong quantity.** A price ratio above 1 changes nothing if every state unit scales alike. Only the order, and the state-versus-KV split, decide the queue.
- **The 32 GPU-h build is far over budget.**

**A (gradient-enhanced predictor anchored at visited plans).** Its strongest point: it joins a measured whole-plan value, which corrects the curse on the picks, with the adjoint, which gives all 832 dimensions at once. That answers the user's 05:47 words directly ("예측기를 쓰면 되는데 actquant 처럼": use a predictor, as actquant does). What kills it:
- **It is published in kind:** Guided-AP 2610.27393 and COMs 2107.06882.
- **The .905 does not carry over.** It ranked eight large 3-bit head sets; queue steps are tiny.
- **Its value term is fixed-text KL**, which reversed against answers (35.4 vs 21.2 KL, 84.4 vs 77.0 right).

**On the "one reason" all four give (optimizer's curse).** That all four agree is no evidence: the facts file states it for them ("the queue picks what the fit prices too low"). The record also contradicts it as the *only* reason:
- Fitted joint prices lose badly at shallow cuts (+339 % at 2 MB) but win at deep ones (−29 % at 8 MB, −23 % at the end state of .50).
- One-unit JSD beat GGA+PW once (+3.5 [.5, 6.5] at 7 MB).

A pure curse predicts losses everywhere. The pattern looks like noise when damage is small, plus a mispriced operating point when damage is large.

## 2. What survives

The disagreement left is about X's late collapse at .50 (623 heads at 2 bit; cuts priced 0.1–7 m nats take it from 33 % to 5 % right). Three accounts remain:

| Account | Predicts |
|---|---|
| **(i) Operating point** (A, B, D) | Prices re-taken at the reached plan change the *order* of X's next cuts and move bytes between state and KV. |
| **(ii) Lag** (r3759; D's cause B) | Prices stay as they are, and damage grows even if no further cut is made. |
| **(iii) Path and continuation** (C) | The immediate prices are right, but the continuations differ. |

Run r3759 has no result on record. Where the predictions part: from X's own plan at a_mid, compare the *next block* of releases (for example the next 10 % of bytes, not one release, to stay above noise) under three arms: no cut, X's order, and the re-taken order.

## 3. Next step (about 1.5 GPU-h)

1. Read r3759 first (0 GPU-h).
2. Run X's queue offline at .50 to a_mid, the point where state heads start reaching 2 bit. Price there on 16 calibration texts (about 0.8 GPU-h), and keep D(a_mid) and its derivative, as A asks.
3. Build three continuations to the same freed bytes: no further cut, X's order, and the re-taken order (with N's order as C's third arm if it costs nothing extra).
4. Measure teacher-forced KL against the exact model on 32 held-out texts, out to 2,048 tokens past the block. At 8 texts a batch and 1–3 min each, this is about 0.6 GPU-h.

What kills it, and what each outcome changes:
- **Re-taken order matches X's** (Spearman ≥ .95, or ≥ 90 % of bytes in the same units): re-pricing is dead, as step 275 was for KV. A, B and D are all retired.
- **The no-cut arm carries most of the late damage:** the cause is lag. The fix lies in the order of *early* cuts, and C's continuation scoring becomes the candidate.
- **The order changes and held-out KL falls by ≥ 3 % with a paired interval above 0** (step 275's bar): build A's loop. Its anchors are the measured values, and its acceptance rule is C's incumbent test.

Do not build B's clip or D's 32 GPU-h bisection before this result. Two useful parts carry over from the rejected proposals:
- **From B:** the first-order teacher-KL term at the reached plan, used as the derivative in A.
- **From B and D:** the split-half rank check of one-unit prices against the gradient. It can be computed from the step 236a fits at no GPU cost, and it tests the curse claim itself.

A KL win still has to show up in right answers, and within the .50 wall at most about 0–2 points are left to win.
