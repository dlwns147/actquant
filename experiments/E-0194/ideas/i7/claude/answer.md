## 1. Why every non-gradient score lost

**The one reason:** every non-gradient score measured each unit's damage directly, and that quantity is heavy-tailed. The queue then picks units on the noise in that measurement. Three tokens hold 37–92 % of a text's recall KL. A greedy queue or DP takes the units whose damage happened to be measured too low (the optimizer's curse):

- Item 2 of the facts says it outright: "the queue picks what the fit prices too low".
- Item 1: JSD plans came out better in JSD but worse in answers.

The gradient price wins because it is an average of a smooth linear quantity, using the codec's real write error over every write and token. Its spread between units is far larger than its noise: rival gradient prices agree at rank .97–.99. It does not win because it sees more.

**What refutes this:** cut the calibration texts into two disjoint halves and price every unit on each half. If direct one-unit JSD prices rank units as consistently between halves as the gradient prices do, and their plans still lose in answers at equal bytes, the reason is wrong. The rival would then hold: damage on fixed text is simply not answer damage. Item 1's "better in JSD" leans toward that rival if it was a fresh, independent held-out measurement.

**X's remaining loss is a different problem: where the price is taken.** Every score so far, the gradient included, is taken with all other units exact. In the last ten blocks X ends with 623 heads at 2 bit:
- X's own plan is priced at 46 m nats a token.
- Another plan at the same bytes is priced at 3.9 m nats, yet measures nearly the same (39 % right against X's 33 %, as the facts give them).
- Further cuts priced at 0.1–7 m nats take X from 33 % to 19, 12, 7 and 5 %.

Three explanations compete, each with its own prediction:
- **A. Sensitivity moves.** The gradient through the model changes once most heads are at 2 bit. Prediction: the same cuts, re-priced at the allocation X has reached, cost several times their exact-base price.
- **B. X's own earlier cuts keep growing.** Damage builds to its late rate only over about 2,048 tokens. Prediction: the re-priced cost stays at its exact-base value, yet quality keeps falling even if no further cut is made.
- **C. Errors compound beyond first order.** Prediction: the re-priced gradient stays the same, but measured damage is larger than the sum of single-unit damages.

Run r3759, which decides between A and B, has not finished: its log shows only START. The open cause is therefore A vs B vs C, and step 3 below settles it.

## 2. Proposal: the gradient re-taken at the allocation the queue has reached

This keeps the gradient's low variance and moves only the point where it is taken.

**Notation**
- Allocation a = (w_u) over 768 state heads and 64 KV units (each KV head's K or V).
- The 32 calibration texts (X's own) are teacher-forced while the model runs with states and KV stored at allocation a.
- The cut being priced is unit u going from w_u to the next lower width w_u⁻.

**What is measured, per text**
- Codec difference at write s: δ_{u,s}(a) = q_{w⁻}(S_{u,s}) − q_{w_u}(S_{u,s}), the real codec with the b, c correction, on the trajectory under a.
- Gradient: g_{t,u,s}(a) = ∂ log p(x_t | x_<t; a) / ∂S_{u,s}, straight-through the codec and back through the recurrence.
- First-order effect on token t: e_t = Σ_{s∈[t−H,t)} ⟨g_{t,u,s}(a), δ_{u,s}(a)⟩, with H = 2,048. H is X's horizon, where 4-bit damage reaches its late rate.
- Price: p_u(a) = max(mean I, mean S²)/2, computed from e_t exactly as X does. The functional is unchanged; only the point a is new.
- Score for the queue: p_u(a)/β_u, where β_u is freed bytes. For KV, β_u is bytes per token times the current length.

**Path and when to re-price** (no constant set by hand)
1. Start at a₀ = 8-bit state with PW and 4-bit KV.
2. Run X's queue offline on the calibration texts at cap ratio ρ up to the target length. This gives the allocation as a function of freed bytes F, a(F).
3. Re-price at the end of the path. If the order of the next cuts changes, bisect the path and re-price at the midpoint. Keep bisecting each segment until its order is stable.
4. Rebuild the path with the new prices and repeat until the set of units cut at F_end stops changing (a fixed point).

**Noise**
- Per-unit standard error σ_u comes from the 32 texts.
- Each refresh shrinks the vector of price changes d by positive-part James–Stein: p̃ = p_prev + (1 − (n−2)σ̄²/‖d‖²)₊ · d.

**How the queue uses it online**
- Whenever memory is full, read the current freed bytes F and interpolate log p̃ linearly between the stored points.
- Lower the lowerable unit with least p̃/β.
- When every unit is at its lowest width, the text ends.

**Cost**
- The only per-text pricing time on record is 185 s (price271f, r3608). That gives about 1.6 GPU-h per point, if it carries over to state gradients at a low-bit allocation; check that first.
- At bisection depth 2 with 2 iterations: about 5 points × 2 × 1.6 ≈ 16 GPU-h per cap ratio, so about 32 GPU-h for .50 and .60.

## 3. Cheapest decisive test (about 2.3 GPU-h, no labels)

1. On calibration text at .50, run X's queue offline to a_mid, the allocation where half of its final state bytes have been freed. This costs only queue time.
2. Price once at a_mid: about 1.6 GPU-h.
3. Read the ratio p_u(a_mid)/p_u(a₀) for the cuts X makes after a_mid.
4. Continue from a_mid to the same F_end two ways: X's order, and the order from the re-taken prices.
5. Measure mean per-token KL against the exact model on 16 held-out calibration-type texts, teacher-forced on the exact model's own generations, out to 2,048 tokens after the last cut. Forward passes only: about 0.6 GPU-h.

**What kills it**
- The confidence interval of the price ratio contains 1. The cause is then B or C, and re-pricing is dead.
- Or the re-taken order's held-out KL is not lower than X's beyond the paired 95 % bootstrap interval over texts.

**Forecast**
- The ratio should be above 1, given the 12× mispricing above; its size is unknown until measured.
- In accuracy, the record leaves only 0–2 points to win within the .50 wall. A full fix moves the wall itself only through the order of the last cuts, so expect gains mostly in held-out damage and in the late blocks at .60.

## 4. Nearest published work and what remains beyond it

- **Gradient price + DP (2610.39931):** taken at the exact model, a static plan.
- **[LampQ](https://arxiv.org/abs/2511.10004):** a Fisher metric, an integer linear program, then iterative bit updates. The abstract does not say whether sensitivity is re-estimated on the quantized model. It covers vision-transformer weights.
- **[IMPQ](https://shanbhag.ece.illinois.edu/publications/IMPQ-ICASSP22.pdf):** re-evaluates sensitivity after each precision reduction, with fine-tuning, on weights.
- **[ScaleBITS](https://arxiv.org/html/2602.17698v1):** progressive sensitivity with greedy search under a global memory budget. It covers weights only.

None of them re-takes a gradient through a recurrence, using the real codec error, along the path of an online queue under a cap during generation. None covers state heads and KV heads in one queue. None has noise shrinkage of the refreshed prices or a fixed-point rule for when to re-price.

**What stands against it:** G-57 ("2비트 기준 모델을 쓰지말라니까? 이미 손상이 많이되서 정보를 얻을수가 없는데") rejected costs measured from a fixed all-2-bit base. Here the base is the allocation the queue is actually in when it decides, and the path starts from exact prices. Still, a_mid is heavily damaged, so the user should confirm this reading of G-57 before the run. G-56 ("state 오차를 반영하는게 더 좋은 모델링 아닌가?") supports it.

**Dropped:** the plan with 48–112 of 128 key rows is pruning and is not used (12-30 05:43).

Requirements:
- 12-26 02:41 (gradient as the natural score; say what fails and repair that): met. The failure is the exact-base operating point, and the repair moves only that.
- 12-26 03:20 (beating the gradient is not the goal; choose the score that fits): met. The proposal stays a gradient, re-taken where the dynamic queue actually is.
- 12-29 17:00 (find a better score, measured to be better): met by the held-out KL test, with its kill rule.
- G-89 and 12-28 21:44 (accuracy never builds the score): met. Prices and the test use only log-probs and KL.
- 12-29 23:41 (no token positions; units are one state head and one KV head's K or V) and G-62 (no groups): met.
- 12-30 05:43 (pruning is no contribution): met. The key-row plan is excluded.
- G-57 (no heavily quantized base): in tension. Only the queue's own reached allocation is used; the user's confirmation is asked.
- G-56 (reflect the other state errors): met by taking the gradient at a.
- 12-28 07:49 (the text ends at the wall): met in the queue rule.
- 12-28 facts ("no hand-set values"): met. Re-pricing points come from bisection on order changes, shrinkage from James–Stein, H = 2,048 from X.
- G-44 / G-50 (no stride 1): met. No stride-1 measurement is used.
