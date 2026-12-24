## 1. Why C9 falls short, ranked

1. **Noise hurts more in the heads C9 exposes.** Step 4a found that protecting 84 heads bought 7.5 points, while protecting 407 others bought 6.2. Head identity matters enormously. C9 changes 151 widths relative to HX1017. Its total noise is actually lower (183.5 versus 190.0), and noise in the 84 is only 5% higher. That weakens the simplest noise explanation but leaves sensitivity within each group uncontrolled.

2. **The summed effects overvalue C9’s choices.** Head (17,28) contributes 2.14 of the predicted 5.82 points separating C9 and D9, yet changing it alone bought 0.2 points in DB7. Step 14 found both leading heads individually dispensable. Against this, step 4b found almost identical gains from the 22 heads in two backgrounds, and step 9e predicted L22 and S77 well.

3. **Optimizing E selected estimation errors.** C9 was constructed using just 74 texts, including 32 selected for high closing probability. Its total predicted advantage over HX1017 is only 0.26 points. The two text halves agree on C9 versus D9, but neither independently tests C9 versus HX1017.

4. **The mean write laws change with allocation.** C9 borrows laws measured under other plans. However, the 399 shared forgetting heads in HX1017 and DB7 had loss correlation 0.99. Large changes seem less likely.

5. **HX1017 benefited from accuracy selection.** Its layer range was selected retrospectively. But HG7 also closes at 45.8%, and the independent intervention on HX1017’s 22 heads bought 14 points. Pure luck seems unlikely.

## 2. One experiment

Run exact state with each plan’s **full, independently measured mean write law**, removing residual noise. Keep allocations, prompts, seeds and decoding fixed. Reuse both existing codec arms. Cost 2.8 GPU-hours.

Freeze these forecasts for HX1017 minus C9 in closing points.

| Explanation | Noiseless gap |
|---|---:|
| Harmful noise placement | 0–3 |
| Nonadditivity | 8–12 |
| Selection on E | 6–11 |
| Changed write laws | 8–12 |
| HX1017 selection luck | 0–4 if codec-specific |

Freeze the primary contrast as 11 minus the noiseless gap, with paired prompt bootstrap. Attribute most of the gap to residual codec effects if this contrast exceeds 5.5 with its CI above zero. Attribute most to mean-law effects if the noiseless gap passes the same rule. Otherwise leave open.

This separates the main alternatives. It cannot uniquely distinguish all five explanations.

## 3. Tell the user

Selective forgetting demonstrably helps the model finish, but it explains only part of what makes HX1017 successful, and our prediction still misses an 11-point advantage over C9.