Facts read and nearest work searched; here is my round-4 answer.

## 1. Root cause
A write at width b multiplies a head's retention by (1−ε_b), so a cut deletes content by age, not by amount. Content of age k goes from λ_h^k to (λ_h(1−ε_b))^k, a loss of

Δ_h(k;b) = λ_h^k·[1−(1−ε_b)^k].

The free-running model over-persists, so every loss of recent content raises the chance to commit. Harm arises only where content older than the new horizon is still read. That content exists only in slow heads (half life 72 → 13), and only puzzles re-read it; maths re-reads its results from the text. Fast heads (5.6 → 4.1) hold nothing old, so they show only the gain.

**Refuter:** on the 421, run a leak-only arm (8-bit codes, retention × (1−ε_2), diagnosis only) against a noise-only arm (2-bit, leak compensated). If noise-only carries the +14 / +11, this is wrong.

## 2. Method: signed age kernel
- **Per-head quantity:** from 8-bit law replay on calibration texts, each head gets λ_h, ε_{h,b} and so Δ_h(k;b) for b = 6, 4, 3, 2. No generation is needed.
- **Value:** v_h(b) = p_h · Σ_k w(k)·Δ_h(k;b), where p_h is X's existing unsigned price and w(k) is one signed curve over log-age bins.
- **Fitting w:** regress Δlogit(correct close) from paired free forks on calibration maths and puzzles, with arms being half-life bands found by halving. This is fitted on correctness, not on ending.
- **When:** a cut whose v has a positive lower bound in both calibration families is taken at once. All others wait for full memory.
- **One queue:** at full memory, cut the unit with the smallest −v_u/Δbytes_u(t). KV units have no age term; their v is p_u·w_KV per width, from the same forks (measured negative).
- **Why more than decay-weighted bits:** published work uses half life to say how long noise persists, unsigned and static. Here it is the age of the content the cut deletes, with a sign measured in closed loop, and it sets the timing.

## 3. Is it ours?
The claim is thin: if w(k) reduces to "fast first", it is X's order moved earlier. What is ours is the signed closed-loop kernel and the sign-triggered timing.
- [Lotfi et al. 2606.00206](https://arxiv.org/abs/2606.00206): weight quantization lengthens reasoning, fixed by a marker-logit penalty. It has no per-unit sign and no state.
- [STEPQuant 2609.38169](https://arxiv.org/pdf/2609.38169): persistence × readout sensitivity. It is unsigned and static, and cannot say that a cut helps.
- [ThinKV 2510.01290](https://arxiv.org/abs/2510.01290): notes length inflation and mitigates it by eviction. KV only.

## 4. Forecast and tests
**55-head fork:** sparing the known 55 gives puzzles about 22 (range 12–35); sparing the control 55 gives about 7. So harm is partly carried by few heads but not rescued. Maths stays at 55–62 in both. Half life alone is therefore not enough, which is why p_h stays in the value.

**Next test (≤3 GPU-h):** 100 + 100 calibration texts, forks at token 0 and 6,144, nothing lowered against the 421 fastest by half life to 2 bit.
- **Kill:** pooled gain at 6,144 below +5, or either family below −3 at token 0.
- **Prediction:** +9 maths / +7 puzzles at 6,144; +2 [−2, +6] at token 0.

**Accuracy test at .50:** X against X with the v-queue at 4K / 8K / 16K, 200 items × 2 seeds. Controls are the same cuts forced to wait for full memory, and a random 421 at once.

## 5. Expected gain over X at .50
| Length | Gain (points) |
|---|---|
| 4K | +0.5 to +1.5 |
| 8K | +1 to +3 |
| 16K | +2 to +5 |

The gain comes only from texts closing correctly before the wall, because the 421 are cut from token 0 instead of at .36–.56 of the limit. The wall's bytes do not change.

Confidence is about 35 % for more than +2 at 16K. The weakest point is that the gain was measured only at token 6,144 on texts selected as long-running. At token 0 it may vanish or hurt short texts, as V did.

Sources:
- [Quantized Reasoning Models Think They Need to Think Longer (2606.00206)](https://arxiv.org/abs/2606.00206)
- [STEPQuant (2609.38169)](https://arxiv.org/pdf/2609.38169)
- [ThinKV (2510.01290)](https://arxiv.org/abs/2510.01290)
