# E-0191 i2 — the same decision, taken better: a signed first-order price for head widths

No new measurement was run. The idea's score is unknown until one retro-forecast on existing texts is done, and one plan (W5E) already breaks the evidence it rests on.

## 1. Evidence

- **Plan gaps at equal bytes.** At 7 MB the three plans chosen without accuracy score 85.5 (HG7), 82.0 (DB7, GGA Eq. 8) and 80.3 (W5S) on the 634 items. HX1017, kept after accuracy runs, scores 89.6 and exact state 92.4 (facts.md:6-11).
- **Finishing follows the same order.** Deployed finishing is HX1017 47.2, HG7 45.8, DB7 33.8, W5S 30.8, W5E 31.5 (facts.md:27). Finished answers are right in 96-100 % of cases (facts.md:19).
- **The gap runs through the text, not the closing probability.** The other tokens r carry 12.2 [8.8, 15.9] of the 13.5-point closing gap; h carries 1.2 (facts.md:14). The exact reader expects closing on W5S's own text at 0.27 of its rate on HX1017's text (question.md r17).
- **The error is signed.** It is renewed at every write, and reversing the stored error reverses the shift (facts.md:17).
- **The systematic part alone reproduces the gap.** Exact state with only HX1017's per-head write gain closes 53.5 % against 40.8 % with DB7's gain. That is +12.75 [9.25, 16.5] of the deployed 13.5, and more than exact at 47.0 (question.md r48).
- **Yet 87-98 % of the error energy is unsystematic** (facts.md:30). The lowest forced KL (W5E 0.023, W5S 0.028) belongs to the worst finishers (facts.md:10-11).
- **One plan breaks the gain-only account.** Gain-only finishing is 46.2 for W5E, but deployed it is 31.5 (facts.md:31, 27). Deployed minus gain-only is −14.7 for W5E against −3.7 to −7.4 for the other four plans (exact: −3.2).
- **The per-class systematic coefficients are measured tightly.** For HX1017's 2-bit class, g = −0.044 [−0.045, −0.044] (results/step10b.json:60-64).

Literature, both opened:

- [2611.12127](https://arxiv.org/html/2611.12127v1) finds the same on bf16 state. §6 says the failure fits "the effect being caused by bias rather than error magnitude". §8 reports teacher-forced KL ranks head groups differently from their closed-loop effect, and its decay-band rule fails on Qwen3.5-9B. It prices no widths.
- [RTAQ 2611.37751](https://arxiv.org/html/2611.37751v2) App. D.1 drops the first-order term because "the gradient vanishes" near a stationary point of the training loss. It allocates by diagonal Fisher (Eq. 10) and protects experts active at closing positions at rate ≥ 0.8 (Eq. 8).
- A [search](https://arxiv.org/pdf/2602.17698) for a signed first-order allocation price found none.

## 2. Question, then problem

The question in question.md is answered by its own rows: the effect is r, not h, and it is signed. Neither answer prices a width.

The question that changes the allocator is this: **is the plan order fixed by the first-order (mean) response of the free-text law to each head's systematic write coefficients, or by the unsystematic remainder?**

- If first-order: prices are signed and additive, computable without benchmarks, and Eq. 8 is wrong in kind.
- If the remainder: an energy term must stay, and W5E is the witness.

**Problem.** Every benchmark-free criterion tried is non-negative per head and built on error energy. That covers Eq. 8, output error, KL and single-head JSD (facts.md:21).

| Gap, benchmark-free plan to HX1017 | 634 items | Finishing |
|---|---|---|
| DB7 (published criterion) | 7.6 | 13.4 |
| HG7 (ours) | 4.1 | 1.4 |
| HX1017 to exact | 2.8 | — |

The cheapest scorer is 400-run finishing, with a CI half-width of about 4 points (r48). So the gap to the published criterion is measured and well above noise. The gap from HG7 is inside the noise on finishing and can only be shown on the 634 items.

## 3. Hypothesis

**Cause.** Nearest rounding of a recurrently rewritten state has a non-zero conditional mean: old content, decay and new write are each scaled (facts.md:30). An energy price assumes E[e] = 0, so it drops the term that is first-order in the text law and keeps only the second-order one. RTAQ's stationarity argument does not apply: the perturbation is to the state, and the functional is termination, not the training loss. Being signed, the term can help: narrowing layers 7-10, 15, 16 carries +11.0 [7.5, 14.8] of HX1017's 15.3 over W5S (facts.md:31). No non-negative cost can say that.

**Rival.** The unsystematic or thresholded remainder decides. The four-plan agreement would then reflect one scalar (total forgetting in that block), and W5E's −14.7 is the remainder showing.

**Cheapest separating intervention.** Use the existing tools: exact state plus W5E's full linear law (three coefficients, facts.md:33) against exact state plus W5E's residual only, 400 runs each.

- Mine is killed for 2-bit-heavy plans if the residual arm reproduces W5E's deficit and the law arm does not.
- On the HX1017 − DB7 gap my path recovers 12.75 of 13.5.
- The simplest control (block scalar) recovers 11.0 of 15.3 on HX1017 − W5S.

## 4. Idea: signed linear-response prices (one)

**The wrong decision.** Eq. 8 and the residual price give layers 7-10, 15, 16 width because any error there costs. On the 43 early slow heads, where W5E cut update loss from about 60 % to 5 %, they expect a gain; deployed gave +0.75 [−3.0, 4.5] (facts.md:32).

**The rule.**

1. For head h and width w, let θ_h(w) be the three measured coefficient deviations from exact: old content, decay, new write. These come from the one-write replay, with no benchmark.
2. Let F(text) = Σ_t p_exact(`</think>` | x_<t), the exact reader's expected closes. This is continuous, and r17 shows it separates plans.
3. On exact-state free texts of the off-benchmark prompts, compute the price

   b_h(w) = θ_h(w) · E[ Σ_t (F_{>t} − B_t) ∂_θh log p_θ(x_t | x_<t) ] at θ = exact,

   where B_t is the per-position mean of F_{>t}.
4. This takes one forward and one backward pass per text on the gain-parameterised exact engine (the r48 tool). The weights F_{>t} − B_t are constants, so all 768 × 3 derivatives come at once. Backpropagation is truncated at 2,048 tokens, since stored error is forgotten in 500-1,000 (facts.md:17).
5. Plan: the same DP, codec and bytes, maximising Σ_h b_h(w_h).

**Case.** In layers 7-10, 15, 16 Eq. 8's cost is ≥ 0, so it widens them; b_h is positive for narrowing if the block test holds per head, so the DP narrows them and moves the bytes elsewhere.

**Cost.** The 400 exact texts are about 6.4 M tokens. Forward replay is about 1 GPU-h at the recorded 5 min per 128 × 4,096 (facts.md:22); my estimate with the backward pass is ≤ 10 GPU-h. Run time is unchanged: it is a static width table.

**Predicted score.** Incumbents are HX1017 47.2 / 89.6, HG7 45.8 / 85.5 and DB7 33.8 / 82.0 (facts.md). Mine is unknown; measure the retro-forecast first. With each plan's θ, Σ_h b_h must reproduce the gain-only order HX1017 53.5 > HG7 49.5 > exact 47.0 > DB7 40.8 > W5S 38.2 (facts.md:31).

**Retired if:**

- the retro-forecast's HX1017 − DB7 interval includes 0 (the measured gap is 12.75);
- its order is wrong; or
- the DP plan finishes below HG7's 45.8 at 400 runs.

**Simplest control.** Eq. 8 widths with that block uniformly narrowed, and b_h shuffled within layer. If either matches, the per-head sign adds nothing.

**Nearest published.** RTAQ decides which units termination needs by an activation-rate threshold at closing positions and prices the rest by squared error. This prices every unit by the signed derivative of termination on free text, with no threshold and no protected set.

**Overlap with tried.md.**

- **vsp1** (direct estimator too noisy): here the perturbation is three deterministic coefficients per head, not per-token errors, the target is continuous, and r48 shows this path carries 94 %.
- **G-0179 lup1** (a squared price): this is first-order and disagrees in sign with both Eq. 8 and C_w on a feasible pair, which is its open-again condition.
- **cst1** (no sign guarantee): the sign is estimated per head and tested by the retro-forecast.
- **G-52:** this is a gradient of a termination functional with respect to codec coefficients, not GGA's Eq. 8. Whether G-52 allows it is the researcher's reading.
