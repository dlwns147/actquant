# What to do next in E-0194, after step 404

## 1. What the user wants, and what the results show

**What the user wants.** One decision rule of our own, with no hand-set numbers. It says which state head or KV head is lowered next, and when, as the output grows under a fixed memory ("어떻게 점진적으로 낮추느냐가 이 연구의 기여", 12-27; "어떤 기준을 가지고 … 결정", 12-28).

**What the user ruled out:**
- A score built on "the text does not end" (12-26, 12-29).
- Accuracy used anywhere except as the verdict (12-18, 12-28 21:44).
- Hand orders, which count as controls at most (12-27 00:5x, 12-28 03:55).
- The method must also hold on other hybrid models (12-31).

**What is established:**
- Cutting only when memory needs it pays: +2.7 on Qwen, +4.3 on Falcon.
- A falling state pays through reach: +10 over the best fixed width (step 401).
- Our own head price is retired in favour of GGA's.
- Our KV order is not shown better than PM-KVQ's plain layer order (step 396).
- Step 404: Og ties Ol pooled, but the sign flips between cells: 8K +6.25, 4K −6.50. Texts that both arms end are 96–100 % right. So the whole difference is which texts end.

**What the facts leave out:**
- At 4K, Og is a single run; the 8K value is the mean of two runs (Og, Ov).
- The 4K loss rests on 25 maths items (−16 points); puzzles there are −5.1 [−11.4, 1.4].
- The split by length was looked at after the outputs.
- Ol's 5-bit width was picked as the best fixed width in step 401, on these same main cells. So Ol carries a constant chosen by accuracy on the verdict items.
- Ol lowers the state at the prompt, while memory is still free. That is about 5,100 tokens before Og's first cut at 8K, but only about 1,500 at 4K.

## 2. The cause: four competing accounts

- **(a) Noise plus a post-hoc split.** Predicts that Og − Ol at 4K is about 0 on new sampling draws.
- **(b) The state is held lowered when nothing needed the bytes.** State damage grows with the time since a cut: 0.18, 0.36, 0.81 and 1 of the late rate at 64, 256, 1,024 and 2,048 tokens. KV damage is flat from the first token. Ol's needless hold is long at 8K and nearly free at 4K.
  - This fits `curve404.txt`: at 8K the gap opens only after 10,000 tokens, mostly in puzzles (+11.5 by 12,288).
  - It also fits the share of texts cut by full memory: Ol 44.2 % against Og 37.4 %.
  - Steps 393, 398 and 399 measured the value of delay.
- **(c) Once memory is full, Og's exchange rate between state and KV is wrong when few tokens are left.** Og's price judges a state cut by its damage over up to 2,048 tokens. At 4K only about 2,000 tokens remain before the wall, much of it in the low, still-building part of that curve. So Og keeps state bits too high and lowers KV too early. This account predicts the 4K deficit survives even if Ol's state drop is moved to the moment memory first fills.
- **(d) Early forgetting makes texts end sooner.** Against it: among texts both arms end at 4K, Ol uses 1.03 × Og's tokens, so its texts are longer, not shorter.

**Best supported:** (b) at 8K and (c) at 4K. They are one mechanism: a cut costs its damage rate summed over the tokens it will be held, that rate grows with age for the state but not for KV, and our price has no horizon. Account (a) is not excluded: the 4K cell is −6.5 [−13.5, 0.5].

## 3. What follows, and the one test to run first

**The method, if (b) and (c) hold: a horizon price.** At a forced cut at token t, each unit u pays

P_u(t) = c_u · Σ_{τ=1}^{H(t)} ρ_u(τ) / Δbytes_u

- **c_u:** the present per-token price of X (half the squared first-order effect on later log-probs).
- **ρ_u(τ):** for the state, the build-up curve above, interpolated linearly in log τ and equal to 1 beyond 2,048 tokens, all from calibration texts. For KV, ρ = 1.
- **H(t):** tokens left until the wall, from the byte ledger: (cap − bytes if every unit were at its lowest width now) ÷ 2-bit KV bytes per token.
- No constant comes from accuracy. Build this only after the test below.

**The test to run first (step 406).** Qwen3.5-4B, W4, cap .50, the same 404 items (200 × 2 seeds), with the same engine, code, units and reach.
- **Lt:** the same as Ol, except the state goes to the GGA+PW mean-5 plan at the first token where memory is full, not at the prompt. Then KV steps on demand in Og's order, then state heads in Og's order. Run at 4K and 8K with 404's seeds, paired with Og and Ol on file.
- **Og and Ol at 4K on two new sampler seeds.**

**Readings (97.5 % intervals, as in step 404):**

| Result | What it means | What to do next |
|---|---|---|
| Og − Ol at 4K on the new draws ≥ 0 | The reversal was noise | Og stays the method; order tests on the main cells end; work moves to the state code (403, owed 86) and other hybrids |
| Lt − Ol at 8K ≥ +3 above 0, with \|Lt − Og\| < 3 | (b) holds | (b) is dead if the upper end of Lt − Ol is < 3 |
| Lt − Og at 4K (pooled with the new draws) ≥ +3 above 0 | (c) holds | If its upper end is < 3, the 4K gain needs the state low from the prompt. That is the forgetting or start-code account, which the user does not credit to allocation: record it, no change to the method |
| Both (b) and (c) hold | Horizon mechanism confirmed | Build the horizon price; test it against Og and Lt on fresh items at 4K, 8K and 16K |

**M and U.**
- M = 3 points, the project's bar.
- The best of the two arms per cell is 60.5 at 8K and 65.5 at 4K, a mean of 63.0 against Og's 59.75: +3.25 (`read404.txt`).
- That best-per-cell figure is no ceiling, since a horizon price could beat both arms. So U is unknown, and this test is the cheapest way to measure it. If Lt − Og at 4K has an upper end below 3, U is below M and the exchange-rate lever is closed.

## 4. What not to do now, and which decisions were wrong

**Not now:**
- Making Ol the method: its 5-bit width was tuned on these items (G-89), and it is a hand rule.
- More KV price rescaling at 8K or 16K; ×0.25 and ×4 are already done.
- Falcon cap runs.
- Ol at 16K. Run it only if (b) holds; (b) predicts a larger Og − Ol there.

**Wrong decisions:**
- Step 404's frozen bar pooled two cells that a mechanism predicts to have opposite signs (G-38: look at things apart when they differ).
- Its rule "a tie makes the plain rule the method" ignored that the plain rule's constant was tuned on the verdict items.
- The fact "a better choice of cuts can win about 0–2 points within the wall" held for which units are cut, not for when. Step 404 moves about 6 points by when the state falls.

**Owed items:**
- None has to come before the test.
- Owed 2 (equal measured peak) must come before any claim of "better at equal memory".
- Owed 43, 49, 52 and 85 must come before rival rows are reported as the published methods.
- Lost their reason: 22, 25 and 30 (our stored-path head score was retired on 01-01), and 26 (Nemotron is out for answers).

## 5. The questions asked in particular

**What is the method now?** Og stays: it is derived and carries no hand constant. The ablation against Ol stays open.

**What explains the reversal?** The time a state cut is held, at 8K (account b), and a missing horizon in the price once memory is full, at 4K (account c). Noise is not yet excluded.

**Which test comes first?** Step 406 above.

**Nearest published work:**
- **2612.12939** (abstract opened): corrects Fisher importance by each head's memory length against the calibration window. It is computed before generation, does not use the tokens left, and has no KV trade.
- **PM-KVQ:** lowers precision when memory is full, by sensitivity and an integer program; KV only, no horizon.
- **2611.38968:** a uniform joint grid that cuts KV first and keeps state bits.
- **Downshift:** a fixed layer order calibrated offline.

None of them prices a cut by the tokens it will be held. The strongest published method on file for the goal, PM-KVQ on a GGA+PW state, is in the comparison (48.2 / 52.5; Og leads it by +10.6).

Requirements:
- 12-27 17:48 "같이 점진적으로 낮출떄 어떻게 점진적으로 낮추느냐가 이 연구의 기여잖아": the horizon price is a rule for when and which unit falls; Lt is a test arm only.
- 12-28 06:13 "어떤 기준을 가지고 state 와 kv를 낮출지를 결정할 수 있는게 우리 기여점": Ol, a hand order, is not adopted.
- 12-18 20:5x "정답률 자체를 쓰면 벤치마크에 너무 종속적": Ol's accuracy-picked 5-bit width is rejected; the price's constants come from calibration and the byte ledger.
- 12-26 02:57 "출력이 늴어날수록 KV와 state를 동적으로 조절": the price is a function of the tokens left, H(t).
- 12-29 15:1x "망각을 잘해서 정확도를 올리는건 … 분배랑은 상관 없고": if the 4K gain needs an early low state, it is recorded and not credited.
- 12-26 02:44 "출력을 끝내지 못한다 자체로 … 휴리스틱": the price comes from the measured build-up of damage, not from ending.
- 12-16 18:2x "분리해서 볼거는 분리해서": 4K and 8K are read apart.
