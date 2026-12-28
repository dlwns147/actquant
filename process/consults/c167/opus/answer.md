The short answer is yes, but only under one condition: the score has to compare the cut model's ended answers with the original model's answers when the original has no length limit. If the user counts those answers as labels, a sign-correct label-free score is impossible.

**1. Is it possible?**

Write maths accuracy under length limit L as a product:

A_L(q) = P_q(end ≤ L) · P_q(right | ended)

The facts say ended texts are 97–100 % right everywhere. So the maths gain from W is ΔA ≈ ΔP(end ≤ L): an ending-speed effect. The puzzle loss from V and C is a fall in the second factor (ended-and-right drops from 100 % to 39 % for V).

- **Closeness scores cannot call a cut a gain.** Any closeness score D(p,q) is at least D(p,p) = 0, so its best possible value is "nothing lowered". KL, NLL and state error all fall here, as do signed first-order terms: E_{y~p}[∇ log p] = 0.
- **Scores from the cut model's text alone cannot get the sign right.** Any score built only from q's text without a reference is blind to reward. Swapping R for 1−R leaves the score the same and flips ΔA.
- **The only way out is a reference.** The original lacks the gain only under the length limit, not in content. So the original with no limit, call it p∞, can serve as a reference that needs no labels. Without p∞ it is impossible. A score built from ending alone is banned, and the facts show it would wrongly pass D to 2 on puzzles (−32).

**2. Formula, data, kill check**

For a set of heads h, cut at time t (X's memory-full point), with deployed limit L:

S(h,t) = E_x [ 1{q ends ≤ L} · π_q(a∞(x) | x, y_q) ] − E_x [ 1{p ends ≤ L} · π_p(a∞(x) | x, y_p) ]

- a∞(x) is p∞'s final answer string.
- π_q(a∞ | x, y_q) is the probability the cut model, after its own ended trace y_q, puts on that answer string.
- There are no labels or grading, no weight between the two factors, and L is the deployment limit, not a set threshold.
- Texts: the 200 calibration prompts without their answers, with paired seeds.
- Cost: screen with X's price first, then test single heads. That is about 30–40 GPU-hours.

**Check on file now:** use the items where the "nothing lowered" run ended within its +8,192 tokens, and compute the agreement factor for groups A, B, C, D, W and V. Forecast:
- W: agreement ≈ 1, score positive on maths.
- V and C: agreement ≈ 0.4–0.55 on puzzles, score negative.
- D to 2: positive on maths, negative on puzzles.
- A and B: about 0.

**Full check:** extend the "nothing lowered" runs to the context limit to get p∞.

**Kill rules:**
- The sign is wrong for any of these cells: W maths, V puzzles, C to 2 on puzzles, D to 2 on maths or on puzzles.
- Spearman correlation over the 18 cells (9 cuts × 2 sets) is not above 0 at 95 %.
- p∞ ends on fewer than about 80 % of maths items. Then S collapses into an ending-only score, which is banned.

Forecast: the signs pass (ρ ≈ 0.8). But I give only about 55 % odds that p∞ ends often enough on maths, since an exact 16-bit state gets 29 points fewer maths right than a good plan, which suggests the original loops. Be honest in the paper that p∞ works as a stand-in teacher.

**3. If the user rejects p∞**

Then say plainly that no label-free score can call W a gain. The strongest honest contribution left is search plus timing: X's price, which ranks harm correctly, plus memory-full timing, plus "W at 2 bit from the first token" as a found result, not a predicted one. It must show, against PM-KVQ on the best fixed GGA+PW state:
- **.50, 4K and 8K:** X beats every GGA+PW mean (4K: 64.2 vs 47.8; 8K: 58.2 vs 45.5) with 95 % intervals apart.
- **.60, 4K:** break the tie, 75.2 vs 75.2 at mean 5.
- **.60, 8K:** settle the open cell, 66.5 vs 62.0 at mean 5.
- **Puzzles:** W from the start must not cost puzzles at either budget.
- **Reporting:** give 4K and 8K separately, and give maths and puzzles separately.

**4. Nearest papers**
- [Which Heads Matter for Reasoning? RLKV](https://arxiv.org/abs/2510.08525): head-level choice, but it uses an RL reward, which is the line the user forbids.
- [R-KV](https://arxiv.org/pdf/2505.24133): compression beats the full cache (105 %) on reasoning.
- [Hold Onto That Thought](https://arxiv.org/html/2512.12008v1): eviction sometimes beats the full cache, and the lengths of reasoning texts change under compression.
