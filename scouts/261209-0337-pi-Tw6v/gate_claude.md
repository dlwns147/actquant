# Gate review: K1 (one candidate)

**Recommendation: REJECT K1 (class: incremental).** The test it registers beats only rivals that are already known to lose, and the rival that actually matters is not in the win rule. When I work out what that rival predicts, K1 most likely loses to it.

## K1: a 16-head copy-margin score as a ranker for copy-heavy tasks

**Nearest published results**
- **Retrieval heads** (Wu et al. 2024, arXiv:2404.15574): fewer than 5% of heads do the copy-paste retrieval, and masking them breaks needle retrieval.
- **RazorAttention** (arXiv:2407.15891) and **DuoAttention** (arXiv:2410.10819): give retrieval heads a full KV cache and compress the rest.
- **HeadKV** (arXiv:2410.19258): allocates KV budget per head by retrieval-and-reasoning importance.

Taken together, the field already holds that a few retrieval heads carry copying and that allocation should protect them. K1's "allocation should protect those groups' weights and cache jointly" adds only the weight half. E-0056 (not yet audited) already tests that half as C-0148.

**Nearest internal records**
- **C-0148 / E-0056:** where copy divergences come from (weights vs cache, selected vs random heads). That is a different estimand, so this is not a MERGE.
- **G-0005:** an output-level copy-confidence score on the correct K-cache path "still failed the ordering". This is the closest metric the project has already buried. K1 differs from it only by narrowing the readout to 16 heads.
- **G-0167 / C-0144:** a byte-matched key subspace recovers at most 0.26 of divergences.

**Strongest case against**

1. **The rivals are weak (`strawman-rival`).**
   - The main contrast, S_sel minus S_ctrl, only shows that the selected heads carry more signal than random ones. E-0056 already shows that: 0.485 vs 0.215 recovery.
   - Whole-model prose JSD is out of scope (a J variant) and already fails about 100 times over. Beating it decides nothing.
   - The rival that matters, now that §2a allows task-format inputs, is the output-level copy score: the gold-minus-best-distractor log-prob margin on the same copy-format prompts, from the same compressed forward pass. It is not in the win rule. The "all-heads attention margin" in its place is a different, weaker quantity.

2. **That missing rival should win, and this can be worked out without new data.**
   - The 16 groups recover 0.48 of divergences, and restoring all W_q/W_k recovers 0.64. So by K1's own evidence, roughly half of the events that flip json_kv arise outside the 16 heads.
   - The output margin includes those events. The head-local margin is blind to them by construction.
   - A score taken upstream of the outcome beats the outcome only when the outcome is noisier. A continuous log-prob margin on 50 prompts is not obviously noisier than a continuous attention-logit margin on the same prompts.
   - K1 dropped its own cost advantage ("both scores need a compressed forward pass"), so it has to win on accuracy alone. Nothing in the mechanism predicts it would.

3. **The win rule protects against a bad outcome (`cannot-fail` in part).**
   - Suppose S_sel beats S_ctrl, JSD and total key error, but loses to the output-level copy margin. K1 still "wins", yet the action would be to use the output-level score.
   - Suppose instead the localization carries no ranking signal. The action is the same: use a copy-format output score.
   - Neither outcome changes what the project builds.

4. **The scope is one task (`split` toward T-1).** It covers json_kv and "other exact-copy tasks" on one model. G-0141 shows json_kv is exactly where the knapsack already wins by a wide margin (+19 at 4.548). A ranker for json_kv alone does not move the 8-family macro that §7 judges.

5. **Precision is marginal.**
   - There are 20 configurations per budget. The standard error of a Spearman correlation at n=20 is about 0.2, so a difference of ≥0.2 with a positive bootstrap lower bound at both budgets is unlikely to resolve, even with S_sel and S_ctrl paired.
   - Reusing E-0022's archived json_kv scores also adds item-level noise of several points per configuration.
   - K1's own feasibility pre-check admits this, but it is a secondary problem next to points 1–3.

**If it wins:** "Attention margins at retrieval heads rank W+KV configurations on copy tasks better than random heads or whole-model JSD." Given DuoAttention, RazorAttention and HeadKV, a main-venue reviewer would call that incremental. **If it loses:** nothing changes, and the project uses a copy-format output score either way.

**What would make it worth a claim:** a question where the head-local score is predicted to beat the output-level copy margin on the same prompts, with a stated reason that the output margin is the noisier or more biased reader. For example: the output margin saturates on easy prompts while the head margin still erodes before a flip, so the head margin leads the output margin under compression. That would need its own mechanism and a fresh proposal, not this one revised.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "strawman-rival", parent: "", nearest: "Wu et al. 2024 retrieval heads (arXiv:2404.15574); DuoAttention (arXiv:2410.10819); RazorAttention (arXiv:2407.15891); HeadKV (arXiv:2410.19258); C-0148 / E-0056; G-0005 (output-level copy confidence failed ordering); G-0167 / C-0144; G-0141", reason: "The registered rivals (random 16 heads, prose JSD, total key error, all-heads attention margin) are already known or bound to lose; the decision-relevant rival, the output-level gold-minus-distractor copy margin on the same copy-format prompts and the same forward pass, is absent from the win rule. By K1's own E-0056 numbers (0.48 recovery for the 16 groups vs 0.64 for all W_q/W_k), about half of copy flips arise outside the 16 heads, so the head-local score misses variance the output margin captures. With the cost advantage dropped, nothing predicts it ranks better. Every outcome leads to the same action (use a copy-format output score). Scope is one task where the knapsack already wins, and the field already holds that retrieval heads carry copying and should be protected.", contribution: "If it wins: retrieval-head attention margins rank W+KV configurations on copy tasks better than random heads or prose JSD, which is incremental given DuoAttention / HeadKV and does not show the head-local readout beats the task's own output margin."}
```
