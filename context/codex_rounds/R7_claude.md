# Round 7 — Claude (written before reading R7_codex.md)
Question: if the metric problem is not solved, how should we believe search results and how should we select?

## A. What a search result can be trusted for (scoped claims, each measurable)
1. FILTER, not SELECTOR. J is reliable at large gaps: across budgets, and between configs whose ln J differs by much more than its noise (~0.02-0.03). A search result is therefore evidence that the pick lies in the J-near-optimal set S_b = {c : ln J(c) <= min ln J + delta}. It is NOT evidence about the order inside S_b. Claim to test: the verdict of a random member of S_b exceeds the verdict of a random feasible config by much more than the spread inside S_b.
2. The trustworthy object is therefore the SET plus its spread, not the argmin: report per budget (and per task family) the range of verdict outcomes over S_b. If the spread is small, the pick is fine whatever we choose; if large, J-argmin is a coin flip among the set and we should say so.
3. Where the record says the spread is real (MAD 11-29: equal-J pairs differ only at <= 5.155 and only along weights-vs-cache; today: task trades such as json_kv +19 vs qasper -10 at 4.548), the "best" config is not defined without task weights: the difference is a trade, not an error of J.

## B. Selecting when candidates are indistinguishable (decision theory)
- Under exchangeability of S_b members given all non-verdict information, every rule has the same expected regret (Bayes: the posterior mean utility is equal). So a principled rule only changes the pick if it brings NEW information or a different loss function.
- Observation: the two candidate sources of new information are (i) calibration-family benchmarks disjoint from the verdict (LongBench-E, RULER, our earlier dev pools) and (ii) the deployment task mix.
- Research gap: compression allocation papers select one config by proxy argmin and report the winner (EvoPress 2410.14649, AMQ 2509.12019); none report the proxy's indifference set or the decision value of extra dev evaluation inside it.
- Hypothesis (value-of-information selection): evaluate the members of S_b on a disjoint calibration-family dev set and pick the dev winner only if its lead over the J-argmin exceeds the dev noise (paired bootstrap, pre-registered alpha); otherwise keep the J-argmin. Under a normal-normal model the expected gain is sigma_between^2 / sqrt(sigma_between^2 + sigma_dev^2) times the expected max of |S_b| normals; it is ~0 when the true spread sigma_between is small, and the rule then reduces to J.
- Falsification: on the 40-config panel, dev-chosen picks must beat J-argmin on the verdict at >= 3 of 4 budgets with no family losing more than 2 points; prediction committed: gain only at 4.548 / 5.155 (the low budgets where MAD saw real spread), ~0 at 5.357 / 5.762.
- Known problem (record): calibration-family accuracy agreed with the verdict at only 2 of 4 knapsack cells (11-26), and the M_pool price learned on calibration families did not transfer (6/11 vs J 7/11). So dev information may be the WRONG information; then the honest answer is that selection inside S_b cannot be improved without the deployment mix, and we report the set.
- Minimal PoC: zero GPU for the trust part (panel_trust.py on existing verdicts); for selection, dev outputs on calibration families exist for part of the panel only; cost = LongBench-E 4 tasks x |S_b| configs.

## C. Self-criticism
- delta (0.03) is a noise estimate, not a tuned constant, but its estimate itself is noisy; the set should come from a paired bootstrap over documents of ln J differences, not a fixed number.
- "Report the set" can sound like avoiding a decision. The decision is still made (J-argmin by default); the set is the uncertainty statement attached to it.
- The selection rule is close to "selection-only variants", which the record closed as METHOD proposals. Here it is an answer to the user's question about trust, and its falsifier is stated.

## D. Data computed before reading Codex (tests/analysis/panel_trust.py, out/actquant/cpu/ptrust_1686457.out; HELMET-50 + LongBench-16K macro, 8 families, vs s0le)
The panel is 8-12 principled picks per budget (other metrics' argmins, knapsack variants, grid, genome search), not random configs.
| budget | n | s0le rank | best of panel (macro vs s0le) | J-indistinguishable set (ln J within 0.03) and its macro spread |
|---|---|---|---|---|
| 4.548 | 8 | 1 | s0le itself | s0le, sgap: -2.54..0 |
| 5.155 | 12 | 6 | knapsack +1.28 (every family >= 0) | s0le, grid: -1.40..0 |
| 5.357 | 9 | 2 | knapJ +0.09 | s0le, selm_prbf, rjsd: -0.32..0 |
| 5.762 | 11 | 5 | knapsack +1.07 (ICL +5.6, RAG +2.0, rerank -2.4) | 5 configs: -0.79..+0.23 |
Reading: the J-argmin's regret against the best of ~10 principled alternatives is 0 / 1.28 / 0.09 / 1.07 macro points. Inside the J-indistinguishable set, s0le is never beaten by more than 0.23. So the trustworthy statement is "J-search picks the best or near-best of what J can see; the remaining 1-1.3 point regret at 5.155 / 5.762 is in configs J places 0.04-0.06 ln J WORSE (outside the set)". At 4.548 the family spread is huge (Recall -40..+14 from one task, json_kv), so the macro there is decided by one task.
Consequence for B: VOI selection inside the indistinguishable set would gain at most 0.23 on this panel; the regret lives OUTSIDE the set, where J is confidently wrong at small gaps (0.04-0.06). So my B hypothesis is already weakened by my own data: the problem is not indistinguishability but a systematic J bias of ~0.05 ln J against the knapsack's allocation type at two budgets.
