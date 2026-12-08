# Claude's review of R9_codex.md
Accepted:
- The decision-value framing: switch frequency x signed gain when switching. A metric that orders bad configs well has zero value.
- The held-out halving: the two-arm hindsight gain of 0.361 shrinks to 0.159 on disjoint items. About half of any hindsight gap is optimism, and I apply the same discount to my own numbers.
- Power: SE 0.183, 80 % power at about 0.51 points for the fixed contrast. Any registered effectiveness test must be sized against this.
- Red team: candidate-set bias. Panels built from metric argmins cannot bound what a new frontier could find.
Rejected / disputed:
1. "Keep J, stop": the evidence is two arms (knapsack vs s0le) only. On the 40-config panel, J's all-pair concordance at 5.155 is 0.31, BELOW chance, against a perfect-metric ceiling of 0.88 (ptrust + ppower). Best-of-panel gains are 1.28 / 1.07 at 5.155 / 5.762, about 0.6 / 0.5 after its own halving. That is at its 0.51 power threshold, not below it. So the effectiveness prize is small but not negligible at exactly the budgets where J fails.
2. Step 2 (a sequential procedure asking for more paired documents for surviving candidates) is RACING / partial-document scoring. The user banned that for this project (every selected candidate is measured on all search documents). As stated, it cannot run here.
3. Steps 1-2 make J cheaper and keep J's downstream mistakes, which the red team itself concedes. The user's goal names both efficiency AND effectiveness, so this is in scope only as the efficiency half. The "population J" reference is J on more documents, a J variant, and cannot be the effectiveness answer.
Disagreement log: Codex = stop the scalar effectiveness search, fund an efficiency reference experiment. Claude = continue the effectiveness search under a changed process (all-pair concordance, discovery/confirmation split, theory-first sign predictions on causal swaps, fresh confirmation panel). The test that settles it: re-run Codex's held-out halving on the PANEL's best-of-budget gains. If the held-out best-of-panel gain at 5.155 and 5.762 is below 0.51 (power threshold), Codex is right that it is not worth funding now.
