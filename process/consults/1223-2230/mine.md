# Mine, before Codex (12-23 22:32)
Finding exit2: plans differ in how the exit chance GROWS with the number of statements of the result, not in how often they state it nor in the exit chance early.
Why the forced replays (4,096 tokens) missed it: the difference opens after the 5th statement, i.e. after about 8,000 tokens. W5S looked best there.
Test: forced replay to full length of texts that FINISHED in the exact model (and in HX1017), under exact, HX1017, W5S, DB7. Per token log p. Quantity: log-likelihood ratio
plan - exact summed over the last segment (last statement -> </think>), against the same sum over earlier statements that did not end. Prediction if the state fails to
accumulate: ratio near 0 at early statements, strongly negative on the exit segment in W5S, near 0 in HX1017; grows with statement order. If ratio is flat with order: the state does
not carry it; it is the path of own text. Localizes the tokens of the decision without a hand-made word list.
Doubt: survivor selection: hard texts stay; exact rises in spite of it. A regex counts statements. Exit within 1,024 tokens of the last statement.
