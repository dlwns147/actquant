# Facts for round i6 (12-30): where can a better method still come from?
Setting fixed by the user: units = one state head, one KV head's K or V; no token positions, no grouping; KV 4/3/2 bit with ONE KV code in all arms, state 8/6/4/3/2 bit + write queue; caps .50 and .60 of the memory with nothing lowered; one text a memory; no added forgetting, no score from right answers.
X = first-order price max(mean I, mean S^2)/2 (32 texts) for each cut, greedy least damage a freed byte when memory is full.
What was measured about X's score and search:
1. Repeatable: KV 3>2 order between two halves of the texts, Spearman .971.
2. Place where prices are taken (round i5, Codex and Gemini): all KV at 3 or 2 bit instead of 4 (step 275): Spearman .988 / .979; prices grow 1.04 / 1.25 x in sum; queues share .97 to .99 of freed KV bytes; held-out damage under the new prices 0.0 to 1.5 % lower. DEAD by the frozen rule (3 %). The state base was exact throughout; not tested with a lowered one.
3. Units add in first order: (sum S)^2 / sum S^2 = 1.19 [.94, 1.47] for all 64 KV 3>2 cuts, .77 to 1.22 for all 768 state heads: no cross terms large enough for a joint search. Limit: first order only; replayed recall benefits of single KV units on counters did not add up (6 x) and did not repeat between halves of 8 texts.
4. Greedy within 1 % of exact (forecast). Common state / KV rate x .25, 4, 8: level or worse. Weight by need of old content, position, tokens left, learned prices from random sets, stages by tokens left: no gain on held-out texts.
5. Under a cap every order ends at the same token; counting an almost uncut arm (.80) by the tight cap's reach leaves +1.5 / +3.2 / -3.2 points at N4 / N8 / N16 .50 and +1.0 / +1.5 / -1.2 at .60, no interval above 0. Counters .60: X 70.6 = nothing cut 70.6; .50: 63.3.
6. X against rivals: .50 all lengths clearly ahead; .60 level with PM-KVQ on a GGA+PW state of mean 5 bit (75.2 / 75.2, 66.5 / 62.0, 68.5 / 66.0), counters .60 +7.7 [5.1, 10.6].
7. Open in the goal: one model only (Qwen3.5-4B; 9B exact gate passed, no prices); equal MEASURED peak not shown for all arms (ledger bytes used); .60 lead on natural items not shown.
