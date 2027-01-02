# One proposal: a score that is not closeness of outputs, for WHICH state head or KV head goes down next (contribution 1)
The user asks (2027-01-02 18:10): "왜 기여 1이 여지가 없는 거지 점수 부분은 gradient 나 kl 기반이 끝인가?" Answer it: is it the end, and if not, what exactly is left. Read what you need under /login2-data/leesangjun/SJ/actquant/rloop: experiments/E-0194/{facts55.md,facts56.md,facts57.md,facts58.md,facts59.md}, experiments/E-0194/survey/*.md, experiments/E-0194/results.jsonl (grep, do not load whole), RESEARCH.md 'ROOM' table.
## Setting (fixed by the user)
Hybrid Qwen3.5-4B, W4. Fixed memory; as the text grows single state heads go 8 > 6 > 4 > 3 > 2 bit and single KV heads (K or V) 4 > 3 > 2. Caps .50 and .60, tasks maths, ZebraLogic, KOR logic, counters. No wider menu, no token positions, no shared pool. The score may not use right / wrong labels, nor count how soon a text ends.
## Measured
- At .50 the end is the same for every order: all KV and 617 to 674 of 768 state heads at 2 bit; the order only decides what is low in between. At .60 nothing lowered - method -1.2 [-4.1, 1.8] points.
- Order matters coarsely: shuffled state heads lose 12 [6, 18] points at 8K .50 and 26 to 37 counter lines. Among sensible orders: best of four saved ones, item by item, +0.75 [0.12, 1.50]. Published GGA+PW cost and our gradient price rank heads alike (.97 to .99); ours is not better in answers.
- Away from the queue, 192 heads at 3 bit at equal bytes: layers 18-23 81.9 % right, random 49.4, layers 0-5 14.4, uncut 81.2 (step 235); replayed KL orders eight such sets at .905, our squared gradient price at .05.
- KL misorders write rules: once in 9 has .38 of the KL of every write and 7 points fewer right answers at 8K .50.
- Tried outside closeness: chance of closing the thinking (does not carry from given to free text); entropy rise (fails on whole texts, step 234); agreement of a plan's own two answers (orders plans only by which texts end); time coherence of the read error (dead, 436); checking again after the work is done (only endings move, 437); lost small updates (does not order write rules, 430).
- Named and never run: (a) function of a head found by intervention without labels, e.g. heads that keep field names and the format asked for (98 heads whose lowering took 36.5 puzzle points, step 225); (b) stability of a head's own error recursion under its code; (c) one price for (bits, write rule) together, since a write rule a head is now being built at equal bytes (step 443).
## Wanted, at most 600 words
1. Is it the end? Say which part of 'no room' is shown, which is only not shown.
2. ONE score: what it measures on unlabelled text, its formula with every term defined, how it ranks the next step of a state head and of a KV head in one unit, why KL or a gradient cannot give the same ranking (name two heads or kinds of heads they would order differently).
3. The nearest published score with a link you opened, and what it lacks.
4. The cheapest test that kills it, on files first if possible, with the number that kills it; what gain in answers it could reach and why that is above 3 points or 1.9 counter lines. If you believe none can, say so and prove it from the numbers.
Write only the answer.
