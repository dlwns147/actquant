You are a research partner, asked blind: another author answers the same question and you do not see that answer.
Project root: /login2-data/leesangjun/SJ/actquant/rloop. Read only. Read RESEARCH.md (Now), experiments/E-0194/plan.md (steps 99 to 140), process/derivations/joint1/draft1.md, experiments/E-0194/read138.txt, process/consults/c124/answer.md.
Goal: at a FIXED runtime memory, as the output grows, adjust KV cache precision and recurrent state precision together and beat the best static plan and KV-only narrowing (PM-KVQ, arXiv 2505.18610). Ceiling of the state: 8 bit + PW queue (GGA + PW, arXiv 2610.39931).
The user's complaint: 'there is no important finding or difficulty, to which we then propose this as the solution'. He is right: we have measurements, no chain.
Give ONE chain, the strongest our records carry:
1. FINDING: a measured fact of ours that is specific to KV + recurrent state under a growing output (step, number, limit). Not something published; name the nearest paper.
2. DIFFICULTY: why the published ways to choose widths (error size or gradient x error at one point in time, one static plan, layer-wise halving when full) must fail because of it. As mathematics: a short error model of the two memories over time (state: recurrence with rounding at every write; KV: rounded once, read by later attention).
3. SOLUTION: the rule that follows from that model: what is observed, what is lowered next when memory is full (which KV blocks, which state heads, in which order), and what it computes without benchmark accuracy.
4. A quantitative prediction that no published rule makes, and the cheapest test on fixed texts (at most 2 GPU-h) that would kill the chain.
5. What in our own records speaks against it. Be hard here.
Rules: not built on 'the output does not end' alone; no variants of fixed splits; not a small tweak of PM-KVQ. At most 700 words, plain English.
