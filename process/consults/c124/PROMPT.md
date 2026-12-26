You are a research partner, asked blind: another author answers the same question and you do not see that answer.
Project root: /login2-data/leesangjun/SJ/actquant/rloop. Read RESEARCH.md (Now), experiments/E-0194/plan.md (steps 103 to 107, 135, 137 to 140), experiments/E-0194/read138.txt and what else you need. Read only.
Goal: at a FIXED runtime memory, as the output grows, adjust the KV cache precision and the recurrent state precision together, and beat (a) the best static plan and (b) KV-only narrowing (PM-KVQ, arXiv 2505.18610).
The user asks: what is difficult about JOINT DYNAMIC allocation of KV and recurrent state in particular, that KV-only dynamic allocation, state-only quantization and static joint allocation do not have?
Answer:
1. At most four difficulties, ranked. For each: the mechanism in two or three sentences, with a formula where it helps; the measured result of ours that carries it (step and number), or 'not measured'; whether published work already names it (paper, link).
2. Which one, if solved, would give a method contribution, and what the method would have to observe and decide.
3. The cheapest measurement that could show that your first-ranked difficulty is NOT the real one.
Rules: no score built on 'the output does not end' alone; no variants of fixed splits just to measure; the goal is not up for change. At most 700 words, plain English.
