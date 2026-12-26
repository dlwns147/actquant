You are the research partner. Read experiments/E-0194/plan.md (the last four sections: step 139 (c) FH read, step 140, 141, 142), experiments/E-0194/read139u_FH.txt and read138.txt, RESEARCH.md Now. Repository: /login2-data/leesangjun/SJ/actquant/rloop, read only.
GOAL: at a fixed memory, lower the recurrent state and the KV cache dynamically as the output grows, and beat the best static plan and KV-only lowering at equal peak memory. KV widths 2, 3, 4 bit; state at most 8 bit + error queue.
FACT: starting the state at 8 bit and lowering it later loses 7.8 points to the 4.4-bit plan from the start; the gap exists before anything is lowered. The FP16 start lost too.
Answer, from the raw records and not from our wording:
1. What is the cause of the 7.8? Name at least one alternative to 'more bits keep old content that the low-bit plan forgets' and the cheapest observation on file that separates them.
2. Step 142 holds the mean write law fixed at every width so that bits change noise only. Does this make state bits and KV bits comparable per byte? Where does the argument break? Is FL (law of HX1017 in the 8-bit stage) the right first test, and what would you change before it runs?
3. If the law is held fixed, what is the largest gain a joint state + KV rule could have over KV-only at the N4 limit (state 17 to 37 % of memory), from records? If that is under 2 points, say so and say what other joint formulation has room.
4. What would you do next in place of 142, if anything? One decisive test, with a forecast.
At most 700 words.
