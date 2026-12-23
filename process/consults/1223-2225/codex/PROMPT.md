You are a research partner. Answer in English, at most 900 words. Read the file cases.txt in this folder WHOLE (12 cases) before answering. We have not decided anything and I do not tell you my own reading.

SETTING. Qwen3.5-4B hybrid (24 Gated DeltaNet layers x 32 heads, recurrent state 128 x 128 per head, S <- a (I - b k k^T) S + b k v^T; every 4th layer full attention with a 3-bit KV cache over the whole text). The recurrent state is re-quantized after every token, 2-8 bit per head. Two width plans with equal bytes: A = W5S (lowest replayed output error), B = HX1017 (best accuracy). Plan A wrote the first 6,144 tokens of a maths solution. Then A went on, or B read the same text from its start and went on (its own state, same weights, same text). Of 296 such texts, A finishes right 6.1 %, B 17.9 %; unfinished at 16,384: A 89.9 %, B 72.6 %. B on its own open texts: 14.9 % right.
cases.txt: 12 random cases of the 32 where B finished right and A did not finish. (Cases are chosen by outcome: remember the selection.) The full-attention layers can still see the whole text in both plans.
Compared with B, plan A gives 189 heads more bits (mostly layers 5-16) and 106 heads fewer (mostly layers 1-6). A's heads lose old content least and slow their updates (lost decay and lost new writes) most.

QUESTIONS
1. Case by case (one line each): what state of progress is the solution in at the switch (answer already found? checked? something open?), what does A do after it, what does B do? Quote a few decisive words.
2. The common pattern, with counts out of 12, and the cases that do not fit.
3. What must be missing, stale or wrong in A's running state for this behaviour, given that the attention layers still see the text? Give two rival explanations and the prediction on which they differ.
4. The cheapest decisive test of these rivals (state exchange, injected text such as 'the answer has been verified', exact state for some tokens, forced replay with probabilities; about 0.35 GPU-h per 200 continuations of 10,000 tokens). Say what outcome would kill each.
5. Nearest published work on this behaviour (re-checking a found answer without ending) with links, and what it says about the cause.
