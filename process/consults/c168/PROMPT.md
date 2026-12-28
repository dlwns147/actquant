Round 7 of a joint proposal (Codex, Gemini, Claude Opus, Claude Fable, the lead). The user: "propose a solution that rests on a root-cause analysis of what makes answers right or wrong, not on accuracy alone but on tokens, logits and everything else". Read facts.md whole, above all its last part (TOKEN AND LOGIT READ). Do not open mine.md. Rules as before: no right / wrong labels in the score, no added forgetting, no hand-set threshold, no score made only from 'the text does not end', single heads, nothing from benchmark items, not two published methods put together.
At most 550 words:
1. ROOT CAUSE of the loss of solving and of exact wording, in state equations: which read of the state fails, at which tokens, why it does not show in one step but builds up, why X's mean price misses it.
2. THE SCORE that follows: exact formula per head and width, label-free, on which texts; how KV heads get the same score; how the queue uses it.
3. The cheapest decisive test on given texts (at most 2 GPU-hours; a replay that stores per-token logits for the 7 known cuts is possible): what must separate W at 2 bit and D at 3 bit from V, C, D at 2 bit; kill number; your forecast.
4. What the maths side (re-checking that does not stop) should do in the method, if anything.
5. Nearest one to three papers with links; is it ours?
