Blind adviser; do not open mine.md here. Read-only; at most 450 words, English.
Setting: Qwen3.5-4B hybrid, fixed memory cap M; a queue lowers state heads (8>..>2 bit) and KV heads (4>3>2) as the output grows; when nothing can go lower the text ends, unfinished = wrong. "Added forgetting" = each write multiplies old state content by a further (1 + a), a < 0. On file: hand-found amounts raise PM-KVQ from 52.5 to 83.8 at 16K .50 and ours by 24 to 34 points at 4K, 8K, nearly all by texts that END sooner, mostly maths; right among ended about unchanged. Published: uniform kappa = 2 on every decay, constant over the text (2611.40077). KL to the original asks for NO forgetting at 8 bit (step 188) and some at 2 to 3 bit (step 186). Closing effects of single heads do not add (steps 22, 44); picking heads by closing raised wrong ends (step 24).
The user (today): added forgetting may be in the method if its amount follows from OUR goal (fixed memory, growing output) by a rule and is not a heuristic.
Files: ../../../experiments/E-0194/log.md (grep "STEP 186", "STEP 188", "step 104", "step 85", "STEP 24"), plan.md first 40 lines.
Questions
1. State the objective and the rule that gives the forgetting amount from it, with every quantity measurable. Should it depend on the memory left (tokens still affordable), on width, or be one constant?
2. What makes this more than tuning kappa on accuracy, and more than 2611.40077? Name the closest published work you know (LLM or control / filtering).
3. The cheapest decisive test (under 4 GPU-h), rival included, with the number that kills it.
4. The strongest reason it will fail.
