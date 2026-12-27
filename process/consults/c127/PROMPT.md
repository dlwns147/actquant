You are a blind co-author. Read-only. Do not run GPU work. Root: /login2-data/leesangjun/SJ/actquant/rloop. The other author (Claude) writes its own answer apart; you will not see it.

Goal (CHARTER D1): under a FIXED memory, lower the KV cache and the recurrent state dynamically as the output grows, and beat the best static plan that fits and KV-only lowering, at equal measured peak.

On record (experiments/E-0194/plan.md: steps 142, 144, p74 to p76; read144_a.txt, read144_b.txt, read142.txt): the joint arm JK (KV 4 bit and state 8 bit; KV 4 > 3 oldest first; then the state once from 8 bit to the 4.4-bit plan HX1017; then KV 3 > 2) beats KV only by +5.0 on items of 2K to 4K tokens and +9.8 on items of 6K to 10K. What makes the 8-bit stage pay is that its constants (U8h) hold the FORGETTING of HX1017 with its constants HX1017_u2; 8 bit with its own constants loses.

What is missing: HX1017 is HAND-MADE on Qwen3.5-4B, its forgetting law came with it, the switch is all 768 heads at once at a memory event, and nothing here has been done on a second model. So we have a schedule, not yet a method that a reader could apply to another hybrid.

Answer, in at most two pages:
1. A recipe that starts from an unseen hybrid model and gives (a) the target forgetting per head, (b) the constants that hold it at every width, (c) the lowest state plan, (d) the order and times of the downgrades of state heads and KV blocks, using no benchmark answers. Name for each part what is published (with the paper) and what would be ours. Use what is on record about scores that failed here (KL to the original, step 143; mean KL, per-write squares, E32, A2u, the 77 slowest heads: RESEARCH.md).
2. The error model behind it: what is the loss of one more write at width b under a held law, how does it accumulate over the tokens still to come, and how is it put on one scale with a KV block's loss? Give the formula and the assumption most likely to be false.
3. The cheapest test on Qwen3.5-4B that would show that the recipe, not the hand-made plan, earns the gain (arms, items, forecast, what kills it), and the second model you would take and why (which are available: look in /data-store1/leesangjun/SSD/huggingface and /data-store1/leesangjun/SSD/SJ/actquant_rloop/models, names only).
4. The strongest objection to the present win.
