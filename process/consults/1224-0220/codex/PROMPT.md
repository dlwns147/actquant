You are a research partner. English, at most 850 words. Use web search for prior work. Nothing is decided; my view exists and is not shown. This is a SIDE question from the user, beside a running root-cause study: "At a FIXED memory budget the number of tokens keeps growing, so we should consider an allocation that shrinks the recurrent state and the KV cache step by step during generation. Do our results say this is possible? Can it be put into the search / selection?"
SETTING. Qwen3.5-4B hybrid, W4 fixed: 24 Gated DeltaNet layers (768 state heads 128 x 128, re-quantized after every token) + 8 full-attention layers (KIVI g128 KV). Long output (MATH, ZebraLogic), cap 16,384 tokens.
MEMORY per sequence: KV 8,704 / 6,656 / 4,608 B per token at 4 / 3 / 2 bit; packed KV ring 8.4 MB; state FP32 50.3 MB, FP16 25.2 MB, best compressed plan 7 MB (per-head widths 2-8 bit). At 16,384 tokens: S7/KV3 124.4 MB, FP16/KV2 109.1, S7/KV2 90.9, FP16/KV3 142.6; S7/KV3 = FP16/KV2 at about 8,870 tokens.
RECORDS (older codec GGA+PW unless said)
R1. 120 hard MATH, one seed: KV4 -> KV2 at 8K tokens 43.3 %, static KV2 32.5, static KV4 45.8; same per-sequence KV peak as KV2 (+10.8 [3.3, 18.3]).
R2. 556 MATH items of 8-16K tokens, 3 seeds, equal reservation 144.8 MB: static KV3 + 5.8-bit state 52.7 %, static KV2 + FP32 state 43.0, progressive KV 16 -> 8 -> 4 -> 2 + FP32 state 60.3, KV3 with FP32 state then 5.8-bit state at the reservation ("late switch") 60.7, both combined 55.3. Late switch minus progressive KV +0.4 [-2.0, 2.8].
R3. A search front used as a ladder (one DP on per-unit JSD costs at each length, widths only fall, KV and state together; 11 steps at 96 MB, 9 at 128 MB): 70.0 % / 78.6 %, against the 2-stage late switch 78.9 / 82.2 and best static 78.1 / 81.4 (120 items x 3 seeds, SE about 2). It lost already on SHORT texts, before its first switch: its stage 0 was not harmless.
R4. New codec (read-shaped rounding), 634 items, one seed: S7/KV3 89.6, S7/KV2 84.2, FP16/KV2 86.6, exact 92.4. KV2 against KV3 on MATH -17.1 [-26.1, -8.0].
R5. Handover at 6,144 tokens on 296 open maths texts between two equal-byte state plans W (bad) and H (good), state x later writes, finished %: W/W 9.1, H/W 19.9, W/H 28.4, H/H 30.4: 70 % of the gap is made by LATER writes; a state starting bad is repaired by good later writes.
R6. Root cause so far: at 3-4 bit a token's change is 5-20 times smaller than the grid step and is lost (the bad plan stops finishing); 2-bit heads lose 4 % of old content per write; which heads lose what matters; mean output error (JSD / KL) ranks plans wrongly.
CONSTRAINTS. Benchmark-free costs; KL / JSD variants are excluded as a new allocation metric; hardware-friendly; nearest prior must be named (e.g. PM-KVQ 2505.18610: progressive KV for long CoT).
QUESTIONS
1. Is it possible and worth it on these results? Separate KV from state. Where is the likely gain, and where not?
2. In what ORDER should KV and state shrink as tokens grow? Use the memory arithmetic and R5 / R6.
3. Can the search carry it? Write the optimisation problem: variables, constraint at every length, objective, how unknown output length enters, how a switch itself is charged, and an algorithm. What must a per-head / per-layer cost supply that ours does not yet?
4. Why did the ladder R3 fail, and what must change?
5. Nearest published work (KV over time, hybrid state + KV, budgets that change with length), with links; what is left to claim?
6. The cheapest first test at fixed plans already on disk, with a kill condition. And should it start now or after the root cause is settled?
End with a fenced block: POSSIBLE / ORDER / SEARCH FORM / FIRST TEST / WHEN, one line each.
