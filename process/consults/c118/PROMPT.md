You are a research partner. Answer in English, at most 550 words. Records if you want to check: /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/{log,plan}.md, CHARTER.md section 1, RESEARCH.md Now.

The user's goal: under a FIXED runtime memory, adjust the KV cache and the recurrent state dynamically as the output grows, and find our own score / rule for sharing memory between the two. Acceptance: at equal measured peak memory beat the best static plan and KV-only narrowing. The user does not want panels of varied allocations; they want the root cause or a solution, and natural endings judged in groups by how long the uncompressed original needs. No eviction in our method, KV not under 2 bit, long OUTPUT tasks (maths, logic puzzles).

Facts (Qwen3.5-4B: 24 recurrent layers x 32 heads, state 50.3 MB FP32 / 25.2 FP16 / 7 MB at our mix; 8 attention layers, KV 6,656 B a token at 3 bit, 4,608 at 2 bit; exact KV window 8.4 MB):
- 60 MB, 8,192 tokens: KV narrowing alone against KV + state stages: joint - KV only -0.3 [-1.7, 1.1] enforced, -1.1 natural; no gain in any length group. Late narrowing of the state from FP16 to 7 MB: -0.3 [-2.1, 1.4]. 8.5 MB state for less KV: no gain (three ways).
- 48 MB, oldest KV blocks dropped: state precision worth more once KV is gone? interaction -1.2 [-6.1, 3.7]; 8.54 MB state +1.0 [-2.4, 4.4] enforced, -4.6 [-8.8, -0.5] natural. The exact state beats our 7 MB state by only +0.2 to +1.5 enforced, and is WORSE by 6 to 7 naturally (it ends later).
- State at 6 MB collapses (92 -> 18 to 32 on 634 items) with this codec; 1 MB buys 214 tokens of KV.
- A static KV plan that keeps the first 7 to 28 blocks (prompt, first own tokens) at 3 bit is level with lowering when full (70.0 / 70.5).
- An early precise state protects later damage only partly: narrowing at 2K to 6K tokens brings .67 of the usual damage 1K to 2K tokens later.
- Score work: best scored 7 MB plan slips 14.3, hand-made 7.0 (probability lost at sure answer tokens); being tested: measured loss under full-size errors.

Questions: (1) From these numbers, in which regime (length, memory, state-to-KV ratio, model, task) does a joint dynamic allocation have room of at least 3 points over the best KV-only rule, and in which can it not? Use a simple byte and damage model with numbers. (2) If none within the user's setting, say so plainly and what the honest contribution could still be. (3) The single cheapest decisive experiment, no allocation panel. (4) What should be told to the user now?
