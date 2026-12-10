# Candidates (batch 261210-0305-pi-dense-FAEp; order random; source hidden)

## K1
- title: Do W + KV allocations chosen and judged on short answers keep their order when a dense model has to reason for thousands of tokens?
- frontier_row: goal 2 rows 2 and 5 (MultiAlloc: rankings reverse between workloads; PM-KVQ: long decode, weights fixed) and goal 3 open point (per-task ranking within a cap)
- new_since_rejection: not PM-KVQ, length prediction or a margin score. New observation E-0076 (audited, hybrid 4B): three 3-bit weight builds rank AutoRound .840 > clip .823 > GPTQ .750 on short answers and clip .740 > AutoRound .463 > GPTQ .237 on 16K thinking. Nobody has checked this for joint W + KV allocations at equal memory.
- root_question: Knapsack, grid and every score in this project (J, dNLL on 2-8K text, HELMET verdicts) see long INPUT and short OUTPUT. In long generation the model reads its own quantized cache and weights thousands of times, and bits on W and on KV may be worth different amounts. If the order reverses inside one memory cap, knapsack's lead over grid and over other allocations is a property of short answers, and the allocation must be searched on long generation.
- contribution: Reversal: a search method that beats knapsack and grid on long reasoning at equal memory becomes reachable (the incumbent was tuned for another regime), plus the reason: which axis (W or KV) the long regime revalues. No reversal: the short-answer verdicts transfer, so cheap short benchmarks suffice for dense allocation, closing a doubt over every dense result so far.
- source_type: pi (user 2026-12-10: dense must not be left out; long-generation tasks)
- thesis: T-1 / T-3
- hypothesis: on Qwen3-8B at one equal-memory cap, trading memory from KV to W (e.g. W4 + KV2-heavy vs W3-heavy + KV4 within the cap) changes sign between HELMET and thinking MATH: interaction >= .10, and the knapsack pick is not in the top third on thinking MATH.
- rival: one ranking: Spearman >= .7 between short-answer mean and thinking accuracy over the configurations; knapsack stays first.
- estimand: regime x allocation interaction (paired over items) for two pre-chosen opposite W / KV trades at equal bytes; Spearman over 8 configurations as secondary.
- poc: Qwen3-8B, E-0062's pool and AWQ table (clip_asym), 8 equal-cap configurations incl. knapsack and grid; their HELMET results exist (E-0062); new: 250 MATH test problems outside MATH-500, thinking, 16K cap (32K on 60), measured cap rate reported; development picks of the opposite trades use HELMET only.
- win_kill: Win: interaction >= .10 with lower 95% > 0. Kill: upper 95% < .10 and Spearman >= .7.
- cost: ~2 GPU-h per configuration, ~18 GPU-h (timed first).
