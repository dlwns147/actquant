# Candidates (batch 261209-1532-dense-only-CuA3; order random; source hidden)

## K1
- title: Does a progressive KV schedule (PM-KVQ) couple with weight bits, so that joint W + progressive-KV allocation beats knapsack and PM-KVQ at equal peak memory on long reasoning?
- root_question: PM-KVQ (arXiv:2505.18610) allocates KV bits per block and lowers precision progressively as the cache grows, with weights fixed; knapsack / grid allocate static per-layer W and KV bits at one length (our Transformer track, E-0023 tie 5.155 / 5.762 GiB). On long-CoT the KV peak depends on generation length, so the bytes a weight bit costs trade against a time-varying KV schedule. Is the joint optimum separable (best W allocation + PM-KVQ schedule chosen independently), or do the two couple (e.g. layers whose weights are cut need their KV kept longer at high precision)?
- contribution: Win: a joint W + progressive-KV allocator becomes the search method for dense long-reasoning deployment and shows that static knapsack / grid and KV-only progressive methods both leave accuracy at equal peak memory; it also extends T-3 (axis couplings) to a time axis. Loss: the axes separate, so allocate W by knapsack and KV by PM-KVQ independently (cheap, and a clean negative for joint search on this axis).
- source_type: pi (user 12-09 15:40 "pmqkv 도 확장하는게 좋을거 같은데"; PM-KVQ open item: the full-method gain does not isolate the allocation)
- thesis: T-3 (axis couplings) / T-2 (structured allocation vs search)
- hypothesis: On Qwen3-8B, long-CoT reasoning (thinking mode; MATH500 / AIME-style + GSM8K, 16-32K generation), at two equal peak-memory budgets, joint allocation beats the best separable combination (knapsack W + PM-KVQ KV) by >= 3 points and both baselines by more.
- rival: separability: joint - separable within +-1 point (interaction negligible; Sobol first-order ~0.99 as analysis/v5 found for static axes).
- estimand: paired accuracy of joint pick minus separable pick at equal peak memory, per budget and per task.
- poc: Qwen3-8B; weights AWQ/GPTQ menus {8,4,3} per linear; KV PM-KVQ schedule (its released recipe) vs KIVI static; joint search over (W allocation, KV schedule) by the same search engine as knapsack with the peak-memory model of a long-CoT run; dev items for search, fresh items for the verdict; ~30-40 GPU-h.
- win_kill: Win: joint - separable >= +0.03 with lower 95% > 0 on both budgets. Kill: |joint - separable| <= 0.01 with 95% interval inside +-0.03.
- cost: ~35 GPU-h.
