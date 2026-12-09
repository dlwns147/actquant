## PI-6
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

## PI-7
- title: Does PM-KVQ's progressive KV schedule transfer to a hybrid, where KV damage appears only in long generation and linear layers build the query?
- root_question: E-0066 (Qwen3.5-2B): KIVI KV2 costs nothing on short answers (+0.01) but -0.16 -> -0.33 from 4K to 32K thinking; PM-KVQ was built on dense long-CoT models. A progressive schedule keeps early (prompt / early-thinking) tokens at high precision while the cache is small and lowers them as it grows. In a hybrid, only a few attention layers hold exact memory and the query is assembled by GDN layers (arXiv:2611.01909), so which tokens' KV precision matters may differ: if the damage is driven by recent self-generated tokens, progressive (high precision for new tokens) wins; if by old prompt tokens re-read late, progressive loses to static.
- contribution: Decides whether the strongest dense long-CoT KV method is the right KV codec for hybrids (T-4 menu) or whether hybrids need a different temporal profile; first hybrid test of progressive KV.
- source_type: pi (user 12-09 15:40; E-0066 length growth)
- thesis: T-4
- hypothesis: On Qwen3.5-4B (Q-014: thinking sampled 16K), at equal peak KV memory to KIVI-2, PM-KVQ recovers >= 50% of the BF16 - KIVI2 gap; per-token-age error attribution shows damage from recent tokens.
- rival: damage comes from old prompt tokens re-read late; progressive recovers <= 20% (static higher bits on prompt tokens wins).
- estimand: (acc_PMKVQ - acc_KIVI2) / (acc_BF16 - acc_KIVI2) at equal peak KV bytes, paired over 300 items.
- poc: Qwen3.5-4B, weights BF16, state FP32 (isolate KV); KIVI-2 / KIVI-4 / PM-KVQ at matched peak bytes; E-0068 a0 / KV arms reused as references; ~12 GPU-h.
- win_kill: Win: ratio >= 0.5 with lower 95% >= 0.25. Kill: ratio <= 0.2 with upper 95% < 0.4.
- cost: ~12 GPU-h.
