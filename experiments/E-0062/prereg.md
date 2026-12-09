# E-0062 — Engineering: T-1 ground truth on the gs15 stack — the E-0022 Qwen3-8B pool re-measured per benchmark

- Id: E-0062
- Gap: every T-1 score (user 12-09: a score that reflects what drives each benchmark) is judged by its agreement with
  per-benchmark results over a pool of allocations. Scores are computed on gs15 (tf5), but the only pool with per-item
  results (E-0022: 40 band-uniform draws + knapsack at 5.155 / 5.762 GiB, six HELMET tasks, 100 items each) was measured
  on the A100 engine stack; E-0051 showed a decode-path change alters 20-30% of generated items at equal accuracy. The
  ground truth must come from the same stack as the scores (user 12-09 "다시 찍어봐야 하나?"; PI decision, D-052).
- Parent: none (engineering); context E-0022, E-0060 (reachable-subset anchor check, running), E-0051
- Premises: E-0022 configs (results/cfgs/*.json) and item sets (its P1 panel: fingerprinted items) are local
- Strongest comparator: n/a (engineering)
- Estimand: per config x task, accuracy and per-item records on gs15; per config the incumbent J (JSD gov 8K / wikitext 2K)
- Hypothesis: none (engineering)
- Revision r1 (12-09, after 2 configs of the first launch, which are discarded): weights come from the project's AWQ table
  (search_tf5 save/awq_table: per-layer AWQ-scaled weights precomputed per bit width, assembled per config — the path the
  knapsack / search and E-0038 / E-0051 use), not a fresh AWQ calibration per config (user: "AWQ 매번 새로 만들지 말고 table
  방식"). This differs from E-0022's A100 path (fresh --w_method awq), so the gs15-vs-A100 side-by-side now mixes stack and
  AWQ path; it is reported as such and E-0060 keeps the stack-only anchor.
- Code change: new (experiments/E-0062/code); reuse read-only the search_tf5 evaluation path used by E-0038 / E-0051 and
  E-0022's item builder (P1 item ids and input_sha256)
- Inputs: Qwen3-8B (/SSD/huggingface/Qwen/Qwen3-8B); E-0022 results/cfgs (40 band draws + knapsack, both budgets) + FP16
- Units: one item; Units per arm: the E-0022 P1 panel, 6 tasks (json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa,
  icl_banking77, icl_clinic150) x 100 items, 16K context, prompts byte-identical to E-0022 (input_sha256 checked)
- Pairing: paired by item across configs
- Arms: FP16 + every E-0022 config (about 43)
- Scorer: E-0022's scorer per task (unchanged)
- Breakdown: task, config, budget
- Recorded: per item: generated ids and text, score, first-answer-token top-20 logits, gold first-token log-prob and margin
  (gold minus best other), decision-token margin on the ICL tasks; per config: J on the project's eval_loss path, resident bytes
- Sanity test: 4 prompts rebuilt with input_sha256 equal to E-0022's; FP16 gold log-prob on 4 items matches E-0022's
  stored value within 0.1 nats (or the difference is reported)
- Threshold basis: n/a (engineering)
- Budget: measured 1.8 s per item -> 43 configs x 600 items ~ 13 GPU-h + J ~1 GPU-h; cap 16 GPU-h;
  executor $12
- Where: local gs15 container 163f1ef530de, GPU 3 now; launch.sh takes a GPU list and config shards so more GPUs can join
  (the PI adds shards on GPUs freed by E-0060 / E-0055)
- Actions: the per-item table is the T-1 ground truth on gs15; scores are judged on it per task (rank agreement over configs,
  per-item prediction); compared with E-0022's A100 table it also shows which tasks changed with the stack
- Report (engineering, no predictions block): per config x task accuracy (gs15 vs A100 side by side), item agreement, the
  per-task config ranking and its Kendall tau vs A100, failure types, throughput
