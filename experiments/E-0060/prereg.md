# E-0060 — Engineering: do the stored engine-era Transformer outputs reproduce on the gs15 tf5 stack? (anchor check, T-1)

- Id: E-0060
- Gap: every T-1 score will be judged against per-benchmark results of a pool of Qwen3-8B / Llama-3.1-8B allocations. Those
  results (E-0022 pool: FP16, knapsack, s0le, band-uniform draws at 5.155 / 5.762 GiB; HELMET-200 and LongBench-16K outputs)
  were produced on the engine-era A100 stack. Current experiments run on gs15 (RTXPro6000, transformers 5, search_tf5).
  E-0051 showed decode-path changes alter 20-30% of generated json items at equal accuracy, so item-level ground truth may
  not transfer across stacks. Unchecked so far: only one gold log-prob was re-measured (L40S, CHARTER §4).
- Parent: none (engineering; user 12-09 "transformer는 탐색 및 실험 결과들을 다시 찍어봐야 하나?", PI: anchor check first, D-052)
- Premises: stored outputs exist under /login2-data/leesangjun/SJ/actquant/search/save/awq_table/*/m_helmet200_a100 and m_lb16k_a100
  on the login node (ssh ai_cluster_23, as E-0053 read them); configs as in experiments/E-0051/results/inputs/cfgs.json
- Strongest comparator: n/a (engineering)
- Estimand: per task x configuration, gs15 accuracy minus stored accuracy, and the per-item agreement rate (same correct / wrong)
- Hypothesis: none (engineering)
- Revision r1 (12-09, before any data; exec_1 blocked: login node unreachable, report.md): use only the stored outputs
  reachable from gs15 — E-0022 p1/*.jsonl (A100; gen_ids, top-20 logits, input_sha256) for knap7 and band_5.762_00/01/02
  on json_kv, kilt_hotpotqa, kilt_nq and icl_banking77 (100 items each), plus E-0053's a100/fp16_50 (FP16, 50 items) on
  icl_banking77 / clinic150; s0le6 dropped (no stored outputs; E-0051's s0le6 is a different arch from A100 s0le_6).
  Comparison adds token level: generated-id identity and top-20 logit agreement on the first answer token.
  The full-pool decision for LongBench and TREC waits for the login node; this run decides the HELMET tasks it covers.
- Code change: new (experiments/E-0060/code); reuse search_tf5's evaluation path read-only (the one E-0038 / E-0051 used)
- Inputs: Qwen3-8B (/SSD/huggingface/Qwen/Qwen3-8B); configs FP16, knap7, s0le6 and 3 band draws at 5.762 (E-0051 cfgs.json);
  the stored per-item outputs of those configs
- Units: one benchmark item; Units per arm: every stored item of 4 tasks chosen to cover four families — one ICL /
  classification (TREC coarse), one retrieval / recall (json_kv or HELMET recall), one multi-doc QA (HotpotQA or the HELMET RAG
  task), one LongBench summarization or code task — all stored items of each
- Pairing: paired by item (stored vs gs15, same config)
- Arms: 6 configs x {stored, gs15}
- Scorer: the stored outputs' own scorer (the archive's metric code, unchanged); gs15 outputs scored by the same code
- Breakdown: task, config, item
- Recorded: per item: stored output, gs15 output, both scores; per task x config: accuracies, difference, exact paired 95% interval
  (McNemar / Tango for binary, paired bootstrap for continuous, fixed seed 60001), item agreement, output identity rate
- Sanity test: FP16 gold log-prob of 4 stored items reproduced within 0.1 nats; one stored item's prompt rebuilt byte-identical
- Threshold basis: reuse needs every task x config difference inside its paired 95% interval around 0 and |diff| <= 2 pp
- Budget: 3 GPU-h; executor $10
- Where: local gs15 container 163f1ef530de, GPUs 0 and 1
- Actions: all within -> the stored pool stays the T-1 ground truth (scores computed on gs15 are judged against it);
  any task out -> that task's pool is re-measured on gs15 before any score is judged on it (next engineering prereg, both models, D-007)
- Report (engineering, no predictions block): the table per task x config, item agreement, output identity, examples of
  disagreeing items, cause if a task fails (prompt build, tokenizer, scorer, kernel)
