# E-0061 — Engineering: hybrid W x KV space on Qwen3.5-2B per benchmark, state fixed (T-4 x T-1 ground truth)

- Id: E-0061
- Gap: the hybrid search space decided 12-09 (Q-009 closed by the PI, D-052; user: "2 3 4 비트") is W {2,3,4} x attention KV
  {2,3,4} with the recurrent state fixed; nobody has measured, on one hybrid, how each benchmark family responds across this
  grid and at which (batch, seqlen) regime each cell is memory-feasible. E-0059 / E-0058 measured single cells only.
- Parent: none (engineering; ground truth for the hybrid allocator and scores); context E-0054 (S8EF reproduced on 4B),
  E-0058 (KV8 rescues wrong records at 32K), E-0059 (W3 gap; Fisher rows in layers 0-3), scouts/261209-0520-lowbit-state-uOgL
  (memory_model.md)
- Premises: none from records beyond the reused code
- Strongest comparator: n/a (engineering)
- Estimand: per task x cell, accuracy (or PPL) and its loss vs BF16, plus resident bytes of W, KV, state per regime
- Hypothesis: none (engineering)
- Revision r1 (12-09, before any data): weight quantizer RTN -> AWQ+GPTQ (user: "왜 rtn 쓰는 거임"; RTN is not what any
  published hybrid or our Transformer pipeline deploys); RTN kept as 2 reference cells.
- Revision r2 (12-09, first full launch stopped and discarded): follow the standard released recipe for GDN hybrids
  (Qwen AWQ checkpoints; scouts/261208-2245-hybrid-components/proposal.md): AWQ + GPTQ W-bit on attention q/k/v/o, MLP,
  GDN in_proj_qkv, in_proj_z, out_proj; GDN in_proj_a, in_proj_b (decay / beta gates), conv1d, A_log, dt_bias, norms,
  embeddings, LM head stay BF16 (user: "standard 한 quantization ... 그걸 기반으로"). Group 128 (AWQ / GPTQ default, as the
  project's Transformer table); resident bytes count the BF16 gates.
- Code change: new (experiments/E-0061/code); reuse read-only and copy: experiments/E-0059/code (MK-NIAH 16K and lookup 8K
  generators, locked answer rule, RTN g128 weight arms, byte accounting), experiments/E-0058/code (KIVI-style KV g32 residual 32
  on the 6 full-attention layers), experiments/E-0054/code (HybridQuant S8 + error feedback state, GSM8K first-200 harness,
  PACE no-separator WikiText protocol)
- Inputs: /SSD/huggingface/Qwen/Qwen3.5-2B; fresh seeds (not E-0059's 59xxx; write results/seeds.json)
- Units: one item; Units per arm: MK-NIAH 16K 100, lookup 8K 100, GSM8K 200 (first 200), WikiText 32K PPL 8 windows
- Pairing: paired by item across cells
- Arms: W in {16, 4, 3, 2} x KV in {16, 4, 3, 2} = 16 cells; state 8-bit + error feedback in every quantized cell (and BF16 in
  the W16/KV16 cell = reference; plus one W16/KV16/S8EF cell to isolate the state setting); weights quantized with the
  project's Transformer-side calibrated quantizer (search_tf5/awqgptq.py: AWQ scaling + GPTQ, group 128, the path behind
  save/awq_table) applied to every decoder linear incl. GDN in_proj / out_proj and attention projections (embeddings / LM head
  BF16; calibration on generic text, never on verdict items; record calibration set, n tokens, time); plus two RTN g128
  reference cells (W3/KV16, W4/KV16) that show how much the quantizer itself moves each task (E-0059 used RTN); conv state BF16.
  If awqgptq.py cannot run on the GDN layers, fix the minimal adapter in E-0061/code (never edit search_tf5) or report
  infeasible with the failing layer
- Scorer: exact match (MK-NIAH value, lookup whole record with wrong_record / malformed flags), GSM8K final-number match, PPL
- Breakdown: task, cell (W bits, KV bits), needle depth decile, failure type (wrong_record / malformed / cap)
- Recorded: per item outputs and first-answer-token margin; per cell resident bytes of W, KV, state at (1 x 32K), (8 x 32K),
  (64 x 4K) — packing-formula estimates labelled as such; seconds per item
- Sanity test: W16/KV16/BF16-state cell reproduces E-0059's bf16 MK-NIAH (1.00) and lookup (0.99) on its seeds within 3 pp;
  S8EF on 2B GSM8K vs E-0054's 0.290 within its binomial interval
- Threshold basis: n/a (engineering)
- Budget: 16 GPU-h (calibration added); executor $14
- Where: local gs15 container 163f1ef530de, GPUs 2 and 5
- Actions: the grid is the hybrid ground truth: which cells are equal-memory neighbours per regime, which task breaks first
  in W vs KV, and the loss surface any hybrid allocator / score is judged against (next: per-layer allocation proposals)
- Report (engineering, no predictions block): accuracy / loss table per task x cell, Pareto view per regime (loss vs bytes),
  failure-type shares, examples
