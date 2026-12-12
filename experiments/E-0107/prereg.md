# E-0107 — a fast length-resolved screen: teacher-forced dNLL by position on fixed long reasoning traces, validated against E-0100 generation (hybrid Qwen3.5-4B, W4)

kind: measurement + proxy validation (user 12-12 23:4x: "실험 비용이 여전히 너무 큼 ... 아이디어에 대한 실험이 너무 오래 걸리는데"). Purpose: an
idea-screening tool that answers "how much does memory lever X cost at output length L" in minutes instead of GPU-days, so that only
the winners of a screen go to generation benchmarks.

- Basis: E-0073 (8 state codecs, 4B): whole-trace teacher-forced dNLL ranks cap rates at rho .77-.93 (reasoning failure is accumulated
  drift). E-0098 Stage 4 already chose its KV recipe by teacher-forced dNLL on 48 traces.
- Traces: E-0100 raw98g R-arm generations (W4 + KV4 + fp32 state, the model's own on-policy text), 400 MATH items, truncated at 16,384
  generated tokens (D-086); all 400 (or the 256 longest + all short ones if memory requires), batch = full rows (no tail waste: every
  row runs the same number of forced steps up to its own length).
- Arms (engine98j, KV g128 packed, forced tokens through the engine's choose() hook as in E-0098 acc13): A0 (bf16 KV + fp32 state,
  the reference), K4, K3, K2, S5 (K4 + GGA+PW), Sb, K3S5, K2S5.
- Metric per item and position window W in {[0,1K), [1K,2K), [2K,4K), [4K,8K), [8K,16K)}: mean over tokens of
  dNLL = -log p_arm(token) + log p_A0(token), and KL(A0 || arm) over the full vocabulary; also cumulative dNLL up to L.
- Validation (the decision this experiment makes): for each length bin b and arm X, correlate the screen's cost (mean dNLL up to the bin's
  length, per MB freed) with E-0100's generation cost per MB in that bin (g32 table now; g128 rows when they land): (i) rank agreement
  over the 7 compressed arms per bin (Spearman), (ii) the KV-vs-state order per bin (same sign as generation?), (iii) where the screen
  places the crossover length. WIN (screen usable): the per-bin KV-vs-state order matches generation in every bin where generation
  resolved it, and rank rho >= .7 pooled. KILL: the order disagrees in a resolved bin.
- Cost target: one forced pass per arm over <= 16K steps at full batch: ~10-20 min per arm on one GPU (8 arms in parallel on 8 GPUs, or
  ~2 h on one). Report measured wall time per arm.
- Then (if WIN): the same screen with E-0105's handoff arms (state promoted at t), dynamic schedules, and the long-input suite's
  prompts (forced answer tokens) becomes the first test of every new idea.
