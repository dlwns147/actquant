# Candidates (batch 261209-1900-pi-gaps-2qZR; order random; source hidden)

## K3
- title: Hybrid allocation by stopping-decision sensitivity: since quantized hybrids fail by not terminating their reasoning, does a W/KV/state component score measured at the end-of-thinking positions of BF16 traces pick better equal-memory allocations than GGA's whole-sequence gradient?
- root_question: E-0064 / E-0066 / E-0067 (Qwen3.5-2B/4B GSM8K thinking): almost every quantization error is cap_open_think (the trace never closes), wrong final numbers are 0-2 per arm; KV / state damage grows with generation length. GGA (arXiv:2610.39931) and Fisher / KL scores weight every position of 2,048-token WikiText equally. The decision that fails is local: at positions where BF16 emits </think> (or a conclusion phrase), the quantized model's probability of stopping drops. A component score = drop in log p(</think>) (and its competitor margin) at BF16's stopping positions, teacher-forced on BF16 traces (one forward pass, no rollouts), per layer and per component (W group, attention-layer KV, GDN head state).
- contribution: Win: a cheap allocation metric for hybrid W/KV/state that targets the observed failure mode and beats GGA's pick at equal peak memory on long reasoning; generalizes RTAQ's MoE observation (end-of-thinking experts are missed by standard sensitivity, arXiv:2611.37751) to dense-component bit allocation in hybrids. Loss: stopping sensitivity is just total sensitivity (same ranking as GGA / KL), so termination failure is a symptom of accumulated error, not a separable target.
- source_type: pi (new observation since PI-5's rejection: E-0067 — failures are 97-100% unfinished thinking across 6 state codecs, and the PW gain lives in short-time-constant heads; the score is teacher-forced on fixed BF16 traces, not rollouts, so the PI-5 'only the rollout score sees completion' objection does not apply)
- thesis: T-4
- hypothesis: On Qwen3.5-4B (Q-014: thinking 16K), at one equal peak-memory budget, the allocation picked by the stopping score beats GGA's (and AWQ-W4 + KIVI-4 + GGA+PW uniform, E-0068) by >= 4 points on 300 fresh GSM8K items, with lower cap rate; rank correlation of component scores stopping vs GGA < 0.5.
- rival: accumulation: stopping score and GGA rank components alike (rho >= 0.8) and picks tie within 1 point.
- estimand: paired accuracy (stopping-score pick - GGA pick) at equal peak bytes; secondary rho between component rankings.
- poc: scores from 64 BF16 dev traces (~2 GPU-h); picks by the same knapsack solver over the E-0068 menu; 300 items x 3 picks at 16K (~8 GPU-h).
- win_kill: Win: gain >= +0.04 with lower 95% > 0 and rho < 0.5. Kill: rho >= 0.8 and |gain| <= 0.01.
- cost: ~10 GPU-h.
