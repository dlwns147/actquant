# Candidates (batch 261209-1900-pi-gaps-2qZR; order random; source hidden)

## K1
- title: Does weight quantization break query-aware dynamic KV precision in dense models, so that W and KV must be calibrated together (and a static W+KV search loses to a jointly calibrated dynamic one)?
- root_question: Query-aware KV methods (MixKVQ arXiv:2512.19206; Dual-QK arXiv:2610.09827: dynamic 40% query-channel sparsity with fixed calibrated transforms) decide per step which tokens / channels get precision from the CURRENT query. Their transforms and thresholds are calibrated on BF16 weights. Under W4 (AWQ/GPTQ), W_q / W_k errors shift query energy across channels; if the dynamic selector's choices drift, a W4+dynamic-KV deployment loses more than the sum of the two, and the static knapsack / grid W+KV search (our Transformer track) cannot see it. Content-dependent KV choice is the one dynamic axis that static allocation cannot express (PI 12-09 analysis).
- contribution: Win: a coupling between weight error and dynamic KV selection that requires joint calibration; gives the dense W+KV search a new axis (calibrate the KV selector on the quantized model) and a measurable interaction. Loss: dynamic KV selectors are robust to W4 (selection overlap >= 95%), so W and dynamic KV compose independently.
- source_type: pi (user 12-09 questions on dynamic KV and dense W+KV; Q-015)
- thesis: T-3 (axis couplings)
- hypothesis: On Qwen3-8B, 32K RULER / HELMET recall tasks, Dual-QK-style dynamic channel selection calibrated on BF16 then run under AWQ-W4 keeps <= 80% of its BF16 selection overlap and loses >= 3 points vs the same selector recalibrated on the W4 model at equal bytes.
- rival: selection overlap >= 95% and |recalibrated - BF16-calibrated| <= 1 point.
- estimand: paired accuracy (W4-recalibrated selector - BF16-calibrated selector) under W4, equal KV bytes; selection overlap.
- poc: implement the selector (Dual-QK paper recipe), calibrate twice, 300 items x 2 arms + BF16 references (~8 GPU-h).
- win_kill: Win: gain >= +0.03, lower 95% > 0, overlap <= 0.8. Kill: overlap >= 0.95 and |gain| <= 0.01.
- cost: ~8 GPU-h.

## K2
- title: A per-benchmark mechanism score: does the item-level quantity each HELMET task actually reads (answer-token margin for retrieval, label-logit margin for ICL, record-key margin for json_kv), measured teacher-forced on BF16 outputs, order configurations WITHIN a memory cap where JSD and memory bytes fail?
- root_question: E-0062 (Qwen3-8B, 42 configs of the E-0022 pool, 6 HELMET tasks x 100 items, gs15): within one cap the incumbent score J (JSD on gov / wikitext) has rho -0.25..0.39 per task, memory bytes beat J in 10/12 cells, and only 10-37% of within-cap config pairs are separable at 100 items (61-67% on json_kv). J measures the whole next-token distribution on generic text; each task's accuracy is decided by one quantity at one position: the gold answer token's margin over the strongest competitor at the answer position (retrieval: kilt_nq / hotpotqa / triviaqa), the label token's logit margin over other labels (ICL banking77 / clinic150), the gold record's value vs a near-duplicate's (json_kv). A score that measures that margin's degradation under a configuration, on each task's own BF16-correct items (teacher-forced, one forward pass, no generation), is the user's "score reflecting what drives each benchmark" (CHARTER 2026-12-09).
- contribution: Win: T-1's first score that orders within-cap configurations per benchmark (where J and bytes fail), at one forward pass per item; it becomes the search metric that the T-2 search runs on. Loss: within-cap differences are below what any per-item margin can see at this item count (the noise ceiling, not the score, limits T-1) — a decisive negative that tells the project to stop searching for within-cap scores on HELMET-size panels.
- source_type: pi (E-0062 observation + user T-1 direction; novelty: margin-type metrics exist for flips (2407.09141) but not as a per-task within-cap ranking score for W+KV allocation)
- thesis: T-1
- hypothesis: On the SEPARABLE within-cap config pairs of E-0062 (> 2 paired SE apart; 10-37% of pairs per non-json_kv cell, 61-67% json_kv), the mechanism score orders >= 80% correctly per task (pairs pooled across both caps), vs J <= 60% and bytes <= 65%; on dev items (disjoint from E-0062's 100 verdict items).
- rival: (a) the generic score is enough once restricted to separable pairs (J also >= 75%); (b) margins on BF16-correct items miss failures created by generation (wrong-record splices in json_kv): mechanism score <= 65%.
- estimand: pairwise ordering accuracy on separable within-cap pairs, per task, mechanism score minus J and minus bytes; bootstrap over configs and items.
- poc: reuse E-0062 per-config accuracies as ground truth (no new generation); compute scores on 100 dev items per task per config (42 configs x 6 tasks, one forward pass each) ~6 GPU-h on gs15.
- win_kill: Win: mechanism - J >= +0.15 ordering accuracy with lower 95% > 0 on >= 4 of 6 tasks. Kill: mechanism - J <= +0.05 on >= 4 of 6 tasks (upper 95% < +0.10).
- cost: ~6 GPU-h.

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
