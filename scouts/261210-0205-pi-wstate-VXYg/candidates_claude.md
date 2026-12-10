# Candidates (batch 261210-0205-pi-wstate-VXYg; order random; source hidden)

## K1
- title: Do weight error and recurrent-state error compound in a hybrid's long reasoning, so the state codec must be chosen together with the weights?
- frontier_row: goal 1, "what no method here demonstrates" (a coupled choice of W, KV and state)
- new_since_rejection: new observation, not a rejected family. Qwen3.5-4B, 300 GSM8K, thinking 16K, KIVI KV4, same items and sampler seeds: with W4, state S8EF .803 and PACE48 .807; with W3 (AWQ+GPTQ), S8EF .403 and PACE48 .237, paired -.167 [-.233, -.103]. Post hoc and across two experiments; PACE's masks were calibrated on the W4 model.
- root_question: Every hybrid state codec is evaluated on full-precision weights, and our own dense analyses found weight and cache axes separable (Sobol first-order .99, on short answers). Here a state codec that is free at W4 costs 17 points at W3. Is that a real W x state interaction, caused by the recurrent write being a function of the quantized weights, or only a drained margin (any extra error costs more near collapse) or a stale calibration?
- contribution: Win: in hybrids the state budget cannot be set independently of the weight budget, so separate per-axis allocation (knapsack per axis, published codecs at BF16) misallocates; recalibrating the state codec on the quantized model is part of the search. Loss: separability holds in hybrids too and T-4 may allocate each axis alone.
- source_type: pi (E-0076 x E-0068)
- thesis: T-4 (and T-3)
- hypothesis: at a W3 build that does not collapse (AWQ-clip, .740), PACE48 still costs >= .08 more than S8EF while the W4 gap stays within +-.04, and recalibrating PACE on the W3 model does not remove more than half of it.
- rival: (a) drained margin: a size-matched KV error (KV2) loses as much extra at W3 as the state codec does, so nothing is specific to the state; (b) stale calibration: PACE recalibrated on W3 ties S8EF; (c) the post hoc gap was regression to the mean or a run difference.
- estimand: interaction = (PACE48 - S8EF at W3) - (PACE48 - S8EF at W4), paired over items; contrast with the W x KV interaction from KV2.
- poc: 4B, 300 fresh GSM8K items, thinking 16K; cells W {W4, W3-clip} x state {S8EF, PACE48, PACE48 recalibrated at W3} x KV4, plus KV2 at both W: 7 cells, ~2 GPU-h each = ~14 GPU-h.
- win_kill: Win: interaction <= -.08 with upper 95% < 0, not removed by recalibration, and larger than the W x KV interaction (difference upper 95% < 0). Kill: interaction lower 95% > -.05.
- cost: ~14 GPU-h.
