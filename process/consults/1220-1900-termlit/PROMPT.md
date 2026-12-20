# Ideas from research on non-termination (loops, overthinking, spurious / failed termination) for a termination-aware memory allocator

Context (files here): we compress the recurrent state (GatedDeltaNet heads, Qwen3.5-4B hybrid, W4 weights, 3-bit KV) to ~7-11 MB per
sequence and allocate bits per state head. Measured: accuracy losses on long-output tasks (MATH, ZebraLogic, 16,384-token cap) come almost
entirely from answers that never finish (E-0177_report.md: finished-answer accuracy unchanged in every contrast; E-0176_reading.md: state
error explains ~91-95% of the cap gap; about half the MATH caps are repetition loops, the rest open thinking without a loop).
New: a per-head cost = squared first-order change of log p(</think>) caused by that head's quantization error ordered 16 equal-byte
plans' measured no-exit rates better than the published cost (finding_gate1.md: 47/63 vs 25/63 pairs), but only weakly (rank corr 0.3-0.4).
survey_1212.md is our survey of 12-12 (gaps). termcost_compare.md is how the current cost was chosen.

Task (search the web, newest first, through 2026-12-20; include work outside quantization: decoding theory, repetition/degeneration,
overthinking and reasoning-length control, early exit, spurious termination, attention-sink / induction-head loop mechanisms, dynamical
systems / first-passage / hazard models, control of recurrent systems):
1. Papers since 2026-12-10 (or older ones missed by survey_1212.md) that bear on why a model fails to end, or on predicting that from
   cheap signals. One line each with id and the exact claim used.
2. Gaps: what those works leave open that our setting can close (be specific; no generic "nobody combined X and Y" unless it is real).
3. Hypotheses: mechanistic, testable on our records/model, each with what it predicts and the cheapest measurement that would refute it
   (we have per-head gradient/replay tooling, 16 plans with measured no-exit rates, captured long traces, a teacher model).
4. Ideas: at most 4 concrete changes to the width cost or the allocator that follow from 2-3 (equation or rule, what is measured,
   benchmark-free: accuracy may not define or fit the cost), each with the prior work it extends and why it should beat the current cost.
Rank the ideas by expected gain per GPU-hour. Answer in English, concise, with sources.
