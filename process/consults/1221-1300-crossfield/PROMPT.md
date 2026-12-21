# Consult: problems and solutions for quantised recurrent state from OTHER fields with recurrent structure
User (12-21): "bring ideas/problems from the many fields that have recurrent structure, e.g. RL".
Setting: Qwen3.5-4B hybrid, 24 GatedDeltaNet layers x 32 heads; per token the head state S_t = a_t S_{t-1}(I - b_t k k^T) + b_t v k^T is
decoded, updated and RE-QUANTISED (2-8 bit per head, PW-S8 codec; 2-bit heads use our regenerated subtractive dither "quad").
Measured (files): long-output generation fails to stop / loses required answer format; cause is the CURRENT per-write rounding error, not
accumulated history (past-only change: -8.3 pp [-22.9,4.2]; future-only: +41.7 [20.8,64.6]); location: termination loss in layers 10-14,
format loss in answer phase also layers 20-23; restoring ALL layers rescues LESS than restoring only 11,12,14 (+6.0 vs +11.5 pp) - unexplained.
We need the ROOT cause (which property of a head/recurrence turns a per-write error into behavioural failure) and a solution derived from it
(bit allocation, codec change, or both), not a heuristic layer list. Benchmark-free (accuracy only as verdict).
Answer in Korean, plain terms; web search; real links. You choose the fields (at least: control/quantised feedback incl. data-rate theorems,
RL/imitation incl. compounding error and termination, signal processing incl. predictive coding/noise shaping/error feedback, numerical analysis
of round-off in long recurrences; add others you judge closer).
For each field: (1) the analogous problem and its known result; (2) what it predicts for OUR data (incl. future-only, location, all<subset);
(3) the solution that field uses and how it maps to our codec or per-head bits; (4) a cheap causal test that could falsify the mapping on our setup.
Then rank the 3 most promising, and say which explains the all<subset anomaly.
