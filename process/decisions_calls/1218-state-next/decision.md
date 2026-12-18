# Decision: the next step on the state precision cost (G-80) after E-0153 p1 + p2
Options:
1. CPU analysis note: the exact condition under which finishing probability preserves the accuracy order, with a
   conditional-error decomposition of the stored MATH rows (the reading's `next`). Changes: whether finishing rate may stand
   in for accuracy. Ready; CPU, one call.
2. Derivation (direct start) of a benchmark-free state cost: projected recurrent readout error over a 16K horizon under
   repeated error-dependent writes, with the forecast that separates it from GGA Eq. 8 and from clean-snapshot propagation;
   then retrodiction on the stored 7 MB plans. Changes: which cost the allocator uses. Ready; two model calls, then CPU / GPU.
3. GPU pilot first: replay two archived 7 MB plans over generic 16K streams, clamped vs live layer inputs, then derive.
   Changes: whether a fixed-input model is admissible. Needs replay code; up to 6 GPU-h.
4. KV goal (second in the user's order): the curvature check asked by the E-0151 p1 reading. Changes: the KV cost model.
   Ready; one derivation call.
5. Direct acceptance test: equal-byte allocation by DP over GGA Eq. 8 vs the GGA+PW rule on untouched items of two tasks.
   Route to the charter's acceptance, but it credits the allocator, not a cost model of ours. Ready; ~64 GPU-h.
Portfolio: cycles completed 0; closed candidates since the last strategy review 1. Missing link of the state cycle: theory.
