# PI blind answer
1. Control, data-rate theorem (Tatikonda-Mitter, Nair-Evans): a quantised loop stays bounded iff bits/step > sum log|unstable modes|. Our
   recurrence: modes with eigen of a_t(I-b k k^T) near 1 (long memory) need more bits; contracting heads need few. Predicts bits per head from
   gate/decay statistics -> theory-based allocation. Test: per-head persistence (mean log a_t, write overlap) vs E-0184 location; intervene by
   giving bits to high-persistence heads with layers held fixed.
2. RL/imitation compounding error (Ross-Bagnell DAgger; model-based rollout drift): small per-step errors move the trajectory to states off the
   training distribution, where the learned policy (here: the stop decision) is wrong; error grows ~T^2. Predicts future-only (it is the ongoing
   off-distribution push) and no-stop as off-distribution failure. Test: distance of hidden states to FP trajectory distribution (e.g. Mahalanobis
   on residual stream) rising before cap; restoring precision returns states on-distribution.
3. Signal processing, DPCM / sigma-delta noise shaping / error feedback (EF-SGD): quantiser inside a predictor loop; feed back the residual and
   shape error into directions the reader ignores. Solution = codec change: shape write error into the null-space of future queries (low k^T
   readout directions) instead of more bits. Test: project per-write error onto query subspace; shaped vs unshaped at equal bits.
4. Numerical analysis: stochastic rounding in long accumulations (Connolly-Higham-Mary) - unbiasedness removes systematic drift; quad is close.
all<subset anomaly: unknown; possibly early/late-layer noise acts like exploration that kicks trajectories out of loops (RL exploration view).
