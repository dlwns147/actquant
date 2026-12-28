**Q1. The scheduler looks close to exhausted under the current price.** Agreement between two gradient scores, small gains from repricing, and small gains from reversals all leave open the same failure mode. A 3→2 cut can move a recurrent head into a different sequence of rounding decisions. A first-order score can miss that even when its estimate of the immediate error is accurate.

Measure **held-out replay regret at real cut events**. Fork the same pre-cut checkpoint, apply each candidate in a small panel spanning the price ranking, and replay the same suffix through the quantized model. Include state and KV cuts when both are eligible. Use the no-cut fork as the reference and measure cumulative output KL per actual byte freed. Compare the scheduler’s pick with the replay-best pick in that panel. Use suffixes long enough to cover the measured buildup. Large, repeatable regret would show room to improve the price. This measures the price on its own terms. Free generation is needed to tell whether correcting it recovers answers.

**Q2. I would build around what the state loses at the cut itself.** A cut compresses an already formed memory that future GatedDeltaNet updates will both read and modify. Two destination codewords with similar rounding error can preserve very different parts of that memory. In a static-width run there is no midstream conversion of the accumulated state. A KV cut changes subsequent attention reads, but the cached entry itself has no recurrent update.

At a cut, let \(M\) be the decoded source state, with the write queue handled identically on both sides. For calibration traces at the destination width, estimate how a perturbation at the cut propagates into future reads. With recorded gates and keys, the state update before rounding is affine, \(S_i=A_i S_{i-1}+E_i\). Let \(P_j=A_j\cdots A_1\), let \(R_j\) map state to the head read, and let \(g_j\) be the recorded gradient at that read. Fit the quadratic form

\[
H=\mathbb E_{\rm cal}\sum_{j=1}^{L}
   w_jw_j^\top,\qquad w_j=P_j^\top R_j^\top g_j .
\]

Here state perturbations are written as vectors. Use the same calibration horizon as the cut price. Fit a block-diagonal \(H\) on the existing quantizer blocks. At the cut, keep the destination scales and choose codes on the existing grid to reduce

\[
(\operatorname{decode}(c)-M)^\top H
(\operatorname{decode}(c)-M).
\]

Initialize with nearest rounding. In each block, visit each coordinate once and choose the destination code minimizing the quadratic conditional on the other codes. The one-coordinate problem is scalar nearest rounding around a shifted center. This adds work only at the cut, uses the same per-text bytes, and changes neither the queue nor the recurrent update. The approximation is in \(H\), which propagates errors through the unrounded update. The proposed test must therefore use the actual rounded recurrence.

At .50 this can only rescue a text by getting it to a correct ending before the existing byte ceiling. At .60 it must bring a correct ending inside the token limit. Equal-byte plans already show that trajectory length can move substantially. Whether cut conversion alone can move it enough is unknown.

**Q3. Freeze a completion test.** Fit \(H\) from the recorded calibration traces. On held-out 4K runs at each cap, resume from the first checkpoint preceding a 4→3 or 3→2 state cut. Fork with the original decoder settings and replay the original cut schedule, changing only state conversion in the treatment. Use a fixed, seeded sample of eligible runs and include original successes so regressions count. Time one pair, fix equal sample sizes for the two caps within two GPU-hours, and count net additional correct completions. Freeze the pilot gate at **at least one net rescue at each cap**. A miss kills this version as the proposed contribution. A pass warrants a full run. This budget assumes resumable checkpoints with the KV cache and decoder state. With tensor traces alone, head replay can screen the mechanism, but cannot supply the completion test.

**Q4.** Li et al. are closest on coherent recurrent rounding error. Their bypass and directional rounding preserve incoming updates. Shin is closest on the shared cap and recurrent error feedback. PM-KVQ supplies progressive cache conversion. The candidate contribution is choosing destination codes *at a state downgrade* for the future use of memory already in the state, using the existing code layout and byte count. Its value depends on the completion test. [Li et al.](https://arxiv.org/abs/2610.15709), [Shin](https://arxiv.org/abs/2611.38968), [PM-KVQ](https://arxiv.org/abs/2505.18610)

**Q5.** Run one paired 4K/.50 accuracy cell for delayed queue creation. The held-out damage gain makes that check worthwhile, and the prior KL/accuracy mismatch makes a forecast-only decision weak. Account for queue allocation in the first cut’s net freed bytes and measure correct completions. Treat it as a codec choice in the method.