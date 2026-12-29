### A. Cause

In the write law S_new = (1+a)M + (1+b)D + (1+c)E + noise, two mechanisms operate across widths, and the data separates them cleanly:

1. **Primary cause at 3 and 4 bit — accumulated rounding noise plus scale-refit dead-zone truncation (effective forgetting by signal-to-noise masking).** Because slow heads in W0 have half-lives of 32 to 784 tokens (median 115), per-write noise variance accumulates by roughly half-life divided by 1.4 (80x to 560x). Jumping from 8 bit to 4 bit raises quantization step size ~16x (noise variance ~256x) and widens the dead zone where refitting row/column scales to fresh large writes rounds old decayed entries of M to zero. This erodes long-range self-reinforcing rumination traces early in free generation, nudging the drafted text off overthinking loops before they lock in (explaining why 41 of XG's 115 maths closings happen before any cut, why XF4 matches XF3 despite negligible -a, and why fixed-prefix hazard does not move).
2. **Rival 1 — linear multiplicative loss (-a) alone.** At 2 bit (-a = 4.7% per write, capping half-life at ~15 tokens), -a dominates, driving maths to 90.7% while erasing puzzle constraints (70.2%). At 3 and 4 bit (-a <= 0.07% vs 0.6% median model decay), -a is too small to explain why 4 bit (55.5% maths) already equals 3 bit (56.0%).
3. **Rival 2 — first-conversion shock or residual b, c miscalibration.** Already contradicted by XN (no conversion yet when XG leads 41 to 13) and cap 0.80 (almost no cuts, still 36.8% maths).

**Predictions across the three tests:**
- *6 bit from start:* Noise/dead-zone predicts a modest gain well below XF4 (noise is 4x smaller than 4 bit). Linear -a and b, c shock predict ~0 gain over XN.
- *3 bit begun only at 2,048:* Noise/dead-zone predicts a much smaller gain than XG (early loops already locked in). Linear -a predicts most 2K-8K gains remain. Conversion shock predicts a sudden jump or drop right after 2,048.
- *3 bit for first 2,048 only, then 8:* Noise/dead-zone predicts a score between XN and XG (early closings and cleaner prefixes kept, but open traces re-enter loops after 2,048). Linear -a predicts benefit stops within ~115 tokens after 2,048.

---

### B. Score

Run one unlabeled batch of N = 400 free-text rollouts from the uncut 8-bit model (0.4 GPU-h) on the task prompt mix. Record each rollout's label-free finish flag F_i in {0, 1} (1 if thinking and answer close before the token limit, 0 if unfinished), with mean F_bar. Then run one teacher-forced forward and backward pass on those N rollouts (~0.1 GPU-h) to compute, for every state head h (and KV unit) and width w in {2, 3, 4, 6}, the per-token first-order log-probability shift z_{h,w,t}^(i) = <d log p_8(y_t^(i)) / d S_{h,t}, S_{h,t}^(w) - S_{h,t}^(8)>, where S^(w) is simulated locally per head. Let D_i = sum_t z_{h,w,t}^(i).

Define the label-free, parameter-free score (in sequence-level nats of expected finished, faithful trajectories):

**Score(h, w) = [ Cov_i(F_i, D_i) + 0.5 * Cov_i(F_i, D_i^2 - sum_t (z_{h,w,t}^(i))^2) ] / F_bar - 0.5 * Mean_{i: F_i = 1}[ sum_t (z_{h,w,t}^(i))^2 ]**

The first bracket is the exact second-order likelihood-ratio change in log completion probability, Delta log P_fin(h, w): both D_i and the cross-time term (D_i^2 - sum_t z_t^2) have exact zero mean at every token (martingale property), so there is zero length bias while capturing both directional drift (-a, dead-zone) and accumulated noise. The last term is the sequence-level KL fidelity loss on finished traces, KL_fin(h, w).

- **W0 (slow, cheap):** small KL_fin, positive Delta log P_fin -> Score > 0 (early lowering pays).
- **Fast cheap heads:** noise does not accumulate across loops, so Delta log P_fin ~ 0 while KL_fin > 0 -> Score <= 0.
- **Dear heads:** large KL_fin dominates -> Score << 0.
- **Cost:** ~0.5 GPU-h total for all 768 heads and all widths.
- **Why it beats prior failures:** Unlike fixed-text hazard, it sums across the full trajectory to capture what is written. Unlike KL, it is signed and penalizes unfinished trajectories rather than treating the looping 8-bit model as optimal. Unlike single-unit free text (~300 GPU-h, 2.5-3.5% noise), all 768 heads share one rollout batch with common random numbers.

---

### C. Search

1. **Early lowering (token 1):** Immediately set every unit u with max_w Score(u, w) > 0 to argmax_w Score(u, w). Because W0 heads have positive Score, they start at 3 or 4 bit (or 2 bit if Score peaks there) before memory is full, freeing bytes upfront; fast, dear, and KV units stay at 8 bit. One optional re-linearization pass (~0.5 GPU-h) updates Scores from this new baseline to account for multi-head saturation.
2. **Dynamic cap-driven lowering (as token count t grows):** Compute Score(u, w; t) by summing z_{u,w,tau} over tau >= t from the cached pass. Whenever KV growth hits the memory cap, take the upper concave hull of (bytes(u, w; t), Score(u, w; t)) across all state heads and KV units, and execute the step with minimum positive price: [Score(u, w_old; t) - Score(u, w_new; t)] / [bytes(u, w_old; t) - bytes(u, w_new; t)]. As t grows, KV units yield more freed bytes per step, smoothly shifting cuts between state and KV.

---

### D. Nearest Published Work and What Is Ours

Nearest work: *Forget Faster, Think Shorter* (arXiv:2611.40077), which scales all GatedDeltaNet decay rates uniformly to shorten thinking; and *QReS* / *LeapQuant* (2026), which quantize recurrent states to minimize unsigned fidelity loss against the uncut model.

Plainly: **yes, the downstream effect is still effective forgetting**—eroding old rumination state in slow heads—achieved via codec noise and dead-zone truncation at 3-4 bit and via -a at 2 bit. What is genuinely ours is (1) getting this gain natively from memory-saving quantization without hand-set added decay, and (2) the signed, label-free trajectory score and unified search that automatically separates beneficial early lowering from harmful cuts across both recurrent heads and KV cache.

---

### E. First Test (2.1 GPU-Hours)

Run four 400-answer 8K arms (0.4 GPU-h each) plus one score pass (0.5 GPU-h):
1. **XG6** (W0 at 6 bit from start), **XG_late** (W0 at 3 bit from token 2,048), and **XG_early** (W0 at 3 bit for tokens 1-2,048, then 8 bit), all else on XN's schedule with freed bytes unused (1.2 GPU-h).
2. Compute **Score(h, w)** for all 768 heads (0.5 GPU-h) and run **XS** (early lowering for Score > 0, cap search by -Score/byte; 0.4 GPU-h).

**Numbers that kill it:** XG6 >= 52% maths or XG_late >= 52% maths kills the noise/early-trajectory cause. Score(h, 3) failing to separate W0 from fast cheap heads (AUC < 0.70 or median W0 Score <= 0), or XS < 68.0% overall, kills the score.

**Forecast:** XG6 ~61% (43% maths | 78% puzzles); XG_late ~63% (45% | 79%); XG_early ~66% (49% | 81%); Score(h, 3) positive on most of W0 and negative on dear/fast heads; XS ~74% overall, beating XF3 without hand-picking W0.
