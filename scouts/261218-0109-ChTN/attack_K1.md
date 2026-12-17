```attack
Strongest omitted recipe: the incumbent is stated as a family, but the contest does not fix GGA+PW at the 7 MB state target as the head-to-head comparator. On these units the best measured recipe at about 7 MB is the project's own per-head DP plan with the GGA+PW codec (P52DB7, 46.7 on MATH dev) or the group-rescaled plan HG7 (53.5, +6.9 to +8.3 over DB7 on three seed sets). A structural codec is only worth building if it beats HG7. The candidate does not name HG7 as a locked comparator, and it should.

Uncharged cost 1: the exact recurrence. The update d = β[v − α(ZᵀUᵀk + Hᵀk_⊥)] needs the full key k, but the stored state has only rank r plus four recent complement pairs. So the erase prediction is inexact whenever k has energy outside U and the queue. The candidate's claim that expiry removes "only an orthogonal term" is right for the stored state but wrong for the prediction. The erase error then feeds every later write, and the candidate has no check of that on cap-hit traces. Spearman of one-step costs against deployed cost is only 0.59 to 0.90 (p65), so one-step reconstruction error will not predict this.

Uncharged cost 2: decode compute and bandwidth. Per-token work gains a basis projection, a complement-pair append, a decay of H and an orthogonalization. The 6,000 tok/s per GPU bar sits at the edge (engine already host-bound at about 3,175 to 4,452 tok/s in p6). Throughput is a WIN clause, but the candidate has no kernel, so a throughput failure before any accuracy run is likely.

Uncharged cost 3: the basis. U is fitted on non-verdict traces, and 2612.12939 and p76 show calibration length matters (2K vs 16K). A basis fitted on short text may miss directions that matter after 2K tokens. That fit cost and its length sensitivity are not charged in the matched-cost arithmetic.

Outcome selecting the cheaper recipe: HG7 scores 53 and the candidate scores 55, but the candidate misses 6,000 tok/s or carries more peak than 7 MB once scratch and bases are counted. WIN fails on its own throughput clause, which is correct, but the 32 to 42 GPU-hour contest would already be spent. An earlier outcome: the development headroom check shows less than 3 points over HG7 at 7 MB, because the p65 to p73 results suggest the remaining gap to fp32 state is small at 9 MB (H9 ties gradient plans).

Also unaddressed: the 3-point margin against a +/-3.9 point half-width at 512 items makes the test inconclusive unless the true gain is about 7 points.

Verdict: strongest omission is HG7 (and the per-head DP) as the locked incumbent, plus kernel cost and the exact-recurrence error of the erase prediction.
```
