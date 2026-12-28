1. **Root problem and claim.** A single lifetime price treats state precision as permanently spent, although the damage from new state writes changes sharply within a text, and growing KV competes for those same bytes. The paired rescue shows that almost all the observed puzzle deficit on closed thoughts is recoverable by improving subsequent writes alone. It does not establish why early quantisation shortens thinking, whether those 162 heads are optimal, or whether buying precision back beats retaining it under the cap.

2. **Method — reversible state allocation against irreversible KV expenditure.**

   On independent calibration texts, replay the same given tokens from actual compressed checkpoints, including XW histories. Fork at the checkpoint, changing only the candidate width from the next write onwards. Never reconstruct an earlier state. For action \(a\), measure

   \[
   D_z(a)=E_z\sum_{j=1}^{2048}
   [KL(p^*_j\Vert p^a_j)-KL(p^*_j\Vert p^0_j)].
   \]

   Here \(p^*\) uses 8-bit state and 4-bit KV, \(p^0\) continues unchanged, and replay stops at text end. Sample checkpoints separately within thinking and immediately after closure, then throughout answers. Include actual KV requantisation and subsequent writes. Estimate by head, current width, destination width and phase \(z\).

   Use the model's emitted channel transition. It is an observable protocol event available before the next write, independent of task and correctness. The learned prices decide whether anything happens there. No prescribed heads or destination widths.

   At each transition and memory demand, form one queue of downward moves ranked by \(D_z(a)/B_a\), with \(B_a\) actual bytes freed. Let \(C(F)\) be cumulative damage of the cheapest legal queue prefix freeing at least \(F\) bytes, zero for \(F\le0\), infinity if infeasible.

   For each state rise \(u\) costing \(b_u\), exclude its head from the funding queue. With signed current deficit \(F\), choose the rise giving the largest positive saving

   \[
   C(F)-[D_z(u)+C_{-u}(F+b_u)].
   \]

   Commit the rise and its funding cuts atomically, recompute, and repeat without reversing committed moves at that event. Otherwise pay the ordinary deficit. KV can only fall. Validate selected bundles by joint replay because marginal prices can underestimate damage.

   **The early cut remains unexplained.** Cheap thinking writes justify cutting under pressure. They do not justify voluntarily cutting at token one with spare memory. Keep XW as a frozen experimental intervention and claim the reversible allocator separately.

3. **Nearest work.** PM-KVQ supplies online downward allocation, STEPQuant and GGA+PW supply state sensitivity, LoopKV supplies replay, and 2611.38968 supplies a shared static budget. The proposed contribution is pricing prospective state rewrites from already damaged checkpoints and buying precision back by exchanging bytes with irreversible KV cuts.

4. **Decisive comparison.** At 8K .50, pair identical XW prefixes and seeds, enabling versus disabling rises under identical enforced caps, including subsequent memory stops. Score all 400 items. Report bytes purchased, funding cuts and completion rates. The strongest simple rival is XW with those heads permanently at 3 or 4 bits, whichever wins on independent calibration. If it preserves shortening and matches recovery, the scheduling contribution weakens substantially.

5. **Forecast**, percentage correct.

   | Cap | Maths | Puzzles |
   |---|---:|---:|
   | 8K .60 | 90 | 87 |
   | 8K .50 | 89 | 79 |
   | 16K .50 | 87 | 82 |

   **Kill** if paired overall gain over XW at 8K .50 is below 3 points, or the best fixed-width rival matches it within 1 point. These are forecasts, with KV funding damage the principal uncertainty.