## Recommendation

**Finish the faster state-write kernel, then use the time it saves to establish whether the score can choose how far to lower the state.** Continue the requested three-ratio comparison in parallel. The most informative research result available in the next six hours is whether the new joint queue improves measured damage at the same memory and token reach, particularly where a fixed 8-bit state already lasts to the end.

The project now has a promising answer to *how* to schedule compression. Its weakest link is whether the score correctly values the state widths it chooses. The current accuracy campaign alone cannot settle that.

### What changed in six hours

The strongest rival changed, and with it the interpretation of the previous results.

| Old-cap result | N4 | N8 | N16 |
|---|---:|---:|---:|
| R, our head-wise schedule | 98.2 | 91.5 | 86.5 |
| PM-KVQ with fixed 8-bit state | 79.5 | 85.2 | 88.5 |
| Paired advantage of R | +18.8 | +6.2 | −2.0 |

At N8, 45 of the rival's 400 generations ran out of memory. R answered 80% of those correctly. Among the 355 the rival finished, its accuracy was 96.1%, against R's 92.9%. At N16 only 26 generations ran out of memory and the rival finished ahead overall, with a paired difference for R of −2.0 [−5.5, 1.2]. The finished subset is selected by the rival's behavior, so these are descriptive comparisons. They nevertheless identify a serious competing explanation for the apparent benefit of joint allocation.

These results also used different KV codecs. They establish that the fixed-state rival deserves priority and that extra reach matters. They cannot establish the superiority of either allocation rule under a common codec. (`experiments/E-0194/log.md`, r2670 at 23:48, r2395 at 00:07, r2713 at 00:15; `plan.md`, step 179 amendment at 01:45.)

The new experiment is a substantial improvement. The user settled the ratio caps, 128-token residual window, common rotated KIVI, and subsequently the packed engine and larger batches. The newest instructions also ask for testing without the hand-set eligibility limits and speeding up state writes. These supersede the older instructions to retain the 256-token window and defer remeasurement. (`process/goal_sources.md`, 12-28 01:15–03:38.)

At the latest recorded update, 03:43, N4 at .60 had generated all four original arms, with the additional full-length static arm awaiting completion of its end check. N8 was running on the packed engine. I found no completed common-code accuracy verdict. The old table should remain historical.

### What the previous review's choice established

Both selected questions produced useful information.

* **Exact recent KV matters.** Removing the old exact window cost 12.0 [11.0, 13.1] nats per text. Keeping 128 exact and coding the other 128 at 4 bits cost 4.6 [4.0, 5.2]. This justified abandoning the proposed zero-window comparison. The new KIVI window changes the storage and conversion behavior, so those numbers do not predict its accuracy. (`E-0194/log.md`, r2684, step 175.)
* **The score's proposed terminal widths could not be tested under the intended forgetting behavior.** After the permitted refit, mean absolute errors in the two new-write coefficients were .048 and .033 against .03 limits. Stopping avoided an uninterpretable accuracy comparison. It left the width hypothesis open. (`log.md`, r2532 and r2715, step 177.)
* **The order has some value, with a narrow attribution.** At N4, R beat the matched hand order by 2.8 [1.0, 4.8] points and matched KV-only by 5.2 [2.8, 8.0]. Its advantage over state-last was 1.0 [−0.8, 3.0]. Squared effects alone produced almost the same ordering. The evidence supports avoiding a costly staging decision, while the stronger claim about the score remains open. (`log.md`, r2675, r2676, r2716; `same176.txt`.)

The project was right to move from choosing one terminal plan to step 178's queue of individual width changes. A badly calibrated head can now lose one option without rejecting an entire plan.

### Why this is the important problem now

The preceding three days explain why width selection deserves the next discriminating test.

On December 25, substituting the mean state-update behavior reproduced 20.9 points of a 22.1-point deployed-plan difference on fresh items. On December 26, dynamic KV beat static allocation by 6.5 points, but adding the then-current state schedule lost 1.1 points. On December 27, delaying the state transition earned 4.0 [1.0, 7.0] points at N8, and the improved joint schedule beat matched KV-only by 10.5 [3.0, 18.0] on fresh F16 puzzles. The latter evidence covered 100 puzzles with two seeds, with fresh mathematics still outstanding. (`E-0194/log.md`, r1095, r1192, r1944, r2138 and its 18:35 correction.)

Together these results make a coherent case. The time spent in a low-width state changes what old information survives, and delaying that transition can help. The unresolved question is whether the model can identify **which heads are safe to lower, for how long, in exchange for which KV bytes**.

The new queue makes a specific prediction about that question.

| Cap .60 | R forecast | Queue forecast | Queue reduction | Fixed 8-bit PM-KVQ reach |
|---|---:|---:|---:|---:|
| N4 | 1.03 | .83 | 19% | 4,040 / 5,120 |
| N8 | 1.92 | 1.76 | 8% | 12,085 / 12,288 |
| N16 | 1.87 | 1.81 | 3% | 24,576 / 24,576 |

These are forecast nats per text over the common range, from `E-0194/forecast179_served.txt`. N4 gives the largest predicted improvement to test cheaply. **N16 at .60 is the essential accuracy comparison**, because the rival already reaches the full target. A positive result there would answer a question that the old N4 win could not.

The principal cause of slow learning is that calibration, scheduling and accuracy have repeatedly been evaluated under different conditions. The resulting scores sometimes predict a large distinction while the available accuracy comparison has almost no room to expose it. Step 159 forecast 79% greater damage for state-last and found only +0.2 [−2.8, 3.2] points for the searched order against gradual state-last at N8. The new cap design materially improves this situation.

### The cheapest decisive method test

Use the already planned fresh fixed-text replay, with two changes to its interpretation.

1. **At N4 .60, compare R, the calibrated queue and the unrestricted queue on identical prefixes and identical evaluation horizons.** Record cumulative output KL against the same reference, plus actual state transitions and their fitted update errors. Use one common numerical floor. Preserve the already chosen 10% improvement criterion for the queue, now applied to measured damage. The existing forecast leaves only about .10 nats per text of margin beyond that criterion.
2. **At N4 .50, compare the unrestricted and calibrated queues through the same token, then assess the additional reach separately.** The free-floor queue holds 4,424 tokens against the floor-constrained queue's 4,296. The forecasts over their respective full ranges are 5.26 and 4.72 nats. Comparing those totals directly penalizes the longer-running policy for generating another 128 tokens. Through the shorter common horizon, determine whether it lowered state too aggressively. Beyond that horizon, count the additional completed correct answers in the requested accuracy experiment.

The second distinction matters even if the queue wins at .60. At .60 the queue never reaches the old 7 MB floor, making that experiment incapable of establishing the value of removing it. Partner p93 identified this and the researcher adopted it at 03:00. The .50 experiment is where the floor becomes a genuine method decision.

For the unrestricted queue, an interval containing zero does not establish that removing the limits is harmless. Agree with Codex on the largest acceptable increase in damage before reading the replay. A useful bound is the amount that would erase the queue's required improvement over R. If the uncertainty exceeds that margin, retain the calibrated path provisionally.

The 03:24 decision to test the unrestricted queue was particularly valuable. At N4 .50, it enters 554 previously excluded cells in 2,531 state transitions. Some excluded 2-bit heads lose approximately 4.6% of old content per write against a target around .1%. Yet the aggregate forecast changes only from .76 to .74. This discrepancy makes the test more informative than another schedule comparison. (`log.md`, 03:22–03:24; `process/consults/c139/answer.md`.)

If the unrestricted path fails, replay the heavily used disputed transitions at the final fitted constants and compare the estimated and measured effects after 256 and 2,048 tokens. The old prices already include mean error under older constants. Adding another residual penalty to them would double-count part of the error. The c139 analysis establishes this from `price103.py`, `price102.py` and `price164h.py`. Reprice only the transitions capable of reversing the decision first.

### How to get the answer sooner

The user's latest request to resolve the kernel bottleneck is well supported.

The packed KV unit test reduced the storage example from 21.9 to 4.4 GiB and eight-layer attention from 32.5 to 10.9 ms at 50 rows. The full-model profile then showed that state kernels consumed 77 of 107 ms of GPU work at 100 rows. KV reading and the recent window together took approximately 4.3 ms. (`log.md`, r2783, r2784, r2789.)

The new `code/kern180.py` already targets the right cause. It combines four launches into two per width class and replaces two full FP32 intermediate matrices with small saved vectors. Finish this first. Compare it with `kern158.py` on the same replay, using actual width transitions, identical state codes and scales, correction decisions, queue contents, and end-to-end tokens per second at 100 and 200 rows. Include a later segment after substantial state lowering. The existing profile at token 1,540 precedes R's forecast first N8 state transition at 6,190.

Halving the measured state work would reduce the profiled 107 ms of device work to roughly 69 ms, an illustrative 1.56× device speedup before other overheads. That is enough to justify a short engineering test. The 200-slot result r2793 was still pending in the record I read. Larger batches alone have a weaker case until that result is available.

Keep producing the established .60 comparisons while validating the kernel. Use the faster implementation for subsequent matched cells once equivalence is established. Send ready independent replay or complete comparison cells to compatible Slurm pools. At 03:46 `process/status.txt` showed all eight gs14 cards occupied and no shared-pool jobs. Earlier L40S and RTX PRO 6000 submissions started promptly at 23:36. I cannot establish that compatible cards were actually available at 03:46, so I would charge no specific idle hours.

One engineering issue affects the research claim directly. `code/pkv179k.py:203` reports allocated rings at twice the ledger allowance, and `code/state159b.py:2,41–47` allocates separate stores for intermediate widths. `code/state179.py` extends that arrangement to the width queue. Packed KV correctness therefore does not establish equal physical peak memory. Record the peak of the complete live allocation, including concurrent state stores, rings and conversion scratch, under matched batches for every compared arm. Reuse storage across mutually exclusive widths if that is what prevents the claimed cap from being realized. The existing development accuracy runs remain useful as ledger comparisons.

### What could have been learned sooner

Two recurring causes account for the consequential repeated work.

**The experimental configuration was distributed across drivers, plans and descriptions.** The earlier PM-KVQ misunderstanding had already prompted a recommendation to make baseline specifications explicit. The same underlying issue resurfaced in the 256-token residual window, different 2-bit codes and signs omitted from the first packed smoke tests. The signs gap was repaired by 03:43. The old static-joint N8 checks failed after 2.28 GPU-hours combined, and its replacement r2729 consumed another 1.46 hours before cancellation. The superseded N16 runs r2688–r2689 consumed 4.50 hours. These were legitimate requested experiments under the requirements then known. The avoidable portion cannot be separated reliably. (`E-0194/jobs.jsonl`; `log.md`, 00:36–02:04 and 03:30–03:43.)

The lasting fix is a single machine-readable comparison specification that supplies the reference test, loss calibration, schedule builder, launch command and result label. Include residual behavior for each of K and V, signs, conversion, correction, state widths, prompt charging and physical allocation. Run the exact specification on a short transition replay before an accuracy dispatch. The project's December 17 memory entry about PW missing from cost calibration already documents this class of failure.

**The score was evaluated before establishing that its predicted choice mattered under the deployed behavior.** Step 177's failed law gate correctly prevented another expensive ambiguous result. Step 178 improves the situation, although its successful coefficient check reused texts previously examined in steps 153 and 177. The fresh transition replay is therefore the highest-value remaining check. Make the schedule builder emit the competing choices, their common-horizon forecast differences, and the transitions responsible for those differences before authorizing a method comparison.

### Strongest alternative

A simpler policy could preserve the expensive state until KV has absorbed the available compression and then lower state only as required. The old matched state-last result and the new N16 reach calculation make this a credible rival explanation. The current user instruction excludes extra reference accuracy arms, so there is no justification for launching another campaign against it now.

Its cheapest informative observation is already available in the requested .60 N16 cell. If R cannot beat fixed-state PM-KVQ where both reach the target, and the fresh replay shows little advantage for the new queue, prioritize understanding why the predicted KV damage advantage fails to translate into natural completion. The next method should then concentrate state compression near the point where it buys otherwise unavailable tokens. If the queue reduces measured damage and the common-code comparison wins where reach is equal, advance the queue and test it on locked fresh mathematics and puzzles.

The work of the last six hours has made that choice possible. The remaining uncertainty is substantial enough that I would keep the existing R result and the prospective queue result separate, preserve the frozen pooled .60 reading, and reserve the equal-peak claim until the physical measurements agree.

```review
direction: {next: "Finish and validate the fused state-write kernel, continue the requested ratio runs, and use the faster engine for a fresh common-horizon test of the joint width queue.", why: "The strongest fixed-state rival already reaches the full N16 target at .60. The unresolved contribution is whether the score chooses safe state widths that improve quality independently of extra reach.", evidence: "E-0194/log.md r2713 R minus P8 -2.0 [-5.5, 1.2] at old N16, r2715 width-law failure, r2761 calibrated-cell pass, r2789 state kernels 77 of 107 ms; forecast179_served.txt N4 .60 R 1.03 versus Q .83, N4 .50 free floor 4424 versus constrained 4296 tokens; process/consults/c139/answer.md", test: "Verify kern180 against kern158 through real transitions at 100 and 200 rows. On fresh identical N4 texts compare R, calibrated Q and unrestricted Q at .60, then compare floor and eligibility choices through the same horizon at .50. Read the requested .60 N16 R versus fixed-state PM-KVQ separately for equal reach and measure complete packed peaks.", cost: "Estimate 1 to 3 GPU-hours for kernel equivalence and timing plus 2 to 5 GPU-hours for the paired replay, subject to measured throughput. N16 is already in the requested campaign. No additional baseline accuracy arm.", decide: "Advance Q if measured common-horizon damage falls at least 10 percent against R and transition behavior holds. Remove the eligibility limits only if the paired uncertainty excludes material harm. If the gain fails, keep R and reprice the disputed transitions at final constants. If equal-reach N16 also fails, concentrate state lowering where it buys otherwise unavailable tokens. Preserve the frozen pooled accuracy verdict and require measured peak agreement for acceptance."}
blockers: []
```