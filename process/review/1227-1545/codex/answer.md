# Recommendation

**Continue Step 157, but make the decisive test whether the score correctly prices an exchange between state and KV precision.** Then use that score to find a memory budget where lowering selected state heads beats the current fixed order. Finish the running fresh-item comparison alongside it. Defer the 9B accuracy campaign.

The most promising idea is that **the relative cost of losing a byte of state or KV depends on how long that loss will persist**. State errors accumulate through subsequent writes. A KV conversion incurs an immediate rounding error whose consequences depend on future reads. The evidence now warrants testing whether those different time profiles change the optimal allocation.

The user's 15:40 clarification makes this the central research question. JKA already delivers a substantial accuracy gain, but its KV rule remains oldest-first and the order of its conversions is hand-set (`experiments/E-0194/log.md`, 15:40). Another demonstration that JKA works would leave the principal contribution unresolved.

## What changed in six hours

The previous review's main experiments succeeded in separating several explanations.

| Comparison | Result in percentage points | What it established |
|---|---:|---|
| JK − JI, identical KV widths | +4.0 [1.0, 7.0] | Keeping the precise state longer helps. |
| JI − JS | +0.5 [−2.8, 3.8] | Little evidence that KV history explains that gain. |
| JKA − KA | +8.8 [4.2, 13.2] | The automatic recipe retains a substantial advantage. |
| JKA − corrected KAr | +6.8 [3.0, 10.8] | Correcting the fixed state's writes leaves a meaningful advantage. |
| Never lower state, JC − JK | +1.8 [−1.5, 5.0] | Insufficient grounds for a finer timing search at this cap. |
| Lower all KV first, JL − JK | +1.0 [−1.8, 3.8] | The later feasible switch also failed to establish an improvement. |

All are N8 development comparisons, two seeds, from E-0194 `log.md`, r1944, r2015, r2072, r1941 and r2030. The preceding review's threshold for pursuing the ceiling result was +3 with the interval above zero (`decisions.jsonl`, 09:54). That threshold was missed. JC is useful evidence of limited room, although its point estimate is not a mathematical upper bound.

Three further advances matter.

- **Generalization.** JK beat progressive KV alone on fresh F4, F8 and F16 by 4.8, 3.8 and 10.5 points respectively (r1907, r2014, r2027). On F16, 92% versus 80% finished, while among the 146 jointly finished attempts the correct counts were 139 versus 138. This is predominantly a delivery-time advantage. Fresh long maths remains unestablished.
- **Controls.** The assembled published-component rival KD scored 59.2 against JK's 88.0, well below even K's 78.2 (r2076). KAr is the more informative rival. Its unused-text write check nevertheless missed the registered limit, .0339 versus .03, concentrated in head (12,20) (r2082). The accuracy comparison stands. Exclusive attribution to precision remains open.
- **Memory.** The repaired implementation reached identical measured N8 peaks of 77,612,896 held bytes and 39.1 MB maximum working memory in JK and K (r2028–29). This is one text per arm. N16 and the eventual searched schedule still need measured verification. The accuracy driver retained a decoded KV copy.

The KV track's corrected comparisons also support shifting effort to joint allocation. Progressive K beats PM-KVQ by 6.2 points on N8, while retaining four-bit KV throughout buys just +1.0 [−3.5, 6.0] on the paired seed (`E-0198/log.md`, 15:24). The running Step 156 comparison, r2088–2103, remains worthwhile because it tests the automatic recipe against the corrected control on fresh long puzzles.

## Why the score deserves another attempt

Over three days the project moved from selecting a static answer map, through separating deadline effects from forgetting, to changing precision during generation (`decisions.jsonl`, December 24 21:49 through December 26 03:48). The critical discovery was that an apparently good distortion score could recommend a damaging state plan.

On December 26, I7 achieved only .40 of HX1017's KL yet lost 12.3 points naturally against a control with comparable constants (r1281). The forced-text comparison found better average thinking loss alongside worse closing and answer-token behavior (r1265). On December 27, preserving HX1017's forgetting while raising precision recovered seven points on 410 hard items with spare memory (r1796). That makes reconsidering distortion **under a held law** reasonable. It does not establish that KL now predicts accuracy.

The strongest overlooked opportunity is already in the records. Step 103's signed score ordered 84% of exchange pairs correctly in its split-half test (`read103.txt`, lines 13–16). Step 141 subsequently showed that analytical retention substantially mispredicted damage growth, while choosing separately for each text gained only 0.3% in the corrected pooled result (r1679, 04:54). Together these suggest an offline schedule based on **measured delay-dependent costs**, with a fixed-order comparator.

The researcher explicitly recognized at 15:40 that the earlier score had not been revisited after Step 142 changed the explanation. The underlying delay was in how conclusions were recorded. A failed accuracy test retired a score along with the uncontrolled assumption under which it failed. Record the assumption beside each rejected score and reopen its comparison when that assumption changes. This would have brought Step 103 back into consideration as soon as the held-law result arrived.

## The cheapest decisive experiment

There is a specific weakness in the frozen Step 157a gate (`E-0194/plan.md`, lines 1418–1421).

It can pass while getting the cleanest known timing decision wrong. Reversing only JI and JK in an otherwise perfect seven-arm ranking yields Spearman **0.964**. The JS/JK ratio can still pass. Yet JK versus JI is precisely the comparison that isolated the value of retaining the state longer.

Keep the registered reading and add the following before spending the six GPU-hours on unit prices.

1. **Read the two controlled contrasts from the same replay.** Require lower predicted damage for JK than JI, with a paired interval above zero for damage removed. Report JI versus JS separately. A score attributing the improvement predominantly to the latter deserves no timing credit. Check both KL and the already planned sure-token loss.
2. **Verify the conversion positions.** The state premium is a fixed 7.6 MB, while the proposed replay shortens the horizon from 12,288 to 8,192. The ledger charges 598,016 and 851,968 bytes per two- and three-bit block (`code/joint144.py`, lines 33–46). Merely changing the terminal horizon does not preserve relative switch positions. Print the actual positions and delay windows alongside N8's 5,445 and 7,365 medians. If necessary replay the original positions on longer available texts.
3. **Test additivity on withheld exchanges.** Fork from identical stored codes. Compare lowering a selected head group against freeing the same bytes from KV blocks, including the second KV cut conditional on the first. Fit on half the calibration texts and compare summed prices with whole-schedule damage on the other half. Require at least 70% correct exchange signs and a measurable advantage over a single fixed ranking. If delay-independent prices do equally well, retain the simpler offline ranking.
4. **Buy accuracy only where the schedules disagree.** Use unlabeled lengths to choose a tighter feasible cap or a longer regime where both cuts are available with substantial generation remaining. Freeze the predicted winner against JKA and an independently ranked static allocation. Require +3 points over JKA with a paired interval above zero at matched measured peak. Reserve unseen items for that claim.

The initial contrast costs essentially nothing beyond the existing three GPU-hour replay. The remaining budgets are six GPU-hours for forks and 25 for accuracy (`plan.md`, line 1421). The purpose of the next six hours is to earn that last expenditure.

## Strongest alternative

The strongest alternative is **a simple fixed ranking of state heads and KV blocks**, with no horizon-dependent optimization. The [joint quantization study](https://arxiv.org/abs/2611.38968) reports weak interaction between the memories, and [PM-KVQ](https://arxiv.org/abs/2505.18610) already supplies progressive KV allocation. Together with Step 141's weak benefit from text-specific choice, this is a serious rival. The cheapest observation that could favor the more ambitious method is a reproducible reversal of an equal-byte exchange across remaining horizons that survives comparison with the best fixed ranking.

I would set aside the planted-recall alternative proposed in `process/consults/c129/answer.md`. Step 137 found that the state alone retained only 3.4–3.9% of the listed facts (`plan.md`, line 1416). That target risks systematically underpricing the component responsible for the observed reasoning gain. If both output-damage measures fail, the better next target is the probability of completing a correct answer by the deadline, starting with Step 114's stored closing and answer-token measurements.

There is no evidence that GPU scarcity was the principal constraint this window. The eight cancelled Step 149 submissions consumed only 66 GPU-seconds in total (`runs/r1946`–`r1953/slurm.json`). The earlier 13–14 GPU-hours of cross-card repeats identified by the KV track now have a submission guard (`E-0198/log.md`, 09:55). The material opportunity is faster reuse of discriminating evidence.

```review
direction: {next: "Continue Step 157 with controlled state-versus-KV exchange tests before building the timed optimizer. Finish Step 156 alongside it.", why: "The automatic joint recipe works, but its KV order is hand-set. The contribution depends on whether measured future damage changes a real equal-byte decision beyond a fixed ranking.", evidence: "E-0194 r1944 JK-JI +4.0 [1.0,7.0], JI-JS +0.5 [-2.8,3.8], r2072 JKA-KAr +6.8 [3.0,10.8], r1941 JC-JK +1.8 [-1.5,5.0], r2030 JL-JK +1.0 [-1.8,3.8], read103.txt split-half signed exchange accuracy 84%, r1679 corrected per-text gain 0.3%.", test: "Read JK versus JI and JI versus JS separately in 157a, verify conversion positions, then compare additive fork prices against a fixed ranking on withheld equal-byte exchanges across horizons. Generate only where the schedules disagree.", cost: "Existing 3 GPU-h replay, negligible extra analysis, then at most 6 GPU-h for forks. Reserve 25 GPU-h for conditional accuracy.", decide: "If the controlled timing sign holds and withheld exchanges achieve at least 70% correct with measurable improvement over fixed ranking, test the searched schedule against JKA at matched measured peak for +3 points with paired interval above zero. Otherwise retain the fixed ranking or change the damage target if both proxies miss the controlled sign."}
blockers:
  - {claim: "Step 157a's registered gate cannot establish that the score gets the isolated state timing decision right, or that additive unit prices work.", evidence: "E-0194/plan.md:1418-1421 tests JS/JK and seven-arm Spearman only. Swapping JI and JK alone still permits Spearman 0.964 and a passing JS/JK ratio. E-0194/log.md r1944 isolates JK-JI at +4.0 points.", fix: "Preserve the frozen reading, add the paired JK-JI damage sign and separate JI-JS contrast before promoting the score, and reserve the additivity conclusion for held-out unit exchanges."}
```