The closed decision is **which scalar code to write for each updated state element**, including how to perturb its rounding threshold. Nearest, fixed, Weyl, iid and quad all make that decision. The rank-1 carry changes the input to it. I would instead investigate what information survives between writes and what the decoder reconstructs.

### What fails first

E-0170’s frozen MATH forecast underestimated quad’s gain by **11.29 pp above its upper bound**. Its explanation of ZebraLogic’s lower finished accuracy also fails. Of 129 quad wrong finishes, 107 were previously correct and only 17 were previously capped. Harder rescued items cannot explain most of the damage.

I checked the twelve selected cases in `rows170.jsonl.gz`. All twelve are correct under nearest on both seeds. Quad gets **all twelve correct on the opposite seed**. On the failing seed, iid repeats only three failures, IDs 19, 29 and 33.

The first measured state discrepancy precedes the eventual improvement. At write 63, quad increases ZebraLogic squared error from .3155 to .3178. By write 511 it reduces it to .4022 versus .5683. DeepScaleR exhibits much the same crossover. This weakens an explanation based solely on total accumulated error. The nearly flat earlier RULER results and failed norm control likewise give little support to general memory collapse as the whole explanation.

### C1 — Rewriting retained information injects fresh error

A recurrent state contains both old information and new writes. PW-S8 protects recent writes temporarily. Once information enters the old matrix, quad reconstructs and re-encodes it at every step, even where the update barely changes it. Changing the reconstruction grid can move a previously accurate value without any useful new information arriving.

This can improve long-run stability by breaking repeated rounding bias while damaging a particular retrieval needed to bind a name to a house. Ordinary stored weights and KV entries escape this repeated rewriting.

**Prediction.** On forced ZebraLogic replay, isolate the contribution from re-encoding the retained matrix by preserving its decoded contribution exactly in a diagnostic shadow path while retaining the new-write errors. If this mechanism dominates the early penalty, removing it should eliminate at least half the write-63 excess, bringing relative squared error below .3178 − (.3178 − .3155)/2 = **.31665**. C2 predicts less improvement if endpoint distortion remains. A matched replay above that threshold refutes this dominance claim.

IDs 1, 11, 15, 17, 21, 23, 24, 28 and 30 fit sensitivity to the particular reconstruction sequence. This leaves the three shared iid failures and the exact wrong-answer tokens unexplained.

**Share — guess.** Applying the observed nine-of-twelve discordance fraction to the 9.80 pp previously-correct loss gives approximately **7.35 pp**. The selected cases are lexicographic, so this extrapolation is particularly uncertain.

### C2 — Clipped reconstruction systematically weakens extrema

The locked decoder subtracts twice the phase from the stored odd code and clips the result to ±3. At normalized input +3, the stored code is +3 almost everywhere. Negative phases would reconstruct above +3 and are clipped. Positive phases reconstruct below +3 and survive. The negative endpoint behaves symmetrically.

Consequently, even with uniform phases, an endpoint loses magnitude on average. Repeated fitting can propagate this selective attenuation into the next representation. A few large coefficients carrying a clue can weaken while aggregate error improves. This implicates the representation of extrema and its scale factors.

**Prediction.** With approximately uniform phase over −½ to ½, half the reconstructions lose an average of ½ normalized unit. Expected endpoint magnitude is therefore 3 − ½ × ½ = **2.75**, an **8.33% contraction** per isolated reconstruction. C1’s interior churn predicts zero signed drift under uniform phases away from clipping. Inspect actual endpoint-conditioned reconstruction and subsequent query projections in the forced replay. Near-zero endpoint contraction, or negligible endpoint contribution to degraded reads, refutes C2 as a material cause.

IDs 19, 29 and 33 are compatible with a vulnerability shared by both subtractive codecs. Their opposite-seed successes leave deterministic clue destruction unexplained.

**Share — guess.** Three of twelve times 9.80 pp gives **2.45 pp** as a provisional scale. The two mechanisms can overlap. Neither share is identified from saved outcomes, and neither transfers automatically to HX1017.

```causes
causes:
- {id: C1, mechanism: "Repeated reconstruction perturbs retained information even when little changes.", predicts: "Write-63 ZebraLogic relative squared error below 0.31665 when retained-state rewriting error is isolated and removed, E-0170 p1.", rival_predicts: "At least 0.31665 if endpoint distortion dominates and remains.", refuted_by: "Matched retained-state shadow replay at or above 0.31665.", share: "7.35 pp (guess)"}
- {id: C2, mechanism: "Clipped subtractive reconstruction systematically attenuates extreme coefficients.", predicts: "Mean reconstructed endpoint magnitude 2.75 from 3 under uniform phases, E-0170 locked decoder.", rival_predicts: "Zero signed interior drift from unbiased reconstruction churn alone.", refuted_by: "Endpoint-conditioned replay showing negligible contraction or negligible contribution to degraded query reads.", share: "2.45 pp (guess)"}
```