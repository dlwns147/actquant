# Keep state allocation first. Test whether KV precision changes which state heads deserve bits.

Finish the registered HG7 comparison, then spend the next six hours isolating **why its allocation works**. The most promising hypothesis is that the value of protecting a recurrent head depends on the errors already present in the attention cache and other recurrent heads. That would explain both the failure of isolated error costs and the success of an older allocation measured under simultaneous quantization. It would also give the project a principled route to joint KV–state optimization.

The immediate opportunity is unusually good. An accuracy-free allocation has recovered most of the incumbent's advantage on independent prompts. The project already owns much of the evidence needed to distinguish competing explanations. I would postpone another width search and the KV rounding implementation until that distinction is made.

## What changed in six hours

The previous review's two chosen directions both reached their triggering conditions. The first produced a valuable negative result. The second established a substantial new research opportunity.

| Question | Evidence since 03:45 KST | Consequence |
|---|---|---|
| Do widths still matter with read-shaped rounding (RSR)? | HX1017 89.6% versus DB7 82.0%, **+7.6 points [5.1, 10.1]**. MATH +18.2, Zebra +5.9. | Yes. A substantial allocation gap remains at the same state budget. |
| Can accumulated output error price widths? | W5O won 90.7% of 2,312 disputed within-layer comparisons, then lost **42.8 points** to DB7 on 166 items. | Its units do not support the between-layer decisions that consume the budget. |
| Does residual normalization repair the model? | W5S predicted only 3 of 10 disputed between-layer exchanges correctly. It achieved the lowest forced KL and scored 80.3%, versus HX1017's 89.6%. | Retire this model. The cheaper diagnostic failed before the expensive verdict. |
| Does restoring exceptionally wide early heads explain the difference? | W5E versus W5S changed non-termination by −0.5 points [−4.0, 3.0] despite spending extra bytes. | This particular early-head explanation loses support. |
| Can an allocation built without accuracy reproduce HX1017? | HG7 missed the cap on 55.2% of non-benchmark generations, HX1017 53.0%, DB7 67.5%. HG7 improved on DB7 by **12.2 points [8.5, 16.2]**. | The strongest positive allocation result of this window. Its benchmark accuracy remains pending. |
| Is KV2 worth investigating? | On two new MATH seeds, KV2 cost 19.9 points with HX1017+RSR and 13.6 with FP16 state. | Yes. There is considerably more KV headroom on MATH than the original pooled result suggested. |

Sources are `experiments/E-0190/log.md` at 04:07, 05:54, 06:29, 07:41, 08:42, 09:27 and 09:32, respectively. The underlying records are `results/{s3,gate190w,s5_W5O_n2,falsifier_x,s5_W5S_n8,d190,hg7,m_6arms}.json`, runs r27, r43, r48, r50–51, r58–64.

The most consequential result for theory is that **exact state is no longer a valid accuracy ceiling**. On the two new MATH seeds, HX1017+RSR beat exact by 10.2 points [4.5, 16.5], generated 2,182 fewer tokens on average and hit the cap 11.4% versus 23.3%. Among finished answers both approaches exceeded 97% accuracy. Zebra still favors exact. The direction of a perturbation and its effect on the decision to continue reasoning can matter more than its magnitude.

This makes another increasingly accurate approximation to exact-state KL a poor primary investment. The result is specific to this model, sample and 16,384-token cap. The independent prompt check showed shorter generations but an inconclusive finish-rate advantage over exact. See E-0190 r52–53, r60, `log.md` 08:15–08:42 and `results/m_6arms.json`.

## The missing explanation is already visible in the older records

HG7 is the right object to study. Its construction also exposes the uncertainty that the current account leaves unresolved.

`experiments/E-0190/code/anahx190.py` combines two quite different measurements:

- E-0128 p69 measures individual heads with exact KV.
- E-0128 p65 measures eight heads together with K3 KV and re-rounding at stride 16.

For each width, the group measurement rescales the individual costs. HX1017 inherited HG7's middle-layer widths after earlier accuracy experiments. Consequently, HG7 reproducing HX1017 is a persuasive test of whether those earlier widths transfer to RSR and different prompts. It provides much weaker evidence about **which feature of the measurement made the widths good**.

There are three live explanations.

1. **KV conditioning.** Quantized attention changes the marginal effect of state error. The allocation should depend on KV precision.
2. **Joint head sensitivity.** Simultaneous errors interact downstream. Measuring groups captures something that adding isolated head costs misses.
3. **Estimation reliability.** Group perturbations are larger and easier to measure. Their apparent benefit could come from reducing noise or correcting layer scales, even with negligible physical interaction.

An overlooked result makes distinguishing them particularly urgent. E-0128 p73 found a roughly 3.3–3.7-fold relative shift toward the middle layers under stride 16 and K3. It measured only 16 deliberately selected heads. E-0128 p75 subsequently measured all 768 heads at two bits with K3 and reported a middle-to-early median cost ratio of 0.45, with only 382 heads exceeding two standard errors. The two reported ratios have different denominators, so this is not a numerical refutation of p73. It does remove the basis for extrapolating its selected-head result without a matched comparison.

There is another important detail. The p65 cost subtracts a KV-only divergence from the divergence of the jointly perturbed model, both relative to the unquantized teacher. In a local quadratic approximation, that subtraction retains a cross term between KV and state error. It can reward cancellation as well as measure sensitivity. The p65 table already reports negative costs for 7% of two-bit and 9% of three-bit cells.

That distinction could explain why the older cost worked, why its apparent mechanism has been difficult to reproduce, and why the optimum might move with KV precision.

Sources are `experiments/E-0128/results/probes/p65.md` §§1–3, `results/probes/p73.md` §§1–3, `report.md` lines 1175–1176, `results/p73/ana_b.log`, and `experiments/E-0190/plan.md` under “WHY HX1017 WINS”.

## The cheapest decisive experiment

### 1. Decompose HG7 using the measurements already paid for

Start on CPU, before another generation job.

On the common heads, widths and calibration windows available from p65, p69 and p75, reconstruct the group cost and the sum of the corresponding individual costs. Compare the actual middle-layer allocation changes between H7, HG7, HX1017, DB7 and W5S.

Separate three quantities wherever the records permit:

- The change in individual sensitivity when K3 is enabled.
- The residual between the simultaneous eight-head perturbation and the sum of K3 individual perturbations.
- The uncertainty and repeatability of both estimates across windows.

Use matched widths and common windows. Keep unsupported widths explicitly missing. In particular, p75 did not finish its six-bit grid and screened which heads received further measurements. Filling unmeasured cells with zero would prejudge the result.

The immediate question is whether either effect predicts **which heads receive the additional bits**, beyond what layer identity, original width and simple decay already predict. A band average alone cannot explain the allocator. The old HK7 correction recovered only 40% of HG7's changed-head directions (`E-0128/results/probes/p73.md`).

This costs essentially zero GPU-hours. It determines which measurement deserves replication.

### 2. Buy the smallest matched causal comparison

Freeze a small stratified sample of groups where HG7 and the isolated-head model disagree, with matched control groups where they agree. Include early, middle and late layers. Select from calibration measurements and allocation differences only.

On the same independent non-benchmark reasoning histories, with W4, RSR, identical write cadence and identical starting state, measure the following factorial comparison:

| Perturbation | Exact KV | K3 KV |
|---|---:|---:|
| Individual heads, summed | A | B |
| The same heads together | C | D |

Use real adjacent menu-width changes at the deployed operating point. Keep the other heads at their deployed widths. Measure both the change relative to each cell's own KV baseline and the change relative to a common exact reference.

The key contrasts are straightforward.

- **B − A** estimates how KV changes individual state sensitivity.
- **C − A and D − B** estimate the additional effect of simultaneous perturbations.
- Their difference tests whether KV changes the head interaction itself.

Include a split-half repeat and a shuffled grouping control. These distinguish a reproducible interaction from an advantage obtained simply by increasing the perturbation's signal-to-noise ratio.

Use the divergence measurements as diagnostics for this decomposition. The charter excludes a new JSD-family metric as the project's contribution. The resulting model should instead explain the observed interaction from state read error, its downstream propagation and the operating point of attention.

I would budget **2–4 GPU-hours initially**, with a timed smoke test before fixing the group count. That is an estimate based on p65's 481-cell measurement and p73's substantially smaller factorial study. Exact decode-cadence RSR may cost more. Reduce the sample before reducing the fidelity of the comparison.

### 3. Require one prediction about free generation

The cheapest direct test of the joint implication is already three-quarters populated on MATH.

On the two new seeds, HX1017+RSR, DB7+RSR and HX1017+RSR with KV2 exist. **The missing cell is DB7+RSR with KV2.** Run those 176 generations once, with identical seeds and cap, as a labelled mechanism diagnosis. Estimate the paired difference between the HX1017–DB7 advantage at KV3 and at KV2.

The previous interaction test compared compressed state against FP16. It cannot establish whether **two allocations at the same state cost** respond differently to KV precision. The missing cell answers exactly that question. Its likely incremental cost is approximately 0.5–1 GPU-hour from r52–53 and r62–63 timings.

Before reading it, freeze the predicted direction from the calibration decomposition. Report termination, correctness among finished answers and total accuracy separately. Keep benchmark outcomes out of the cost construction.

For the benchmark-free causal check, use the existing E-0187 continuation intervention on common prefixes. Compare the two allocations with sustained future writes under the relevant KV condition. Include structured-answer retention. This tests whether the predicted effect acts through continued reasoning after a solution is available.

### What changes with each outcome

- **KV conditioning survives the matched controls and predicts the free-generation interaction.** Develop a state-width cost conditional on the deployed KV configuration. This is the strongest route to a genuinely joint method because it determines when a state allocation must change as KV precision changes.
- **Group interactions survive while KV conditioning is small.** Develop a model of correlated downstream error within groups, keeping individual heads as the allocation units. Test against a variance-matched sum of individual costs.
- **Only the common-reference subtraction produces the apparent effect.** Investigate signed cancellation and its stability across histories. Do not treat the old group multiplier as an intrinsic sensitivity.
- **Neither interaction survives replication.** Treat HG7 as a useful empirical incumbent. Move the mechanism investigation to the effect of sustained writes on reasoning termination. The next model must predict a signed change in continuation behavior while preserving answer retention.

An inconclusive interaction interval should remain inconclusive. In particular, the current MATH state-format interaction of −6.2 [−15.3, 2.8] permits a substantial effect.

## Why this should accelerate progress

The three-day record shows a repeating distinction between tests that locate a cause and tests that merely rank approximations.

**December 20–21.** The project demonstrated that width allocation and dither could produce large gains, but the best allocation remained empirically selected. B2T then reached 83.5% MATH while collapsing to 24.7% Zebra. That makes finish rate alone unsafe as an allocation target. E-0184's sustained intervention was more informative. Protecting layers 10–14 recovered 33.3 points of termination on selected capped histories, while funding those bits from early layers erased the gain. The donor experiment localized much of the damage to future writes in layers 4–6 (`E-0184/log.md`, 12-21 07:38, 10:27 and 11:06).

**December 22.** Q9 reduced forced-window KL from 0.0213 to 0.0089 in one stratum, yet its generated accuracy was −1.7 points [−4.1, 0.6] relative to HX1017+quad. Its additional losses were cap hits. The subsequent intervention found that later writes added 1,422 tokens to reasoning after a solved grid, with another 630 tokens recoverable even after delaying intervention by 4,096 tokens (`E-0187/log.md`, r9, r32, r51–55).

**December 22–23.** Modelling how stored errors survive and are read led to RSR, which gained 5.8 points [3.5, 8.2] over HX1017+quad. That is a real advance in the codec. This morning's attempts to convert error magnitude into a universal width cost failed again. The restore probe demonstrated that accumulated recurrent error dominates late forced KL, yet W5S showed that measuring that phenomenon accurately does not suffice to predict generated accuracy (`E-0190`, r16, r48, r50–57).

The bottleneck is therefore **the inference from a measured error to the value of a finite allocation decision**. The project has generated several good physical ideas. It loses time when a successful measurement of one quantity is allowed to authorize an expensive experiment about another.

For the next idea cycle, I would require each proposed model to identify an existing pair of plans that its strongest rival orders incorrectly, explain the different prediction, and specify a cheap intervention that could disprove the explanation. A model of head interactions earns an accuracy run by predicting a consequence of those interactions. High correlation with another error measurement is insufficient.

## Comparison with the alternatives

**Continuing the current course** is largely right. HG7 r65–66 should finish under the registered rule. Its planned distinction between beating DB7 and demonstrating non-inferiority to HX1017 is useful. The next blind discussion should concentrate on the p65/p69/p75 discrepancy before a broad investigation into what layers 10–17 represent. Their importance has already been localized repeatedly. A transferable explanation of their marginal value is the remaining prize.

HG7's positive termination result also needs its promised structured-answer check. `E-0190/plan.md` added required-key retention as a condition. `code/keys190.py` implements it, but `results/hg7.json` reports only lengths and stopping. Publish those existing counts before treating the off-benchmark result as complete. The HG7 benchmark verdict remains useful regardless.

**The strongest alternative is KV error shaping.** The previous review's KV trigger was crossed. FP16 state lost 3.6 pooled points moving from KV3 to KV2, and the new MATH estimate is much larger. The proposed key-rounding intervention has yet to be tested.

The cheapest observation that would elevate it above the state investigation is an offline K2 replay on real long-generation histories showing a substantial reduction in attention-output error over nearest rounding and a sign-broken control, at identical packed bytes. Include a K-only versus V-only precision restoration first. The current KV2 results change both, so the recoverable loss attributable to keys remains unknown.

This comparison also needs a faithful assessment of [NOVA-KV's attention-preserving transforms](https://arxiv.org/abs/2608.04074). For state allocation, [LoReS](https://arxiv.org/abs/2611.01864) supplies a particularly useful decay-based rival. The recent [joint hybrid quantization study](https://arxiv.org/abs/2611.38968) reports relatively weak aggregate interaction and concentrated first-layer sensitivity. The project's long-generation, low-bit mixed-width setting could reveal a meaningful limitation of that conclusion if equal-cost state allocations respond differently to KV precision. The present evidence has yet to establish that difference.

The user explicitly prioritized state modelling and root-cause analysis (`process/goal_sources.md`, G-80, G-81, G-107 and the final December 23 entries). The missing interaction measurement advances both that priority and the eventual joint objective.

## What can be claimed at the end of this window

RSR has a strong accuracy result. A benchmark-free state allocation now has encouraging independent termination evidence. Neither establishes the requested original width-cost model, a matched contest against the strongest published allocation methods, or the hardware-friendly deployment condition.

There is also a formal resource constraint affecting the interpretation of the running benchmark. The active GPU directive permits A100/H200 and RTX PRO 6000 for benchmarks. The running HG7 jobs use Slurm L40S, matching the stored development comparisons. The December 21 instruction prioritizes gs14 for runs, but I found no explicit amendment covering Slurm L40S benchmark verdicts. Preserve the comparison as development evidence and reserve the formal contest for an authorized matched GPU type.

```review
direction: {next: "Finish HG7 and isolate whether KV conditioning, simultaneous head errors, or measurement reliability explains its allocation advantage. Test the missing DB7+RSR KV2 cell before designing another allocator.", why: "The state allocation gap remains large under RSR. HG7 transfers without accuracy-derived widths, but its construction confounds group perturbations, KV precision and measurement cadence. Resolving that confounding could yield the requested state cost model and determine whether the joint optimizer needs conditional state costs.", evidence: "E-0190 r27 +7.6 [5.1,10.1] HX1017 over DB7. r43 W5O -42.8 despite 90.7% within-layer agreement. r50-51 W5S 80.3 vs HX1017 89.6. r64 HG7 -12.2 [-16.2,-8.5] points non-termination vs DB7. E-0128 results/probes/p73.md selected 16 heads, report.md:1176 p75 all 768 heads. E-0190 r62-63 KV2 costs 13.6-19.9 MATH points.", test: "Decompose existing p65/p69/p75 costs on supported common cells. Replicate individual versus simultaneous adjacent-width perturbations crossed with exact versus K3 KV using matched RSR histories, own-baseline and common-reference measurements, split-half and shuffled controls. Freeze the expected allocation interaction and add DB7+RSR KV2 on the existing 88 MATH items and two new seeds as diagnosis.", cost: "CPU first. Estimate 2-4 GPU-h for the matched mechanism probe after timing a smoke test, plus 0.5-1 GPU-h for the missing generation cell. Existing HG7 jobs are already committed.", decide: "If KV conditioning replicates and predicts the allocation interaction, derive a KV-conditional state cost. If group interactions alone survive, model correlated head errors against a variance-matched additive rival. If only reference subtraction matters, test signed cancellation. If neither survives, retain HG7 as incumbent and investigate sustained-write effects on termination and answer retention."}
blockers:
  - {claim: "The running HG7 Slurm L40S benchmark cannot count as a formal benchmark verdict under the recorded GPU directive.", evidence: "process/directives.md:13 D-145 permits A100/H200 and RTXPro6000 for benchmarks. CHARTER.md:119-120 distinguishes probes and benchmarks. experiments/E-0190/jobs.jsonl:389-390 records s5G_a and s5G_b on Slurm L40S. process/sites.md:12 prioritizes gs14 for runs without expressly authorizing Slurm L40S benchmark verdicts.", fix: "Keep these matched rows as development evidence. Use one authorized GPU type for the formal paired contest, or document an applicable superseding user instruction."}
```