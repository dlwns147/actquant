# Research review — December 21, 03:00 KST

**Progress toward the user's actual goal is too slow. The supply of promising ideas is adequate.** The main bottleneck is turning those ideas into experiments that distinguish competing explanations and produce a better width cost model.

The six hours produced one particularly valuable negative result. A new allocation improved MATH by 6.2 percentage points while losing 61.7 points on ZebraLogic. That result should change what the project models. The next cost needs to distinguish preserving reasoning from preserving instructions through a long generation.

The researcher recognized this problem and proposed a better evaluation. The remaining weakness is that the competing costs still largely predict one common notion of harm.

I use 21:00–03:00 KST as the review window. Records written afterward are identified separately where they clarify whether a problem remains open.

## What changed in three days

The user's objective is an original, benchmark-free price for recurrent-state widths that beats published modeling at equal memory, followed by KV pricing. Generated accuracy determines success. Codec improvements are valuable, but the user explicitly challenged the lack of progress on the cost model itself (`process/goal_card.md`, `RESEARCH.md`, G-107/G-108).

| Research line | Trustworthy learning | Remaining uncertainty |
|---|---|---|
| Allocation and published controls | HX1017 beat DB7 by 14.1 points on MATH and 9.8 on Zebra. DP over the published costs substantially beat native allocation rules at 7 MB. | How to derive a better price independently of the existing allocator. |
| Recurrent-state rounding | HX1017 with quadratic subtractive dither reached 77.8% MATH and 85.9% Zebra. Published Weyl and stochastic rounding fell well short. | Which properties of the residual sequence account for the gain, and how to price widths under that codec. |
| State versus KV | Restoring state at K3 recovered an estimated 95% and 91% of the joint cap gap on MATH and Zebra. | Small KV effects and interactions remain unresolved. |
| Width modeling | The B2 allocation improved MATH on disjoint confirmation items. Its Zebra failure identified a second major failure mode. | Whether B2's proposed sensitivity explains the gain and how to retain both capabilities. |

Sources are `experiments/E-0169/results/probes/p5.md`, `E-0173/results/probes/p4.md`, `E-0175/results/probes/p5.md`, `E-0176/results/probes/p1.md`, `E-0177/report.md`, and `E-0178/report.md`, with the summary in `process/goal_card.md`.

This is substantial experimental progress over three days. The concern about speed is nevertheless justified for the primary deliverable. The project still has no validated original width cost. Earlier attention went to selection, rounding, serving and expensive replay. The December 20 replan correctly brought modeling back to the front (`RESEARCH.md`, 13:3x–13:4x).

## The most consequential result of the six hours

### B2 exposed a missing capability in the objective

At 20:58, the strongest available modeling idea was B2, which multiplied replay readout error by a layer's sensitivity to crossing a teacher-forced prediction boundary. Its 200-item MATH pilot gained seven points. Confirming it immediately on disjoint MATH and on Zebra was the right choice.

At 21:27, confirmation gave the following results.

| Measure | HX1017 | B2 |
|---|---:|---:|
| MATH accuracy | 78.3% | 84.5% |
| MATH cap rate | 15.7% | 12.0% |
| Zebra accuracy | 85.9% | 24.2% |
| Zebra cap rate | 12.3% | 21.5% |
| Zebra accuracy among finished answers | 97.9% | 30.8% |

The MATH gain was +6.2 points [4.0, 8.4]. The Zebra loss was −61.7 [−64.8, −58.5]. Of 593 wrong finished B2 answers on Zebra, 435 omitted the required `solution` object (`E-0178/report.md:25–33`).

This separates two problems unusually well. On Zebra, even eliminating B2's entire excess cap rate could recover only 9.2 points directly. Most of the deficit survives that correction. The MATH improvement also exceeds the 3.7-point reduction in caps.

The researcher correctly declined adoption. The explanation that reasoning-token calibration neglected instruction retention is plausible. It is still a hypothesis. Missing structure could reflect lost prompt information, impaired switching into answer mode, or failure to serialize a solution that remains available internally. These explanations suggest different prices.

**The first avoidable weakness was the choice of control.** The report attributes a roughly 64-point MATH advantage to layer sensitivity by treating B1 as approximately equivalent to the flat control. Yet B1 extrapolates error growth, while B2's actual unit-sensitivity control is the uniform average B1c. Only B1 and B2 were scheduled among these model arms (`E-0178/code/dp178.py:2–5,27,47`, `code/mkpoc178.py:3,16`, `results/poc178.log:6–7`).

The comparison establishes that the B2 allocation works on MATH. It does not establish the claimed effect of sensitivity. Compare the exact control's allocation with B1 first. If different, evaluate that control before investing in refinements of the sensitivity formula.

### The strongest next idea was available but only partly selected

The 00:50 consultation separated accumulated error from downstream harm. This was the right conceptual move. The PI proposed propagating writeback residuals through the recurrent dynamics and estimating harm with forward restorations. Codex correctly pointed out that a small number of random masks cannot identify independent prices for 768 heads across widths (`process/consults/1221-0050-accerr_pi.md`, `1221-0050-accerr/compare.md`).

The selected alternative was a small panel of equal-byte swaps, including a combined swap, with fresh non-benchmark reasoning and structured-output prompts under quad. That is a good way to test local ordering and interactions cheaply.

But the strongest available idea was more specific. **Measure how a width change affects the model's ability to recover the requested answer schema after a long reasoning prefix.** This is a forward sensitivity measurement at a boundary the existing calibration omitted. It needs neither a gradient nor a regression over hundreds of heads.

The researcher adopted the structured-output outcome without yet developing a distinct cost for that outcome. Consequently, another MATH-versus-Zebra disagreement could establish that existing costs are inadequate while teaching relatively little about how to fix them.

## What the other lines contributed

### Gradient-based prices and the calibration question

At 23:05, E-0179 completed the user-requested comparison on chat-template W4 reasoning traces.

| Cost | Correctly ordered resolved pairs |
|---|---:|
| Closing-token gradient C2 | 49/63 |
| Actual-token gradient C5 | 46/63 |
| Fisher/JSD approximation | 39/63 |
| Flat readout error | 38/63 |
| Published Eq. 8 table | 25/63 |

Source: `E-0179/results/gate/finding_gate3.md:1–16`.

The researcher learned something useful. A closing-token gradient has little demonstrated advantage over a conventional label gradient. There is also weak evidence for distribution-wide Fisher weighting on this panel.

The interpretation initially went too far. The published baseline used BF16, and the new calculation changed the mathematical contraction as well as the calibration data, precision, horizon and codec treatment. The independent check caught this, and the PI accepted it at 00:36 (`E-0179/log.md:25`, `checks/c3/check.md:21–35`). That correction was appropriate.

The immediate lesson is to preserve the matched control whenever the expensive intermediate gradients are available. The original coordinatewise contraction and the squared projected sum differ by cross-coordinate terms. The current experiment cannot tell whether those terms or the changed calibration explain the improvement. The archived S4 sums also cover only four distinct plans.

Further optimization of the closing-token direction deserves lower priority. The 63 comparisons share just 16 plans, the same panel was repeatedly examined, and C2's DP allocation already lost 17 points on the MATH pilot (`E-0179/log.md:19–20`). Moreover, the closing token was outside the production sampler's support at the sampled reads. An indirect predictive association remains possible, but a direct closing-decision explanation has weak support.

### Termination and causal attribution

The preceding state-restoration experiment answered an important causal question. Its positive state effects justify targeting recurrent-state error. The conclusion that compressed-state caps are generally unsuccessful searches remains less secure.

`E-0176/results/probes/p1.md:27` reports zero gold-boxed answers in 583 capped DB7 MATH rows. Earlier, `E-0153/results/probes/p5.md:4–8` found that the strict boxed detector captured 7.2% of the cap gap while the broader conclusion detector captured 48.2%. These are different panels and cannot be numerically transferred. They do demonstrate that the detector matters.

The earlier review requested gold-before-cap measurement. The new evidence is that the implemented measure uses the known insensitive detector to support a broader conclusion. Reusing the already developed conclusion detector on the restoration transitions would resolve much of this uncertainty without another generation run.

### Dither mechanism and hardware

The researcher drew productively on fixed-point filtering, quantization theory, low-discrepancy sequences and compiler behavior. These viewpoints led to distinguishable predictions.

The subtractive linear-phase experiment was explicitly requested by the user. The scalar argument predicted repeated bias from a constant phase increment. At 01:58 the first MATH result was already decisive for deployment, with 9% accuracy and 78% capped (`E-0180/log.md:10–14`). The completed 03:36 results subsequently confirmed the collapse on both tasks. The identical-input encoder checks make that comparison especially useful.

The mechanism remains less certain than the outcome. The replay errors reach \(10^{12}\) and above, far beyond what a simple bounded scalar drift example explains (`E-0180/results/finding.md:15–26`). The proposed slope reversal on real captures and first-phase-matched controls are more informative than additional benchmark variants. The consultation already identified these tests (`process/consults/1221-0130-ditherlit/compare.md`).

The hardware investigation also made real progress on its assigned single GPU. It found that numerical differences from the table implementation came from compiler arithmetic, and developed a cheaper lattice implementation. By 02:52 its 200-item accuracy comparison was −3.0 points [−8.0, +2.0] (`E-0181/log.md:11–17`).

The later 03:44 report is encouraging but exploratory. R2H reduced state-kernel overhead to 9.3%, while sustained throughput remained 4,390 tokens/s. Its additional 730 MATH items gave +2.9 [−0.1, +5.9]. The original rejection and exploratory extension should both remain visible. Neither establishes preservation of Zebra accuracy (`E-0181/results/finding.md:42,65–72`).

These side experiments were reasonable responses to user requests. There is little evidence that GPU scarcity explains the delay in the primary modeling line.

## What is slowing learning now

The difference between the two candidate explanations for slow progress is becoming clearer.

- **Few good ideas found — largely false.** Boundary sensitivity, propagated residual energy, temporal cross terms, forward restoration and structured-output retention are genuinely different ideas. The consultations contributed useful objections and controls.
- **Good ideas available but incompletely chosen — true.** The strongest evidence pointed toward two distinguishable kinds of harm. The selected comparison still relies on one scalar ranking for both.
- **Tests too slow or insufficiently discriminating — true.** E-0174 demonstrated the impracticality of exhaustive fork pricing. E-0178 demonstrated the value of a small pilot followed by immediate confirmation. The remaining bottleneck is selecting contrasts that tell the researcher which part of a cost to change.

There was also an avoidable scheduling gap. The new quad evaluation was agreed by 01:00. The corresponding E-0182 notebook opened at 04:16, outside this window. E-0181 recorded eight idle GPUs at its start at 01:08. This does not establish that every GPU or researcher was continuously available, but preparing the non-benchmark prompts, fixed controls and forecast comparison did not depend on either side experiment finishing (`E-0179/log.md:26`, `E-0181/log.md:10`, `E-0182/log.md:5–12`).

The later E-0182 preparation substantially improves matters. It excludes benchmark captures, adds signed propagation, freezes forecasts and measures interaction. Two weaknesses remain visible before interpreting its results.

First, its frozen C5 and flat prices use nearest rounding even though evaluation uses quad. Both quad alternatives exist. Second, the six forecasts give exactly the same ordering for C5 and flat, and the two noise-gain variants disagree only on B versus C. Thus 14 of 15 pair comparisons cannot discriminate the temporal cross-term hypothesis, regardless of sample size. These are properties of the chosen forecasts, independent of future outcomes (`E-0182/code/mkplans182.py:12–16,46–51,78`, `results/plans/forecasts.json:200–224,254–278`).

The present run can still answer useful questions. I would retain it and add targeted comparisons before expanding every arm to another seed or larger sample.

## Recommended next experiment

Use paired synthetic prompts that differ only in the requested output keys. Keep the reasoning problem and a long teacher-forced reasoning prefix fixed. At the answer boundary, measure the forward change in the probability of the requested keys relative to plausible alternative keys under byte-neutral width swaps. Repeat at short and long prefixes.

A loss specific to longer prefixes would support a retention mechanism. A similar loss at both lengths would favor a more general formatting or answer-transition problem. Preserved key preferences alongside failed free generation would redirect attention toward entering answer mode.

Use this measurement alongside the existing reasoning-boundary price. Freeze predictions on unseen non-benchmark prompts, including swaps where the two prices disagree. Keep MATH and Zebra exclusively for the final accuracy verdict.

```review
findings:
  - {claim: "The strongest new evidence calls for a separate instruction-retention price, but the next comparison predicts both failure modes with the same scalar ordering.", evidence: "experiments/E-0178/report.md:25–30, B2 +6.2 MATH and -61.7 Zebra, 435/593 wrong finished Zebra rows omit solution; E-0182/code/mkplans182.py:76 assigns every cost the same ordering for both outcomes.", consequence: "Another conflict can reject a candidate without revealing how to preserve both reasoning and requested output structure.", fix: "Add a forward requested-key versus alternative-key sensitivity measurement on matched non-benchmark prefixes and freeze its ordering separately from reasoning harm.", now: false}
  - {claim: "The frozen six-plan panel has very little ability to distinguish several central modeling hypotheses.", evidence: "experiments/E-0182/results/plans/forecasts.json:200–224,254–278, C5 and flat have identical orders; Gdiag and Gsigned differ only on B versus C, or 1 of 15 pairs. code/mkplans182.py:14,78 prices C5 and flat under nearest despite quad generation; E-0179/code/gate3_179.py:18–19 supports both.", consequence: "Even perfectly measured outcomes cannot distinguish identical rankings, and codec mismatch can be mistaken for a failure of the sensitivity model.", fix: "Preserve the frozen comparison, add separately labeled quad C5 and flat forecasts before inspecting outcomes where possible, and select additional swaps specifically separating signed from diagonal gain and weighted from flat error.", now: false}
  - {claim: "The claimed B2 sensitivity ablation substitutes a different growth-based model for its exact unit-sensitivity control.", evidence: "experiments/E-0178/report.md:19–21 attributes about 64 pp to sensitivity; code/dp178.py:2–5,27,47 defines B1 as extrapolated growth and B2c as flat B1c; code/mkpoc178.py:16 and results/poc178.log:6–7 schedule B1 and B2.", consequence: "The project may invest in the wrong mathematical factor even though the observed B2 allocation gain is real.", fix: "Compare B1 and B2c width vectors exactly. If they differ, score the actual B2c allocation on the paired pilot before attributing the gain to layer sensitivity.", now: false}
  - {claim: "The restoration study's new gold-before-cap conclusion exceeds the sensitivity of its detector.", evidence: "experiments/E-0176/results/probes/p1.md:27 finds 0/583 boxed gold answers; E-0153/results/probes/p5.md:4–8 previously measured 7.2% of the cap gap with boxed answers versus 48.2% with the broader conclusion detector.", consequence: "A stopping failure after finding a solution can be classified as failed reasoning, steering width pricing toward the wrong event.", fix: "Apply the existing broader detector to stored restoration rows, report both detectors on paired transitions and audit a sample of disagreements.", now: false}
  - {claim: "The agreed main modeling experiment waited more than three hours to open while independent side experiments proceeded.", evidence: "experiments/E-0179/log.md:26 records agreement at 01:00; E-0181/log.md:10 records eight idle GPUs at 01:08; E-0182/log.md:5–12 opens at 04:16 and freezes forecasts at 04:31.", consequence: "A six-hour cycle can end without a prospective test of the user's primary research objective even after a feasible design is agreed.", fix: "Start prompt preparation, replay and forecast construction when the modeling decision is made, independently of one-GPU side experiments.", now: false}
idea: {text: "Measure loss of requested-schema information across reasoning length as a separate gradient-free width cost.", test: "On paired synthetic tasks with different required keys and identical reasoning prefixes, compare forward requested-key versus decoy-key margins at short and long prefixes under equal-byte swaps. Freeze predictions on swaps where this cost and reasoning-boundary sensitivity disagree, then test both missing exits and missing structure on fresh prompts.", cost: "One small batched forward pilot using existing replay and swap infrastructure; no benchmark calibration or full generation required for the initial measurement. Time the pilot before expanding."}
```