**Make the next six hours a test of whether future reads explain the cost of a state bit.** Keep the proposed E-0185 investigation of head properties, but connect it immediately to predictions of real, affordable width changes. Defer the full investigation of why restoring every layer sometimes helps less than restoring three.

The project now has enough causal evidence to attempt a substantially better cost model. Its largest remaining uncertainty is whether that evidence identifies which heads deserve precision.

## What changed in the last six hours

E-0184 resolved several questions that were still open at the previous review.

| Intervention | Measured effect | Implication |
|---|---:|---|
| Raise widths in layers 10–14 under HX1017 + quad | +33.3 percentage points of recovery on capped histories | Affordable precision changes can recover termination |
| Fund that increase from layers 0–6 | 0.0 points | Donor damage can consume the entire benefit |
| Fund it from layers 0–3 | +16.7 [0.0, 33.3] on capped histories, +7.5 [2.5, 12.5] on non-benchmark prompts | Equal-budget improvement is plausible, still uncertain |
| Disable subsequent quantization of donor layers | Estimated future damage +41.7 [20.8, 64.6], past damage −8.3 [−22.9, 4.2] | Subsequent writes deserve explicit pricing |
| Restore exact state updates at the answer boundary | B2T format retention rises from 27.1% to 100% | Answer generation needs a separate sensitivity measurement |

Sources are `experiments/E-0184/log.md:39,58–61`, `results/d1/finding_donor.md` corrected runs `dn*f_00`, `finding_wq03.md` runs `d1Wq03_00` and `d1nbWq03_00`, and `results/exp3/finding.md` runs `q3Bf_00..04`.

Two qualifications matter. The donor intervention separates past from subsequent quantization, but cannot distinguish one damaging write from the accumulation of many subsequent writes. The answer intervention fires before consuming `</think>`, and establishes recoverability even with earlier errors present. The independent check records that distinction in `experiments/E-0184/checks/c4/check.md:24`.

The corrected non-benchmark result also undermines the original stopping rule. Exact updates everywhere recover 6.0 points, versus 11.5 for three layers and 12.0 for the finite-width increase. The difference between all-layer and three-layer restoration survives the decode correction and arithmetic parity checks (`results/d1/finding_d1nb.md:16–24`, `d1nbHXf_00..02`). Continuing the investigation was justified. Treating exact state as an upper bound on termination performance is no longer justified.

## The underlying research bottleneck

**The project has been more successful at finding mechanisms than at testing whether those mechanisms predict useful allocations.**

The preceding three days illustrate why.

- On December 18, exact codec replay produced dramatically different prices from one-step rounding estimates. The latter were 130–270 times larger (`HISTORY.md:390`, E-0139).
- On December 20, C2's encouraging existing-plan ordering failed when optimized. Its chosen allocation lost 17.0 points of MATH accuracy against HX1017 (`E-0179/log.md:19–20`).
- B2's boundary sensitivity produced a genuine breakthrough on MATH, gaining 6.2 points on 730 other items, while losing 61.7 on ZebraLogic (`E-0178/report.md:23–28`). At the exact deployed budget, B2T scored 83.5% versus its unit-sensitivity control's 21.0% on MATH, yet retained only 31.5% of finished Zebra answers (`E-0183/results/finding.md:15–23`).
- E-0182's elaborate signed-error model failed on its own favored exchange. Every tested exchange lost to the incumbent, and only three post-exit structure failures occurred across the panel (`E-0182/results/finding.md:31–53`).

These results identify a weakness in experimental selection. A broad ranking test can reward a model for recognizing obviously harmful plans while providing little evidence that its preferred exchange improves anything. A successful explanation of failure can likewise leave the allocator without a usable marginal price.

The latest consultations have already generated substantial ideas. The bottleneck is choosing a comparison that eliminates competing explanations quickly. The last recorded experimental result was at 12:32, followed by two consultations through 13:16. The 14:47 status snapshot showed no active GPU work and four available slots in each listed pool (`process/status.txt`, `process/consults/1221-1235-mechcost/compare.md`, `1221-1300-crossfield/compare.md`). This is an opportunity to run the discriminating measurement immediately.

## The proposed cost

Use the control-theory concept of **finite-horizon observability**. A write error is expensive when subsequent state updates preserve it in directions that future queries actually read, and those reads influence consequential output decisions.

For head \(h\), let \(R_{h,t}(b)\) be the actual writeback residual at width \(b\), including the deployed queue and dither. Let \(\Phi_{t\rightarrow u}\) transport that residual through the intervening recorded GDN updates. With state orientation chosen so queries multiply on the right, the resulting read perturbation is

\[
d_{h,t,u}(b)=R_{h,t}(b)\Phi_{t\rightarrow u}q_{h,u}.
\]

Estimate the cost separately on reasoning and answer windows using the downstream sensitivity of the model's decision margins to these perturbations. Compare coherent accumulation before squaring against a simpler sum of individual write energies. Price a width change by the resulting cost difference divided by its actual byte difference.

This is a hypothesis to falsify. Fixed-history propagation omits changes to subsequent gates, generated tokens and attention caches. E-0182 already computes query-projected accumulated state error (`code/rep182.py:8`), so merely introducing queries into an error formula would repeat previous work. The useful addition is to **intervene on the proposed cause and require it to predict finite-width donor and recipient effects in both phases**.

The closest external comparison I found is [STEPQuant](https://arxiv.org/abs/2609.38169), which already combines memory lifetime, error magnitude and key-row influence on output. That makes a simple lifetime-weighted variance model a weak originality claim. The promising distinction here is the experimentally verified connection between propagated write directions, decision sensitivity and width exchanges under the actual quad engine.

## Cheapest decisive experiment

**1. Start the missing non-benchmark retention test immediately.** Use fresh reasoning prompts requesting nested objects with independently randomized keys and end markers. Run B2T and HX1017 on identical prompts and seeds. Measure exit, parse conditional on finishing, and required-key retention separately. This fulfills the still-open part of the previous review's decision, `DEC-1221-b`. E-0184's benchmark result explicitly leaves this generalization untested.

If B2T does not reproduce the deficit, repair the diagnostic before interpreting a retention cost. E-0182's existing structure panel is insufficient evidence that it will work.

**2. Test the head property on the same non-benchmark traces.** Record real quad write residuals, gates and subsequent queries. Within a layer and width, match heads or writes on residual norm and decay, then compare the following perturbations.

- Remove the residual component predicted to be most visible over future reads.
- Remove an equal-energy component predicted to be weakly visible.
- Remove an equal-energy random component.

Use one write and a short sustained window. Evaluate downstream decision margins on fixed histories, then free continuation on a prespecified subset. Use future queries only for calibration and diagnosis. The deployed width plan must remain static and require no future information.

This separates the effect of read direction from error size and distinguishes isolated damage from repeated injection. Predicting the immediate read alone would be nearly tautological. The decisive outcomes are later decisions and free behavior.

**3. Freeze a small prospective allocation contest.** Build a reasoning cost and a separate answer-retention cost from calibration traces only. Minimize reasoning cost subject to predicted answer damage no worse than HX1017, with the existing exact 6,997,856-byte ledger.

Before seeing fresh outcomes, freeze predictions for the incumbent and three equal-budget alternatives.

- The proposed constrained allocation.
- Its reasoning-only counterpart.
- A matched exchange favored by conventional sensitivity or Eq. 8 where the proposed model disagrees.

Use disjoint non-benchmark histories first. Require correct directional predictions for both recipient benefit and donor harm, including at least one comparison between challengers. Reuse E-0184 for retrospective rejection only. Its observed layer numbers must never become hard-coded prices or calibration targets.

If that succeeds, run the established one-seed, 200 MATH plus 150 Zebra development comparison at the full 16,384-token cap. Reserve fresh two-seed generated accuracy for confirmation. This respects G-89, G-107 and G-110 (`process/goal_sources.md:144–149`, `process/directives.md:11–12`).

I estimate **3–6 GPU-hours for the initial experiment**, with additional time for the development verdict if the gates pass. This is a planning estimate. E-0184's `d1Wq03_00` took 1,095 seconds and `q3Bf_00` took 722 seconds (`jobs.jsonl:220,238`), while E-0183 used approximately 4.9 GPU-hours for nine evaluation lines. Time the intervention implementation before expanding the panel.

## Why this direction wins

**Continuing the current E-0185 course** is scientifically reasonable. Its runtime contraction check and read-direction intervention belong in the proposed experiment. The all-versus-subset factorial and first-divergence swaps could explain the puzzling 5.5-point reversal, but that explanation may yield no width price. Run the factorial alongside the primary test if capacity permits. Prioritize it if the new cost predicts monotonic improvements that the held-out interventions contradict.

**The strongest alternative is phase-dependent reallocation.** B2T's answer-boundary rescue suggests using different width plans during reasoning and answering, potentially avoiding the static tradeoff entirely. Its main uncertainties are state conversion error, peak memory during conversion, and whether affordable answer-phase upgrades reproduce FP32 restoration. A single equal-budget switch at the delimiter on fresh structured histories would be the next experiment if both phase costs predict correctly but no static allocation can satisfy them together. Starting with a new switching engine would delay the user's requested cost-model advance.

The key decision is whether the proposed head property survives a prospective comparison. If equal-energy controls behave alike, discard the read-direction explanation. If it predicts local decisions but fails on free continuation, prioritize trajectory branching and short nonlinear replay. If individual exchanges work but combinations fail, measure interactions before optimizing further. Each outcome changes the next model.

```review
direction: {next: "Test a benchmark-free, phase-specific width cost derived from the future readout of actual quad write errors. Run the missing fresh B2T retention reproduction in parallel, then freeze equal-byte donor and recipient forecasts.", why: "The project has established causal sensitivity to subsequent writes but lacks a head property that predicts affordable improvements across termination and answer retention. Existing-plan rankings have repeatedly failed under optimization.", evidence: "E-0184/log.md:39,58-61 and results/d1/finding_donor.md dn*f_00: W+ rescue 33.3 pp, Weq 0.0, Wq03 16.7 [0.0,33.3], corrected future donor damage 41.7 [20.8,64.6]. E-0184/results/exp3/finding.md q3Bf_00..04: answer-boundary retention 27.1 to 100%. E-0183/results/finding.md: B2T MATH 83.5 vs B2cT 21.0, finished Zebra retention 31.5. E-0179/log.md:20 C2DP -17.0 pp.", test: "On fresh non-benchmark traces compare equal-energy removal of future-read-visible, weakly visible and random write residual components within matched heads, for one write and a sustained window. Freeze the resulting two-phase model against reasoning-only and conventional-cost disagreement exchanges at 6,997,856 bytes. Require prospective donor, recipient and retention predictions before generated benchmark evaluation.", cost: "Estimated 3-6 GPU-hours for the initial test, contingent on replay timing. E-0184/jobs.jsonl:220,238 reports 1095 and 722 seconds for representative branch jobs. Add a full-cap one-seed development verdict only after passing.", decide: "If directional removal and held-out exchanges both succeed, test the retention-constrained allocation against HX1017+quad. If removal fails, reject read-direction sensitivity. If fixed-history predictions fail in free generation, test nonlinear branching. If accurate phase costs conflict under static allocation, test a single equal-budget delimiter switch. If the fresh format deficit is absent, repair the retention probe first."}
blockers: []
```