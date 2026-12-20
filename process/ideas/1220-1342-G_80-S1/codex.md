Eq. 8 spends too much precision protecting expensive isolated writes. HX1017 beats its allocation while carrying 70 fewer two-bit heads. The two proposals below distinguish accumulated readout damage from sensitivity to that damage.

Both examples use **measured historical exchanges under nearest rounding**. Their ordering under quad is a prospective prediction. Neither uses benchmark correctness, caps or parsing outcomes for calibration.

### 1. Price the temporal growth of projected error

A persistent disturbance grows as successive writes accumulate. A transient disturbance can be large immediately and disappear. Charging both equally can misallocate precision.

For each head and width, measure squared error in its gated, normalized, output-projected contribution against fp32 state. Fit an affine error trajectory from early and late observations. Price its predicted error at the final observation, retaining the intercept so immediate damage still costs something.

E-0165 provides a concrete reversal. Moving L17 H16 from 3→2 and H27 from 2→3 costs zero extra bytes. Eq. 8 opposes it by 0.00379. Fork-MSE gains were −0.0023 early and +0.0062 late. With mean observation lags 80 and 336, the extrapolated gain at 512 is **0.0062 + 176(0.0062+0.0023)/256 = 0.0120**.

The failed K4 price projected error onto the direction of one retained write and discarded unresolved directions. This proposal measures the entire projected error trajectory, including directions orthogonal to that write. Its critical assumption is approximately affine growth over the observed interval.

### 2. Price displacement across token decision boundaries

A typical residual perturbation may be harmless in one layer and enough to change the sampled token in another. Estimate this conversion directly using controlled, finite perturbations. This avoids E-0174’s prohibitively expensive long rollout forks.

For each captured layer, measure the displacement needed to change the teacher’s sampled token along random residual directions, using common sampling randomness. Under locally planar boundaries and approximately isotropic error directions, squared displacement divided by squared boundary distance measures exposure to a decision change.

At L22, exchanging H12 from 3→2 and H16 from 2→3 reduces measured fork MSE by **50.9353**, while Eq. 8 charges **+0.14039**. The proposed layer-specific positive conversion preserves this reversal. Its additional prediction is that the relative value of exchanges across layers changes with measured boundary sensitivity.

### Common implementation and verdict

Use 12 nonbenchmark 16K calibration traces, split six discovery and six untouched, with real 128-token prefill, fixed K3, stride-32 observations, PW-S8 and actual quad on two-bit heads. Replay all five widths independently per head using identical captured inputs. Solve exact per-head DP over widths 2/3/4/6/8, including audited metadata within 6,998,368 B. Freeze exchanges and plans before validation.

Neither price reduces to [GGA](https://arxiv.org/abs/2610.39931) without replacing measured disturbances with gradient-weighted isolated residuals. Constant isotropic propagation recovers the persistence rationale of [PACE](https://arxiv.org/abs/2610.29545) and [STEPQuant](https://arxiv.org/abs/2609.38169). Their scalar lifetime assumptions are testable restrictions here.

Forecasts below are subjective development-scale estimates. The ± values represent model uncertainty, not measured standard errors. Require paired two-seed accuracy against HX1017, DB7, G7 and R6 under identical quad/PW. Audit codec parity and reserved manifests first.

```remedies
remedies:
- name: "Projected error growth"
  cause: "Repeated rounding accumulates readout damage. E-0170 quad/nearest error ratios fall from approximately 1.03 to 0.70 between writes 63 and 511."
  objective: "Let E and L be mean squared projected readout errors at lags 32–128 and 160–512. Minimize the DP sum of max(0,L+176*(L-E)/256), averaging traces equally."
  changed_choice: "Replay uninterrupted width-specific histories. At every 512-write block measure all sixteen stride-32 errors, with no direction filter. Compute E and L, then allocate by the extrapolated endpoint."
  incumbent_choice: "HX1017 gives L17 H16 three bits and H27 two. Eq. 8 opposes exchanging them."
  example: "E-0165 held-out fork-MSE band gains -0.0023 and +0.0062 imply +0.0120 endpoint gain. Exchange H16 and H27 at zero byte difference. Predict the sign survives unfiltered quad replay."
  predicted: "79.3 ± 4 MATH / 86.5 ± 4 ZebraLogic. Assume recovery of roughly 12 percent of the historical 12.58 / 5.22 pp completion contrast."
  rival_predicts: "HX1017 77.8 / 85.9. Flat projected-MSE control and failed mechanism approximately 76 / 84 ± 6 pp."
  falsifier: "Retire if frozen exchanges fail to improve held-out endpoint error over Eq. 8 exchanges, or the locked allocation loses resolved accuracy to HX1017."
  control: "Uniform mean projected error over the same sixteen reads."
  nearest_method: "STEPQuant lifetime allocation and E-0165 K4. Measure temporal growth of full projected error without lifetime weights or retained-direction filtering."
  cost: "Adapt E-0165 replay, estimated two engineering days and 6–10 GPU-h calibration. No new runtime operations or bytes. HX1017 quad measured 2456 tok/s, new speed unknown."
- name: "Decision-boundary exposure"
  cause: "Finite residual perturbations disrupt answer production. Eight of nine examined finished ZebraLogic failures were unparsed."
  objective: "For layer l estimate S_l as mean inverse squared token-flip radius. Price head h at width b by S_l times its mean squared projected readout error. Assume locally planar boundaries and isotropic disturbances."
  changed_choice: "At every 32nd calibration token inject a unit Gaussian direction normalized to length one after the layer output. Double radius from the teacher residual RMS until the common-randomness sampled token changes, then bisect eight times. Stop at twice residual norm and assign zero sensitivity to uncrossed directions. Replay only the remaining layers for that token with fixed prefix caches. Average over tokens, then solve DP."
  incumbent_choice: "HX1017 retains L22 H12 at three bits and H16 at two."
  example: "E-0165 discovery exchange L22 H12 to two and H16 to three costs Eq. 8 +0.14039 but saves 50.9353 times positive S_22 in this price. Same bytes."
  predicted: "78.3 ± 5 MATH / 88.1 ± 5 ZebraLogic. Assume one quarter recovery of the estimated 8.87 pp answer-production gap on ZebraLogic and little MATH gain."
  rival_predicts: "HX1017 77.8 / 85.9. Constant-sensitivity control and failed mechanism approximately 76 / 84 ± 6 pp."
  falsifier: "Retire if measured layer sensitivity fails to improve held-out token-flip ordering over constant sensitivity, or locked accuracy loses to HX1017."
  control: "Set every layer sensitivity to one, retaining identical quad replay."
  nearest_method: "Counterfactual-Faithful Quantization, arXiv 2605.17160, preserves teacher decisions at recourse points. Here finite token-boundary radii price recurrent head widths without training."
  cost: "Estimated three engineering days, shared replay plus 8–15 GPU-h batched suffix probes. Smoke and project before proceeding. Budget 30 GPU-h for shared verdicts, total target below 64 GPU-h. No runtime operations or extra storage. Speed requires measurement."
```