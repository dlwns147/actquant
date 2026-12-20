## B1
- name: Projected error growth
- cause: Repeated rounding accumulates readout damage. E-0170 quad/nearest error ratios fall from approximately 1.03 to 0.70 between writes 63 and 511.
- objective: Let E and L be mean squared projected readout errors at lags 32–128 and 160–512. Minimize the DP sum of max(0,L+176*(L-E)/256), averaging traces equally.
- changed_choice: Replay uninterrupted width-specific histories. At every 512-write block measure all sixteen stride-32 errors, with no direction filter. Compute E and L, then allocate by the extrapolated endpoint.
- incumbent_choice: HX1017 gives L17 H16 three bits and H27 two. Eq. 8 opposes exchanging them.
- example: E-0165 held-out fork-MSE band gains -0.0023 and +0.0062 imply +0.0120 endpoint gain. Exchange H16 and H27 at zero byte difference. Predict the sign survives unfiltered quad replay.
- predicted: 79.3 ± 4 MATH / 86.5 ± 4 ZebraLogic. Assume recovery of roughly 12 percent of the historical 12.58 / 5.22 pp completion contrast.
- rival_predicts: HX1017 77.8 / 85.9. Flat projected-MSE control and failed mechanism approximately 76 / 84 ± 6 pp.
- falsifier: Retire if frozen exchanges fail to improve held-out endpoint error over Eq. 8 exchanges, or the locked allocation loses resolved accuracy to HX1017.
- control: Uniform mean projected error over the same sixteen reads.
- nearest_method: STEPQuant lifetime allocation and E-0165 K4. Measure temporal growth of full projected error without lifetime weights or retained-direction filtering.
- cost: Adapt E-0165 replay, estimated two engineering days and 6–10 GPU-h calibration. No new runtime operations or bytes. HX1017 quad measured 2456 tok/s, new speed unknown.

## B2
- name: Decision-boundary exposure
- cause: Finite residual perturbations disrupt answer production. Eight of nine examined finished ZebraLogic failures were unparsed.
- objective: For layer l estimate S_l as mean inverse squared token-flip radius. Price head h at width b by S_l times its mean squared projected readout error. Assume locally planar boundaries and isotropic disturbances.
- changed_choice: At every 32nd calibration token inject a unit Gaussian direction normalized to length one after the layer output. Double radius from the teacher residual RMS until the common-randomness sampled token changes, then bisect eight times. Stop at twice residual norm and assign zero sensitivity to uncrossed directions. Replay only the remaining layers for that token with fixed prefix caches. Average over tokens, then solve DP.
- incumbent_choice: HX1017 retains L22 H12 at three bits and H16 at two.
- example: E-0165 discovery exchange L22 H12 to two and H16 to three costs Eq. 8 +0.14039 but saves 50.9353 times positive S_22 in this price. Same bytes.
- predicted: 78.3 ± 5 MATH / 88.1 ± 5 ZebraLogic. Assume one quarter recovery of the estimated 8.87 pp answer-production gap on ZebraLogic and little MATH gain.
- rival_predicts: HX1017 77.8 / 85.9. Constant-sensitivity control and failed mechanism approximately 76 / 84 ± 6 pp.
- falsifier: Retire if measured layer sensitivity fails to improve held-out token-flip ordering over constant sensitivity, or locked accuracy loses to HX1017.
- control: Set every layer sensitivity to one, retaining identical quad replay.
- nearest_method: Counterfactual-Faithful Quantization, arXiv 2605.17160, preserves teacher decisions at recourse points. Here finite token-boundary radii price recurrent head widths without training.
- cost: Estimated three engineering days, shared replay plus 8–15 GPU-h batched suffix probes. Smoke and project before proceeding. Budget 30 GPU-h for shared verdicts, total target below 64 GPU-h. No runtime operations or extra storage. Speed requires measurement.
