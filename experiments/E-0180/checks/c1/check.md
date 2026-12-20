**The main finding holds.** Subtractive Weyl collapses on both tasks. However, the decoder validation claim is unsupported, and the replay interpretation contains numerical errors.

### Independent recomputation

I matched all 200 MATH and 150 Zebra item IDs across the scored arms, including historical controls. Seeds and prompt lengths agree, and capped responses score zero.

| Arm | MATH correct / capped | Zebra correct / capped |
|---|---:|---:|
| weylsd | 18 / 156 | 2 / 117 |
| weyl rerun | 135 / 60 | 118 / 28 |
| quad rerun | 161 / 31 | 122 / 25 |
| nearest rerun | 134 / 60 | 112 / 36 |

All reported accuracy differences, finished accuracies, cap rates and solution-retention figures reproduce. The reported bootstrap intervals match `results/poc/results_analysis180.json` and agree with independently calculated paired bootstrap distributions within sampling variation.

Recomputing the replay from `results/p1/ref_{zebra,dsr}.json:1` using `code/dith180.py:55` reproduces all 32 checkpoint values.

### Problems

- **Decoder validation.** `results/qual/kt_dm7.json:18-24` records zero decoder values tested. The actual decode-path comparison in `code/d170.py:168-186` records 222 discrepancies above its threshold, with maximum relative error 0.00929. The separate prompt-join and encoding-stage checks genuinely pass.
- **Incorrect replay ratios.** At step 63, weylsd error is 8.49× nearest on Zebra and 6.95× on DeepScaleR, exceeding the claimed 2–3×. At step 511, ordinary Weyl is 2.96× and 2.82× nearest, respectively.
- **Concentrated divergence.** Layer 22 accounts for 99.994% and 99.9997% of final weylsd squared error. The aggregate collapse is real, but the proposed constant-residual mechanism remains unproven.
- **Token comparability.** The archived scored rows confirm matching lengths and scores for all 200 quad reference items. They omit `gen_ids`, preventing independent verification of token equality or divergence positions.

The qualification tests also use DB7, whereas the reported generation experiment uses HX1017 (`code/stages/qual180.sh:7-13`).

```text
verdict: problem
level: recomputed
problems: [finding.md:11 unsupported zero decoder difference (results/qual/kt_dm7.json:18-24), finding.md:26 incorrect Weyl/nearest ratio (results/qual/replay_zebra.log:25), finding.md:58 incorrect early error ratios and unestablished mechanism (results/p1/ref_zebra.json:1, results/p1/ref_dsr.json:1), finding.md:53-54 token comparisons unverifiable from archived scores (../E-0169/code/score169.py:18-25)]
settle_by: One instrumented HX1017 DM7 kernel replay comparing actual pre-update decoded tiles against independent Torch reconstruction at every write, including layer 22 and slot changes, with signed residuals and per-head errors logged. Estimated 5–15 GPU-minutes.
```