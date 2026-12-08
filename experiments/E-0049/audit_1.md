# Audit E-0049

## Recomputed verdict

**Unscorable under the supplied production rule.** The numerical rows favor promotion. Each registered metric, however, has only one unit in the full-run score file. The reference scorer explicitly flags that condition as a problem, returns no bootstrap interval, and disallows a decisive verdict from inputs with problems. The 200 underlying item pairs provide evidence about the effect, so this is distinct from a hold caused by a wide interval. [Reference scorer](./scripts/score.py) · [Registered rows](./experiments/E-0049/results/per_unit.jsonl)

| Locked row, group `all` | Recomputed value | Threshold result | Production 95% interval |
|---|---:|---|---|
| Win, `gga_minus_uniform_nll_4bit` | −0.01166443 NLL/token | Below zero, met | Unavailable, one aggregate unit |
| Kill, `gga_minus_uniform_nll_4bit_lower95` | −0.01279222 NLL/token | Above zero, unmet | Unavailable, one aggregate unit |

Subtracting the recorded arm means gives `0.14973841 − 0.16140284 = −0.01166443`. The lower bound and mean imply a paired SE of 0.0005754 and a symmetric 95% interval of **[−0.01279222, −0.01053664]**. Zero is about 20 SEs from the mean. I reconstructed that interval from the two aggregate rows and checked it against the paired summary. I did not independently re-estimate the SE from the 200 shard pairs. The kill statistic is itself the lower endpoint and has no separately estimated interval. All stored metric names and values agree between `metrics.json` and `per_unit.jsonl`. [Metrics](./experiments/E-0049/results/metrics.json) · [Paired summary](./experiments/E-0049/results/summary.md)

## Per level and outputs

For **both** registered rows, filtering separately to model `Qwen3.5-4B`, state bits `4`, task `math500_trace`, or context length `all` gives the respective value above and one unit. Each other recorded level gives zero units for both rows: bits `6` and `32`, tasks `math500_gen` and `lookup`, the three trace windows, and lookup lengths `4096`, `8192`, and `16384`. The separately named diagnostic metrics supply the following breakdown. Their window intervals were inspected in the paired summary.

| Trace position | 4-bit GGA − uniform NLL/token [95% interval] | 6-bit GGA − uniform NLL/token [95% interval] |
|---|---:|---:|
| First 256 tokens | +0.00365 [+0.00259, +0.00472] | −0.00014 [−0.00042, +0.00014] |
| 256–1023 | −0.00452 [−0.00567, −0.00337] | −0.00306 [−0.00339, −0.00274] |
| 1024 onward | −0.02105 [−0.02297, −0.01912] | −0.00714 [−0.00767, −0.00660] |
| Whole trace | −0.01166 [−0.01279, −0.01054] | −0.00472 [−0.00504, −0.00440] |

**Trace fidelity.** At four bits, GGA wins on 190/200 whole traces and loses over the first 256 tokens on average. KL to floating point reverses in the same direction, from +0.00100 early to −0.03097 late. Whole-trace top-1 agreement rises from 95.53% to 96.75% despite greater initial state reconstruction error, 0.118 versus 0.097. Of 200 traces, 178 reach the 2,048-token cap. [Trace summary](./experiments/E-0049/results/summary.md) · [Trace-length breakdown](./experiments/E-0049/results/examples.md)

**Generated MATH answers.** With thinking disabled and a 1,536-token cap, four-bit accuracy rises from 67.5% to 72.0% (15 paired wins, six losses). Mean length falls from 1,011 to 952 tokens, with 62 versus 51 length-cap failures. Item 17 illustrates a recovered answer: GGA boxes π in 855 tokens while uniform reaches the cap. Item 242 illustrates the limit of the decision metric: GGA improves trace NLL from 0.1965 to 0.1772 yet boxes 32,277, while uniform returns the correct 32,348. At six bits, GGA improves trace NLL but accuracy falls from 74.5% to 74.0% (seven wins, eight losses). The paper’s MATH evaluation allowed 100K tokens and reports a 30.33K mean length for four-bit GGA on this model. These results support a trace-fidelity claim more directly than a long-reasoning accuracy claim. [Recorded examples](./experiments/E-0049/results/examples.md) · [Paper, Appendix C](https://arxiv.org/html/2610.39931v1)

**Lookup.** GGA and uniform return the correct record on all 200 prompts at both budgets. Four-bit answer-NLL differences at 4K, 8K, and 16K are −0.00386, −0.00427, and −0.00479. Mean first-token margins improve from 7.69/7.23/7.16 to 8.41/8.06/7.86. At six bits the NLL differences are −0.00102, −0.00103, and **+0.00111**. Both four-bit arms generate “frozen horse.” on prompt 185, although GGA assigns the answer higher NLL, 0.0424 versus 0.0108. The long document runs through floating-point prefill before quantization at the question boundary. Length here measures how much context precedes that boundary. [Lookup implementation](./experiments/E-0049/code/run.py) · [Lookup outputs and margins](./experiments/E-0049/results/examples.md)

## Validity

- **Coverage — pass.** Each locked row has the one aggregate unit specified in the prereg. The six shards contain 200 traces and 2,000 records in each of teacher forcing, generation, and lookup, consistent with 200 items across ten arms. The production scorer imposes a separate interval requirement.
- **Production scorer — fail.** `finalize.py` uses the metric name as the unit ID and writes one value per decision row. The supplied scorer flags both full-run rows. Its verdict assignments are redacted, so I applied the visible checks and documented invalid-input rule by inspection. The smoke score’s zero-width singleton intervals are inconsistent with the supplied scorer’s explicit singleton guard. [Finalizer](./experiments/E-0049/code/finalize.py) · [Smoke score](./experiments/E-0049/results/smoke/score.json)
- **Fit/evaluation leakage — pass for decision units.** Allocation uses WikiText-2 train. Evaluation uses sampled MATH-500 test problems and fresh synthetic key–value assignments with seed 490491. Lookup filler also comes from WikiText-2 train, so its source text is shared, but its generated targets do not enter calibration. [Calibration](./experiments/E-0049/code/calib.py) · [Data construction](./experiments/E-0049/code/common49.py)
- **Matched baseline — fail.** The registered `gga4 − uni4` contrast uses the same input, writeback schedule, and STEP quantizer, but GGA’s DP charges eight bits for each of 32 pivots stored at 16 bits. Across 768 heads this gives **4⅓ versus 4 representation bits per value** before scale metadata. The six-bit comparison similarly uses 6⅓ versus 6. The no-pivot control preserves the four-bit payload mean and still improves NLL by −0.01201 [−0.01310, −0.01093]. Its INT2 heads require extra row scales, so that control also lacks a demonstrated equal-total-byte comparison. [Allocator](./experiments/E-0049/code/calib.py) · [Quantizer and arm tables](./experiments/E-0049/code/common49.py)
- **Registered rival — pass for the implemented GGA method.** The code computes future-writeback adjoints, weights squared candidate residuals per head, and applies the two-stage global DP with pivots. Calibration uses 32 × 2,048 WikiText tokens and 64 snapshots. The paper’s gain is over STEP’s allocation, whereas this prereg explicitly asks for uniform. The requested preliminary E-0047 deviation audit and the old implementation were unavailable in this packet. [GGA method and calibration appendix](https://arxiv.org/html/2610.39931v1) · [Calibration implementation](./experiments/E-0049/code/calib.py)
- **Job exits — fail independent verification.** Both smoke launches and all six full launches have matching run IDs with `rc=0` end records. The full finalization marker names all six shards. The cited logs and scheduler records are absent, so I could not compare actual START/EXIT stamps for any of the eight jobs. [Job ledger](./experiments/E-0049/jobs.jsonl) · [Finalization marker](./experiments/E-0049/results/finalize.done)
- **Prereg lock — pass.** The recomputed SHA-256 is `e51bdce3be2e54e607518f2d53a1be44046a78d81317156198712462b0cf36b6`, exactly matching the lock. [Preregistration](./experiments/E-0049/prereg.md) · [Lock](./experiments/E-0049/prereg.lock)
- **Sanity tests — pass in smoke, fail exact top-1 tolerance in production.** Smoke meets its adjoint, readout, and parity tolerances. All six production parity checks meet KL < 0.001, but top-1 agreement ranges from 0.9912 to 0.9990 against the stated target of 1.0. These checks compare two floating-point paths and do not establish a change in the paired GGA–uniform direction. [Smoke tolerances](./experiments/E-0049/results/smoke/smoke.md) · [Production parity example](./experiments/E-0049/results/tf/parity_shard3.json)
- **Smoked execution code — pass.** Excluding the reporting script `examples.py` reproduces the recorded full-run hash `38ffc05d…`. Also excluding the added shell finalizer reproduces the smoke hash `0201531f…`. The calibration, evaluation, and Python finalization sources are covered by both hashes.
- **Citation — pass.** The prereg’s external reference exists with the title *Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows*. Its allocation-only comparison and calibration method are identifiable in the paper. The internal E-0047 numerical claims could not be independently checked from this packet. [arXiv:2610.39931](https://arxiv.org/abs/2610.39931)
- **Aggregates and figures — pass for supplied artifacts.** The metric/value comparison agrees throughout, and the two decision values agree with the summary to displayed precision. No result figures were supplied.

```audit
pass: false
verdict: unscorable
interval: "Production 95% CI unavailable for both singleton rows. Underlying paired trace-NLL interval reconstructed from the stored mean and lower bound: [-0.01279222, -0.01053664]."
blocking:
  - class: D
    flip: "threshold-only promote -> unscorable"
    bound: "Both full-run decision rows have n=1 in the scorer despite 200 available item pairs."
    finding: "The production rule flags singleton full-run inputs and cannot issue a valid promotion."
    fix: "Use the existing paired shard records to emit one NLL difference per item and score the kill condition from the lower bound of that paired distribution. Preserve the locked submission and identify the repaired scoring contract."
nonblocking:
  - class: V
    flip: "unscorable -> unscorable"
    bound: "32 FP16 pivots add 0.333 payload bits/value over uniform at each nominal budget. The no-pivot four-bit control still gains 0.01201 NLL/token before accounting for scale bytes."
    finding: "The observed gain supports GGA at the nominal budget. The registered contrast does not establish its gain at equal state bytes."
    fix: "Report the existing result at nominal budget. For the equal-byte claim, charge each candidate for payload and scales and match the uniform total."
  - class: V
    flip: "unscorable -> unscorable"
    bound: "Four-bit trace NLL worsens by 0.00365 in the first 256 tokens and improves by 0.02105 after token 1024. Six-bit generation accuracy changes by -0.5 percentage points and lookup accuracy is tied throughout."
    finding: "The consistent benefit is fidelity later in teacher-forced traces on Qwen3.5-4B. Task success and early-token fidelity have different outcomes."
    fix: "Record the effect as a late-trace NLL gain and report generated-answer accuracy and lookup accuracy as separate endpoints."
```