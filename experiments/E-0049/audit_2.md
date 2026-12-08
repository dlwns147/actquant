# Audit E-0049

## Recomputed verdict

**The recorded rows give `promote`. The preregistered equal-state-byte comparison is `unscorable`.** GGA lowered teacher-forced trace NLL on 190 of 200 items. The scored GGA arm used 4.7477 bits per state value against uniform’s 4.2500, an 11.7% advantage in storage. The uncertainty in the NLL estimate is small. The blocking issue is which comparison that estimate measures.

| Registered row, GGA minus uniform | Paired items | Value | Recomputed 95% interval | Decision |
|---|---:|---:|---:|---|
| Win, mean 4-bit NLL difference < 0 | 200 | −0.0116644 | [−0.0127922, −0.0105366] | Met |
| Kill, lower 95% bound > 0 | 200 | −0.0127922 | [−0.0139200, −0.0116644] | Unmet |

I recomputed both means and paired normal intervals from `per_unit.jsonl`. They agree with `metrics.json` and the displayed win interval in `summary.md`. The win margin is 20.3 paired standard errors below zero. For example, item `m0@4` contributes 0.1819654 − 0.2066676 = −0.0247022.

The kill statistic needs a qualification. `finalize.py` subtracts the same full-sample offset, 1.96 × 0.0005754, from every item. Its mean correctly reproduces the registered analytic lower bound. The interval in the kill row describes those shifted observations with the offset held fixed. A bootstrap that re-estimates the lower bound would also re-estimate the standard error in each draw. I did not run the scorer or reproduce its exact 2,000-draw percentile intervals.

## Per level and outputs

The registered rows contain one model, Qwen3.5-4B, one nominal width, 4 bits, and one task, teacher-forced MATH-500 reasoning traces. Each of those levels therefore has the overall row values above. The two observed trace-length levels both favor GGA.

| Recorded context-length level | Items | Win value [recomputed 95% interval] | Kill value [recomputed 95% interval] |
|---|---:|---:|---:|
| `trace_lt2048` | 22 | −0.010009 [−0.012300, −0.007718] | −0.011137 [−0.013428, −0.008846] |
| `trace_2048cap` | 178 | −0.011869 [−0.013103, −0.010636] | −0.012997 [−0.014230, −0.011763] |

The kill values reproduce the file’s global offset. Calculating the lower bound *within* each level gives −0.012300 and −0.013103, respectively. Both remain below the kill threshold. The registered metric has no observations for 6 bits, free generation, or lookup. Those endpoints have separate descriptive rows.

| Endpoint | Nominal 4-bit GGA versus uniform | Nominal 6-bit GGA versus uniform |
|---|---|---|
| Trace NLL by generated-token position | First 256 tokens favor uniform, +0.00365 [+0.00259, +0.00472]. Positions 256–1023 favor GGA, −0.00452 [−0.00567, −0.00337]. From 1024 onward, −0.02105 [−0.02297, −0.01912], 199 items. | Overall −0.00472 [−0.00504, −0.00440]. The first window includes zero, −0.00014 [−0.00042, +0.00014]. Later windows favor GGA by −0.00306 and −0.00714. |
| Free-running MATH-500, thinking off, 1,536-token cap | Accuracy 72.0% versus 67.5%, with 15 paired wins and 6 losses. GGA averaged 952 tokens versus 1,011 and had 51 length-cap failures versus 62. | Accuracy 74.0% versus 74.5%, with 7 wins and 8 losses. Mean lengths were 924 and 930 tokens. |
| Lookup at 4K, 8K and 16K | Both arms retrieved all 200 values. Two-token gold-answer NLL differences were −0.00386, −0.00427 and −0.00479. | Both arms retrieved all 200 values. NLL differences were −0.00102, −0.00103 and **+0.00111**. The confidence advantage reversed at 16K. |

I inspected the token-window intervals in `summary.md`. These windows measure position *within* a trace, which explains how both trace-length groups can favor GGA while the first 256 tokens favor uniform. At 4 bits, GGA’s mean KL to the FP reference fell from 0.03843 to 0.01924 and top-token agreement rose from 95.53% to 96.75%.

The outputs show what those changes mean for answers. On MATH item 17, GGA returned boxed π after 855 tokens and uniform reached the cap without a boxed answer. On item 242, GGA had better trace NLL (0.1772 versus 0.1965) but answered **32277**. Uniform correctly answered **32348**. Of the 15 free-generation wins at 4 bits, 13 recovered a uniform length-cap failure. On lookup `s490491-185`, both arms returned “frozen horse,” while GGA’s first-token margin fell from 5.12 to 3.38. The lookup code applies writeback quantization at the end of the document, so the 16K result measures retrieval after a long prefill.

## Validity

| Gate | Result | Evidence |
|---|---|---|
| Coverage | Pass | Six shards contain 200 traces, 200 free-generation items and 200 lookups, with ten arm records per item in each evaluation. Both decision rows contain 200 paired item differences. The locked minimum was one aggregate. |
| Production scoring path | Pass for the recorded arithmetic | `run.py` scores the same FP-generated target tokens in each arm. `finalize.py` pairs by item and emits GGA minus uniform. The supplied reference scorer applies the locked strict inequalities to the means. Smoke and full data were re-finalized under the item-level contract. |
| Fit/evaluation separation | Pass for the decision endpoint | Allocation uses 32 WikiText-2 training segments of 2,048 tokens. MATH-500 evaluation items do not enter the allocator. Lookup keys and gold values use fresh seed 490491. Lookup filler also comes from WikiText-2 train, so filler-text disjointness is unverified. |
| Matched baseline | **Fail** | Both decision arms use STEP quantization on identical tokens. GGA has 32 FP16 pivots and extra INT2 scale storage. The no-pivot `gga4_eq` still uses 4.4243 bits/value. The closest pivot control, `uni4p`, uses 4.7396 against 4.7477. |
| Registered rival | Pass for the GGA implementation | The code accumulates squared future-state adjoint × quantization-residual costs over 64 snapshots, then applies the two-stage global allocator to 768 heads. Per-head costs, widths and pivots are recorded. The paper’s nominal allocator charges an FP16 pivot as an INT8 slot. |
| Job exits | Pass for completion and return codes. Fail for exact timestamps. | Both smoke jobs and all six full shards have matching run identities, START stamps, EXIT 0 stamps and `end` records with `rc: 0`. Ledger `end` times are later than the log exits. For example, shard 0 exited at 1796742726 and its ledger records 1796742775. |
| Preregistration lock | Pass | The recomputed SHA-256 matches `prereg.lock` exactly: `e51bdce3be2e54e607518f2d53a1be44046a78d81317156198712462b0cf36b6`. |
| Sanity and smoke | Pass on the smoke. Full-run parity passes KL and misses exact top-1 agreement. | Smoke adjoint error was 3.5×10⁻⁸, readout error 0.0023, and stock-versus-FP KL 0.00026. The two smoke differences, +0.009321 and −0.004581, reproduce the +0.002370 win statistic. Across full shards, parity KL was 0.000135–0.000424 and top-1 agreement was 0.9912–0.9990. |
| Smoked code used | Pass on the recorded revision history | Smoke2 and full jobs have different bundle hashes. The smoke record attributes the difference to adding the host-side finalization script. The later item-level finalizer was applied to both sets of saved outputs. Historical snapshots were unavailable for an independent bytewise comparison. |
| Citations | Pass | The preregistered GGA paper exists under the stated identifier and reports the allocation-only result. The STEP quantizer paper cited by the implementation also exists. [Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows](https://arxiv.org/abs/2610.39931) · [STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization](https://arxiv.org/abs/2609.38169) |
| Aggregates and figures | Pass for the decision rows | Both registered means agree with `metrics.json`. The summary table agrees to rounding. The supplied results contain no standalone figure. |

**Code and scope.** The closest 4-bit control still favors GGA by −0.00576 [−0.00660, −0.00491] at a residual difference of 0.0081 bits/value. That is evidence for a near-matched comparison. No measured bound converts it into the exact equal-byte effect. At 6 bits there *is* an equal-byte contrast: `gga6_eq` and `uni6` both use 6.2500 bits/value, with trace NLL difference −0.00457 [−0.00489, −0.00426]. The decision rule specifies 4 bits.

The lookup classifier accepts any continuation after the first two matching words. On `s490491-194`, it counted naïve INT4’s “happy tiger er.” as correct for a value-only request. Enforcing that instruction removes at least one of its 123 credited answers. This affects a descriptive control. Neither registered row uses that classifier.

**Could not check.** The blind packet does not contain the requested pre-run comparison of E-0047 against the paper, so I could not verify its timing, completeness, or the earlier 84% disagreement figure. The exact-byte 4-bit NLL contrast is the missing quantity that could change the decision. The scorer’s full-run bootstrap intervals were also unavailable in the blind packet. The intervals labeled recomputed above use paired item standard errors.

```audit
pass: false
verdict: unscorable
interval: "Recorded nominal 4-bit win −0.0116644 [−0.0127922, −0.0105366]; kill −0.0127922 [−0.0139200, −0.0116644], paired normal 95%. Equal-state-byte 4-bit interval unavailable."
blocking:
  - class: D
    flip: "promote -> unscorable"
    bound: "The scored arms use 4.7477 and 4.2500 bits/value. Even the closest pivot control differs by 0.0081 bits/value. Its NLL difference is −0.00576 [−0.00660, −0.00491]."
    finding: "The deciding contrast changes both allocation and state storage. The exact equal-byte 4-bit effect required by the preregistration is unidentified."
    fix: "Constrain the allocator using payload plus scale bytes, charge FP16 pivots at their stored width, and score against uniform under the same storage budget on the saved evaluation traces."
nonblocking:
  - class: V
    flip: "nominal promote -> nominal promote for full-trace NLL"
    bound: "The first 256 tokens favor uniform by +0.00365 [all 95% interval endpoints positive]. On item 242 GGA lowered trace NLL but changed the correct answer 32348 to 32277. At 6 bits free-generation accuracy changed by −0.5 percentage points."
    finding: "The measured advantage concerns fidelity to FP reasoning traces, is strongest late in decoding, and does not establish a general answer-accuracy gain."
    fix: "Record the nominal result as a full-trace fidelity gain on Qwen3.5-4B. Report free-answer accuracy and lookup confidence as separate endpoints."
```