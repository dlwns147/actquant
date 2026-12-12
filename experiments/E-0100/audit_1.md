# Audit E-0100

**HOLD under the locked rule.** On 400 paired MATH items, compressing the recurrent state with GGA@44 cost more accuracy per reference-length MB than reducing KV4 to KV3 in every uncapped bin above 4K. The shortest bin decides the verdict. Its estimated difference was **+0.073 points/MB**, with a paired 95% interval of **[−0.503, +0.460]**. Both signs fit the data, so neither FLIP nor KV-ALWAYS passes.

The distinction between **reference-length bytes and allocated bytes** matters here. The production engine reserved a fixed KV arena. Using its recorded per-slot byte difference makes even the shortest bin positive, **+0.289 [ +0.092, +0.491 ]**. The registered HOLD therefore applies to the reference-length calculation. It cannot be carried over to this engine’s reserved KV capacity.

## Recomputed verdict

I matched all 400 `d_per_mb/all_bins` values against an independent reconstruction from each item’s R, K and S outcomes, its FP reference length and the byte inputs. The maximum discrepancy was below \(4\times10^{-15}\) points/MB. I recomputed the intervals with 10,000 paired item resamples within each bin, recalculating mean reference length in each resample. The simultaneous column uses 99% intervals per bin, matching the analyzer’s conservative five-bin interval convention. The Holm-adjusted p-values are inspected values from the verdict record. [Per-unit rows](../../results/per_unit.jsonl) · [Verdict record](../../results/verdict_record.json) · [Analyzer](../../code/finalize100.py:88)

| FP output bin | Paired items | KV MB at reference length | S − K cost, points/MB | Recomputed 95% | Recomputed simultaneous interval | Recorded Holm p |
|---|---:|---:|---:|---|---|---:|
| <4K | 76 | 5.6 | +0.073 | [−0.503, +0.460] | [−0.724, +0.553] | .6557 |
| 4–8K | 106 | 12.5 | +0.836 | [+0.522, +1.154] | [+0.425, +1.267] | .0005 |
| 8–16K | 101 | 23.9 | +1.645 | [+1.365, +1.907] | [+1.289, +1.981] | .0005 |
| 16–32K | 82 | 47.6 | +1.121 | [+0.883, +1.363] | [+0.816, +1.439] | .0005 |
| FP capped | 35 | 67.5 | +0.491 | [+0.218, +0.788] | [+0.133, +0.903] | .0006 |

- **Win, shortest below zero — fail.** The point estimate is positive and its interval crosses zero. R solved 75/76 items, K solved 74 and S solved 65. The KV accuracy cost in this bin rests on one net answer.
- **Win, longest above zero — pass.** The 16–32K estimate clears zero after multiplicity adjustment. The separate FP-capped stratum also clears zero under the locked sign test, so interpreting it as the last stratum leaves the overall decision unchanged.
- **Kill, every bin above zero — fail.** The shortest bin fails. The generic scorer’s pooled `all_bins` mean is +0.924 [ +0.752, +1.082 ], recomputed from item contributions. A positive pooled mean cannot establish the registered conjunction.

The recorded **INCONCLUSIVE** label agrees. There is one gate-level disagreement. The analyzer adds an observed-effect ≥ minimum-detectable-difference requirement absent from the lock. It suppresses the FP-capped S result because +0.491 falls below 0.498, although the adjusted interval excludes zero. Its column labeled “Holm-level interval” uses a fixed Bonferroni cutoff, while the p-values use step-down Holm. Neither implementation choice changes the primary HOLD. [Locked decision rule](../../prereg.md) · [Resolution flags](../../code/finalize100.py:103)

## Per level and outputs

The shortest-bin sign also varies by difficulty and item source. The 16–32K sign is positive at all three difficulty levels and in both source halves. Entries below are recomputed point estimates in points/MB, using the registered bin denominators. Subgroup intervals were not recomputed.

| Subgroup | <4K | 4–8K | 8–16K | 16–32K | FP capped |
|---|---:|---:|---:|---:|---:|
| Level 3 | −0.086 | +0.829 | +1.740 | +1.312 | +0.883 |
| Level 4 | +0.318 | +0.208 | +1.728 | +1.146 | +0.289 |
| Level 5 | +0.233 | +1.252 | +1.489 | +1.036 | +0.483 |
| E-0090 half | −0.250 | +0.600 | +1.929 | +1.166 | +0.566 |
| New 200 | +0.495 | +1.011 | +1.343 | +1.073 | +0.412 |

**The main loss was failure to finish reasoning.** Of 312 answers R got right, S retained 136 and capped on 176. In the 16–32K bin, 43 of R’s 44 correct answers became S caps. K capped on 14 of those 44 and recovered nine answers R had capped on. This distinction is visible in the generated text. For `math|244`, R and K counted the divisors of 90 and received credit for 12 after 23,039 and 23,326 tokens. At token 32,768, S was still debating whether the arithmetic sequence could stop at 91. On `math|104`, S retained credit but took 29,533 tokens against R’s 3,723, despite the item belonging to the FP <4K bin. [Retained outputs](../../results/outputs.jsonl) · [Transition counts](../../results/tables.md)

| S outcome or R→S transition | n | <4K | 4–8K | 8–16K | 16–32K | FP capped |
|---|---:|---:|---:|---:|---:|---:|
| Finished | 146 | −0.31 | +0.09 | +0.12 | 0.00 | −0.21 |
| Capped with reasoning open | 252 | +2.33 | +1.83 | +1.90 | +1.13 | +0.58 |
| Capped after reasoning closed | 2 | — | +2.33 | +2.33 | — | — |
| Correct | 140 | −0.31 | +0.10 | +0.13 | 0.00 | −0.21 |
| Finished wrong | 6 | — | 0.00 | 0.00 | — | — |
| Correct → capped | 176 | +2.33 | +1.92 | +1.99 | +1.65 | +1.67 |
| Correct → correct | 136 | −0.28 | 0.00 | 0.00 | 0.00 | 0.00 |
| Capped → capped | 65 | — | +2.67 | +2.09 | +0.52 | +0.13 |
| Wrong → capped | 13 | — | 0.00 | +1.05 | +1.05 | — |
| Capped → correct | 4 | −2.33 | +5.67 | +1.86 | — | −0.85 |
| Wrong → wrong | 5 | — | 0.00 | 0.00 | — | — |
| Capped → wrong | 1 | — | 0.00 | — | — | — |

These are descriptive means conditional on the observed outcome. The positive long-bin contrast comes predominantly from items on which S exhausted the token budget. The token signals agree with the output inspection.

| Production arm | Correct / 400 | Capped | Mean tokens | Mean item-median margin | Mean entropy | Mean token log-probability |
|---|---:|---:|---:|---:|---:|---:|
| R · KV4, fp32 state | 312 | 70 | 15,818 | 6.30 | .385 | −.313 |
| K · KV3, fp32 state | 305 | 78 | 15,861 | 6.25 | .386 | −.314 |
| S · KV4, GGA@44 state | 140 | 254 | 24,959 | 5.22 | .436 | −.355 |
| Sb · KV4, bf16 state | 217 | 169 | 20,091 | 6.03 | .399 | −.325 |

The descriptive **Sb** contrast also leaves the shortest bin unresolved. In ascending bin order, its recomputed differences and paired 95% intervals were **−0.181 [−0.743, +0.209]**, **+0.337 [+0.075, +0.600]**, **+1.808 [+1.403, +2.206]**, **+1.545 [+1.175, +1.928]** and **+0.412 [−0.029, +0.866]**. The 4–8K result is sensitive to the adjustment convention. Its recorded Holm p is .0339, while its fixed five-bin interval crosses zero. Sb, K2 and S5 have no vote in the registered decision. Production timing records confirm that K2 used uniform KV2 with fp32 state and S5 used KV4 with GGA plus a pure-write window. The finalized metrics omit the two dose arms, so the addendum’s second-point dose curves are unverified. [Arm metrics](../../results/metrics.json) · [Production configurations and timings](/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0100/raw98g)

## Validity

- **PASS — full-run coverage.** Each primary arm has the same 400 evaluation IDs, 200 per source. The five bin counts sum to 400. The verdict record says `smoke: false`, and production outputs and timing records corroborate completion.
- **PASS — production scorer.** The finalizer calls `finalize87.score` with cap 32,768. The underlying MATH scorer requires a stop before the cap, closed reasoning and an equivalent final boxed answer. All cap categories received zero credit. I inspected token IDs, signals and selected answer text. I did not independently re-decode all 1,600 traces. [Finalizer](../../code/finalize100.py:53) · [Production scorer](../../../E-0087/code/finalize87.py:17)
- **PASS — fit/evaluation separation for this experiment.** The arms use fixed codecs and a frozen GGA plan. The calibration inventory reports zero normalized-problem overlap with either evaluation half. FP reference lengths determine bins before comparing compressed outcomes. I did not independently reconstruct the original AWQ or GGA calibration corpus. [Calibration inventory](../../../E-0097/results/items/calib48_info.json)
- **PASS — matched reference and registered rival.** All four primary arms used packed AWQ W4, engine98g, SDPA, MF 128, Tmax 34,304, cap 32,768 and item-indexed seeds. R, S and Sb used B128, and K used B200 under the registered fit-based batch rule. The R/K/S comparison directly tests the two competing signs. [Production driver](../../../E-0098/code/packed98g.py:37) · [Run inventory](../../results/inventory.json)
- **FAIL — every job has a corroborated exit.** Six gs15 production launches for S, Sb and S5 across the two halves lack an `end` event in the ledger. Timing and output files verify that their generation completed. Several superseded jobs have cancellation notes without matching exit stamps, and scheduler access was denied. The final successful analysis job has matching START and EXIT 0 stamps. [Job ledger](../../jobs.jsonl)
- **PASS — preregistration lock.** The computed SHA-256 is `0e38583705b8d024e39bc5ad95cc8fb9b9689cf67b0660bf79e28705ee2ac564`, identical to the lock. [Preregistration](../../prereg.md) · [Lock](../../prereg.lock)
- **FAIL — complete sanity and smoke coverage on production code.** The four-arm end-to-end smoke used `packed98`; production used `packed98g`. I found fresh production-engine batch and oracle evidence for R, K and S, including 8/8 B1–Bmax agreement where tested. The fast-state known-answer test specifies one item, while the lock calls for two. I found a one-item fast Sb oracle from E-0098, but could not verify the full registered Sb batch and two-item checks on the production version. The older four-arm smoke passed. The requested smoke manifest was absent. [Smoke record](../../results/smoke/smoke.md) · [Production acceptance test](../../code/test100g.py:8) · [Sb oracle](../../../E-0098/results/exec_11/gs15/smoke/known_Sb.json)
- **FAIL — exact implementation of registered resolution.** The extra MDD condition changes reported stratum flags. Removing it preserves the primary HOLD.
- **PASS — aggregate and figure check.** The arm accuracies, cap counts and bin point estimates agree with the retained rows and tables. I inspected the signal summaries and spot-checked raw traces. There was no results figure to reconcile.
- **Budget — primary run passes, expanded run exceeds 40 GPU-hours.** Production generation times sum to 32.58 GPU-hours for R/K/S/Sb. Adding K2 and S5 brings generation alone to about 49.55 GPU-hours, before acceptance or retries. The addendum authorizes the dose arms but gives no revised numerical budget. This affects the cost of the expanded experiment. It does not change a sign gate.
- **PASS — citation identities.** I verified the titles of HybridQuant, StateTier and ElasticKV, as well as ReplaySSM from `related.md`. ElasticKV evaluates KV fidelity on attention models. Its results do not establish a hybrid fp32-state policy. [HybridQuant](https://arxiv.org/abs/2611.38968) · [StateTier](https://arxiv.org/abs/2612.07603) · [ElasticKV](https://arxiv.org/abs/2609.33536) · [ReplaySSM](https://arxiv.org/abs/2610.13778)

## Published comparison

HybridQuant Table 1 is the registered numerical reference. At \(T=512\), its Qwen3.5-4B KV4-only and S8-with-error-feedback cells report ΔNLL **+0.001** and **−0.000** nats, GSM8K **59.5%** and **60.0%**, and the same **70% nominal cache footprint**. Its joint KV4+S6-with-feedback cell reports **+0.044 nats**, **55.5% GSM8K**, and **32% nominal footprint**. E-0100 measured free-generated MATH accuracy under W4, against a KV4/fp32 reference. Its corresponding observed arm accuracies are R **78.0%**, K **76.25%**, S **35.0%** and Sb **54.25%**. None reproduces a Table 1 configuration and endpoint. A reproduction difference and uncertainty are therefore undefined. Joint-error additivity also remains untested here. [HybridQuant Table 1](https://arxiv.org/html/2611.38968v1)

HybridQuant also measured retrieval at 4K and 16K **prompt** length. ReplaySSM studied state-only accuracy by reference generation length. E-0100’s supported contribution is the paired KV-versus-state comparison across **reference answer lengths** on this W4 model and task. It establishes neither the first length-dependent memory comparison nor a serving policy at matched runtime memory. [HybridQuant](https://arxiv.org/html/2611.38968v1) · [ReplaySSM](https://arxiv.org/abs/2610.13778)

```audit
pass: true
verdict: hold
interval: "Paired 95% intervals in points per reference-length MB: <4K +0.073 [-0.503,+0.460]; 4–8K +0.836 [+0.522,+1.154]; 8–16K +1.645 [+1.365,+1.907]; 16–32K +1.121 [+0.883,+1.363]; FP capped +0.491 [+0.218,+0.788]. The shortest bin defeats both registered decisions."
full_run_verified: true
scope: "On these 400 Qwen3.5-4B W4 MATH items, GGA@44 state compression cost more accuracy per modeled reference-length MB than KV4→KV3 in the three uncapped bins above 4K. The ordering below 4K is unresolved. This supports no allocation change under the locked rule."
published:
  - ref: "HybridQuant, Qwen3.5-4B, Table 1"
    published: "KV4-only / S8+EF: +0.001 / −0.000 ΔNLL, 59.5% / 60.0% GSM8K, both 70% nominal footprint at T=512. Joint KV4+S6+EF: +0.044, 55.5%, 32%."
    ours: "W4 MATH accuracy: KV4/fp32 78.0%, KV3/fp32 76.25%, KV4/GGA@44 35.0%, KV4/bf16 54.25%."
    diff: "Undefined, including uncertainty, across different tasks, state formats, baselines and endpoints."
    status: "not comparable"
    note: "No matched teacher-forced NLL, GSM8K or joint-error reproduction."
blocking: []
nonblocking:
  - class: V
    flip: "hold -> hold for the registered estimand; all bins favor KV for the fixed-arena per-slot denominator"
    bound: "Production recorded 358,612,992 versus 287,309,824 KV bytes per slot, a fixed difference of 71.303 MB. Substituting it for 5.6 MB in the shortest bin gives +0.289 with paired 95% interval [+0.092,+0.491] and five-bin interval [+0.043,+0.553]."
    finding: "Reference-length payload and reserved slot capacity answer different allocation questions. Applying the registered HOLD to reserved capacity changes the operational conclusion."
    fix: "Label the locked result as reference-length payload. Report the fixed-slot calculation separately wherever this engine's capacity is discussed."
  - class: V
    flip: "hold -> hold overall; FP-capped GGA stratum unresolved -> positive"
    bound: "Recorded d=+0.491, Holm p=.0006, simultaneous interval [+0.151,+0.879], MDD=0.498."
    finding: "An extra power threshold suppresses a sign that clears the locked multiplicity-adjusted test."
    fix: "Use the locked sign test for resolution and report MDD separately. Label the fixed-alpha intervals as Bonferroni."
```