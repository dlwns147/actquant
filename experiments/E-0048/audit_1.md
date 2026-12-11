# Audit E-0048

## Recomputed verdict

**Formal verdict: `unscorable`. Engineering decision: retain fake-quant decode.** The locked preregistration contains no `predictions` block, so `score.py` has zero win or kill rows, zero row intervals, and no formal verdict to recompute. Its prose acceptance rule is decisive. Packed decode had to reproduce all 64 greedy tokens on at least 31 of 32 prompts in **each** model and configuration. Its best result was **24/32**, and all 48 configurations failed.

| Locked engineering criterion | Recomputed or inspected result | Uncertainty and decision |
|---|---|---|
| Teacher-forced top-1 agreement ≥99.5% | 2/48 passed. Configuration means ranged from 98.047% to 99.512%. Both passes were 4-bit, group 32, sink 8, ThinK on, for Llama and Qwen3. | Recomputed prompt-level approximate 95% *t* intervals. 34/48 included the threshold and 14 lay below it. The lowest cell had interval 97.28–98.82%. |
| Mean absolute change in log probability of fake’s top token ≤0.01 | 17/48 passed. The range was 0.00884 for Llama, 4-bit/group 128/sink 0/ThinK off, to 0.02256 for Qwen2.5, 2-bit/group 128/sink 0/ThinK on. | Recomputed prompt-level approximate 95% *t* intervals. 35/48 included 0.01 and 13 lay above it. The extreme cells had intervals 0.00700–0.01069 and 0.01878–0.02634. |
| Identical 64-token output on ≥95% of prompts | 0/48 passed. Qwen3 supplied both extremes, 11/32 and 24/32. | Recomputed 95% Wilson intervals were 20.4–51.7% and 57.9–86.7% at the extremes. **Every cell’s upper limit was below 95%.** |
| No NaN, infinity or CUDA error | All 1,536 scored new-arm records contained 64 predictions and reported zero nonfinite steps. All 48 new-arm cells reported zero errors. | Observed-run gate. The harness explicitly checks packed output logits. The recorded fake-path log probabilities and logit differences also contained no serialized nonfinite values. |
| L40S 16K tokens/s ≥ current packed kernel | In the uncontended Llama benchmark, new/old tokens/s were 14.91/11.98 and 16.65/15.48 at 2 bits, and 16.58/15.55 and 16.20/15.51 at 4 bits. Both used group 128, sink 0, ThinK off. | All four paired comparisons passed. Repetitions used the same JSON prompt, so there is no across-prompt 95% interval. The other 46 model/configuration cells have no end-to-end L40S comparison. |
| sm_120 runs at 16K–128K with linear memory | For Llama, 2-bit/group 128/sink 0/ThinK off, packed decode peaks were 15.27, 15.56, 16.15 and 17.31 GiB at 16K, 32K, 64K and 128K. Prefill peaks were 17.07, 19.17, 23.38 and 31.79 GiB. | Both series are consistent with linear growth over the measured lengths. One prompt per length and one complete model/configuration curve. |

The intervals above describe individual configurations and use the prompt as the unit. The preregistration specifies point thresholds. I inspected the paired bootstrap intervals in `floor.md` separately. Those intervals estimate the difference between two arms’ errors against fake quant. They do not estimate the absolute acceptance margins. [Locked preregistration](experiments/E-0048/prereg.md) · [Reference scorer](scripts/score.py) · [Per-unit measurements](experiments/E-0048/results/per_unit.jsonl) · [Paired intervals](experiments/E-0048/results/floor.md)

## Per level and outputs

Each cell below gives **top-1 agreement / mean absolute log-probability change / identical-64 fraction**, recomputed for new packed decode against the registered fake path. Each task/length cell has 128 prompt-configuration observations per model. Each hardware-setting level below has 256. The same prompts recur across configurations.

| Factor level | Llama-3.1-8B | Qwen2.5-7B | Qwen3-8B |
|---|---|---|---|
| WikiText, 2K | .9886 / .0138 / .492 | .9857 / .0165 / .375 | .9875 / .0159 / .477 |
| WikiText, 16K | .9886 / .0150 / .477 | .9867 / .0176 / .500 | .9886 / .0166 / .484 |
| JSON KV, 2K | .9966 / .0050 / .813 | .9918 / .0118 / .633 | .9940 / .0060 / .680 |
| JSON KV, 16K | .9941 / .0073 / .727 | .9932 / .0107 / .742 | .9926 / .0076 / .695 |
| 2-bit | .9915 / .0112 / .609 | .9871 / .0171 / .496 | .9888 / .0133 / .535 |
| 4-bit | .9926 / .0093 / .645 | .9916 / .0111 / .629 | .9926 / .0098 / .633 |
| Group 32 | .9925 / .0097 / .637 | .9907 / .0125 / .594 | .9923 / .0106 / .629 |
| Group 128 | .9915 / .0109 / .617 | .9880 / .0158 / .531 | .9891 / .0125 / .539 |
| Sink 0 | .9919 / .0104 / .629 | .9904 / .0144 / .594 | .9896 / .0116 / .551 |
| Sink 8 | .9921 / .0101 / .625 | .9883 / .0138 / .531 | .9918 / .0114 / .617 |
| ThinK off | .9922 / .0099 / .617 | .9892 / .0140 / .578 | .9897 / .0117 / .543 |
| ThinK on | .9918 / .0106 / .637 | .9895 / .0143 / .547 | .9917 / .0114 / .625 |

JSON KV produced higher sequence agreement than WikiText at both lengths on all three models. Even Llama on 2K JSON, which cleared both token-level thresholds, reproduced only 81.25% of sequences. At the full configuration level, Llama peaked at 23/32 identical prompts, Qwen2.5 at 23/32, and Qwen3 at 24/32. Residual length was fixed at 128. [Configuration results](experiments/E-0048/results/aggregate.txt) · [Breakdown](experiments/E-0048/results/breakdown.md)

The output records explain how high token agreement coexists with low sequence agreement. Of 916 packed top-1 mismatches, 852 occurred at a fake top-two logit margin ≤0.125, while 10 occurred above 0.5. On Llama `b2_g32_s0_t0`, WikiText 2K prompt 1, the paths agreed until position 10. Fake chose token 578 (“The”) and packed chose 763 (“In”) at a recorded margin of zero. That single tie changes the exact-sequence score. The harness then feeds the fake token back to both arms. This establishes the first greedy divergence and makes the exact-identity indicator valid. The displayed suffix after divergence is teacher-forced, so it cannot establish what packed decode would subsequently generate. JSON `fake_exact` is a substring check on fake’s text and plays no part in parity acceptance. [Output records](experiments/E-0048/results/outputs.jsonl) · [Decode loop](experiments/E-0048/code/parity.py)

## Validity

- **PASS — parity coverage.** New and fake32 each cover three models × 16 configurations × 32 prompts. Each configuration has eight prompts per task/length combination. The old arm covers 384 observations across its 12 matched cells. I found no duplicate metric/arm/unit keys among the 17,664 per-unit records.
- **PASS — production parity scorer.** I traced the model logits through `parity.py` and `aggregate.py`. The scorer compares token IDs, gathers both log probabilities at fake’s chosen ID, and checks agreement across the entire sequence. Reaggregation agreed with the corresponding per-unit-backed fields in `metrics.json` across all 108 arm/configuration cells. [Aggregation code](experiments/E-0048/code/aggregate.py) · [Metrics](experiments/E-0048/results/metrics.json)
- **FAIL — formal win/kill scorer.** The locked file supplies neither machine-readable decision rows nor a `Units per arm` field in the scorer’s syntax. The smoke run records the same missing-row problem. No formal row value, breakdown or bootstrap interval exists.
- **PASS — fit/evaluation separation.** There is no fit or calibration arm. The harness evaluates fixed weights on paired prompt IDs. Smoke reused evaluation prompts for engineering checks, so it supplies execution evidence rather than independent performance evidence.
- **PASS — matched baseline and rival identity.** New and fake use the same weights, prompt, forced prefix, configuration and GPU within a comparison. `old` selects the pre-existing packed implementation for the speed comparison. `fake32` changes single-query attention arithmetic and serves as a diagnostic control. [Arm setup](experiments/E-0048/code/common.py)
- **FAIL — full efficiency coverage.** End-to-end L40S throughput covers two of 48 model/configuration cells. The full sm_120 memory curve covers one. The L40S evidence comes from gs14 after the queued Slurm jobs were cancelled. The final uncontended benchmark is identifiable separately from the earlier concurrent run. [L40S records](experiments/E-0048/results/bench_L40S/bench.jsonl) · [sm_120 records](experiments/E-0048/results/bench_gs15/bench.jsonl)
- **FAIL — every launch independently reconciled.** The ledger contains 45 launches and 45 terminal records under 44 run IDs. There are 28 retained stamped logs. All six successful production shards have `START` and `EXIT 0`. Several ledger end times differ from the actual exit stamps. For `full-qwen3-b2-r2`, the log says `1796700361` and the ledger says `1796736134`. Some failed or stopped attempts lack retained logs, and the pending cancellations lack independent scheduler records in the packet. [Job ledger](experiments/E-0048/jobs.jsonl)
- **PASS — preregistration lock.** Recomputed SHA-256 `384c47326e13c5f9f6959475bc14cb76a5ca9f9192948eb6943fa46011238282` matches the lock.
- **PASS — sanity and smoke.** The sm_120 and L40S sanity logs each report 140 checks and zero failures. They cover packing, cache contents, QK/PV arithmetic and attention output. The smoke was rescored after the aggregator learned to read shard directories. Its recorded revision `99c5016f9d1954e9` matches the six production launches. The record supports the harness revision and rescoring. It does not independently hash the loaded external CUDA binary. [Smoke record](experiments/E-0048/results/smoke/smoke.md)
- **PASS — citations.** I located directives D-028, D-029 and D-031, including the user’s Qwen2.5 observation. I verified the E-0045 preregistration title and the `PROJECT.md` November 27 04:05 entry naming the two earlier Qwen2.5 failures. That entry treats the historical hardware cause as a hypothesis. The preregistration relies on no titled external paper. [Directives](/login2-data/leesangjun/SJ/actquant/rloop/process/directives.md:50) · [E-0045 preregistration](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0045/prereg.md:1) · [Historical entry](/login2-data/leesangjun/SJ/actquant/search/PROJECT.md:256)
- **PASS — figures and tables.** There is no standalone results figure. The configuration table and factor breakdown agree with the per-unit reconstruction at their displayed precision.

## Findings and limits

Two interpretation issues affect what can be recorded from the experiment. First, the old and new implementations already differ at prefill. The old arm differs from fake at step zero on **384/384** prompts, while new matches fake on **1,536/1,536**. On Qwen2.5 at 16K, applying key centring to the fake prefill reproduces the old logits bitwise and moves the maximum logit by 0.5 versus the uncentred reference. The end-to-end improvement therefore includes a change to prefill/cache handling. The Qwen2.5 diagnostic also distinguishes a hypothetical fp16 overflow from an observed failure. On the 16K WikiText 2-bit/group-128 probe, the uncentred raw dot product reached 156,342, while the centred maximum was 2,634. The old path uses centred keys and fp32 softmax in the inspected diagnostic. That trace does not establish softmax overflow as the cause of the historical crash. [Prefill measurements](experiments/E-0048/results/prefill_check/prefill_check.jsonl) · [Diagnostic implementation](experiments/E-0048/code/diag.py)

Second, `floor.py` labels 46/48 configurations “within floor” whenever two paired intervals include zero or extend to the favorable side. Its label omits sequence identity and has no equivalence margin. For Qwen2.5 at 2-bit/group 128/sink 8/ThinK off, it says “yes” with just **12/32** packed sequences identical to fake. The control helps explain the sensitivity to attention arithmetic. It cannot authorize substitution under the locked rule. [Floor calculation](experiments/E-0048/code/floor.py) · [Per-configuration intervals](experiments/E-0048/results/floor.md)

```audit
pass: true
verdict: unscorable
interval: "No registered win/kill rows. Engineering identity criterion failed in 48/48 cells. Best 24/32, prompt-level Wilson 95% CI [0.579, 0.867], threshold 0.95."
blocking: []
nonblocking:
  - class: V
    flip: "unscorable -> unscorable; engineering rejection stands"
    bound: "Old differed from fake before the first decode call on 384/384 prompts. Centred fake reproduced the Qwen2.5 16K old prefill bitwise."
    finding: "The old-to-new parity gain combines prefill/cache and decode changes. The diagnostic does not establish historical softmax overflow."
    fix: "Attribute the measured gain to the full implementation and use the same-cache diagnostic for claims about decode arithmetic."
  - class: V
    flip: "unscorable -> unscorable; engineering rejection stands"
    bound: "46/48 cells receive the within-floor label; one such cell reproduces only 12/32 sequences against the required 31/32."
    finding: "The fake32 interval rule cannot establish equivalence or sequence-level interchangeability."
    fix: "Report the paired error differences as diagnostic quantities and apply the locked absolute criteria to substitution."
  - class: V
    flip: "unscorable -> unscorable; engineering rejection stands"
    bound: "L40S end-to-end throughput covers 2/48 cells. The complete sm_120 memory curve covers 1/48."
    finding: "The hardware evidence supports a narrower efficiency claim than the all-model, all-configuration acceptance rule."
    fix: "Scope throughput to the two measured Llama settings and linear memory to the measured Llama 2-bit setting."
```