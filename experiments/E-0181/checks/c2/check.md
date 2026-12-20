**Verdict: problem.** The speed and accuracy comparisons largely match the archived results. The F5 non-inferiority decision follows from the reported intervals, but its verification has gaps, and the finding contains two incorrect measurement claims.

### Recomputed results

| Comparison | Independent calculation | Result |
|---|---:|---|
| R2H kernel overhead | 18.598 / 17.019 − 1 = 9.28% | Matches |
| Quad kernel overhead | 27.736 / 17.019 − 1 = 62.97% | Matches |
| R2H warm throughput relative to rtn | 6,258 / 6,432 = 97.29% | Matches |
| R2H sustained throughput | 1,317,003 / 300 = 4,390 tok/s | Matches |
| Zebra replay reduction, 255 / 511 | 24.27% / 28.84% | Matches |
| DeepScaleR replay reduction, 255 / 511 | 21.95% / 30.18% | Matches |
| PoC accuracy difference | (10 − 16) / 200 = −3.00 pp | REJECT |
| Extended accuracy difference | (73 − 52) / 730 = +2.88 pp | Matches |
| Pooled accuracy difference | 15 / 930 = +1.61 pp | Matches |
| Frozen margin | 2 × 1.321 = 2.642 pp | Matches |

Sources include `results/out/kb5.json:5-28`, `results/out/tp/w181_r2h_b.log:9-17`, `results/out/ref181e_{a,c}.log:25`, `results/poc/cmp181.json`, and `results/poc730/cmp730.json`. The producing code is in `code/kbench181.py:23-36`, `code/gather181.py:4-12`, `code/dith181.py:38-56`, and `code/cmp181.py:9-21`.

The archived scored rows independently confirm 155/200 and 587/730 R2H successes, 35 and 106 capped generations, and 11 and 32 prompts longer than 128 tokens.

### Material issues

1. **The corrected discrepancy denominator is still wrong for layer 0.** `results/out/eq_pt.json.log:5,25` reports 11 and 19 affected heads respectively, confirmed by `results/out/ref181e_a.log:1,6`. The active denominators are 46,137,344 and 79,691,776 elements. The actual element mismatch rates are 8.07% and 8.00%. Moreover, `code/eqk171.py:46-50` distinguishes differing bytes from differing elements. The finding mixes those counts.

2. **The F5 decode check is empty.** `results/f5/join_check.txt:1` reports both `dec_values: 0` and `dec_differ: 0`. The join comparison genuinely checked 64,356,352 values. The separate mixed-counter probes also support decode correctness, but the F5 run itself provides no direct decode comparison. It additionally records 7,043 full-reference discrepancies across 58 heads, omitted from the finding. The stage reference still uses direct division in `code/dithlib170.py:58-62`.

3. **F5 cannot be independently reconstructed from the archived evidence.** `results/f5/an.log:1-11` and `f5res.json` support all seven reported intervals and the two non-inferiority decisions. However, the scored rows consumed by `code/f5an.py:6` are absent, as is the output of `code/qid_f5.py:4-7`. Consequently, seed-level effects, completeness of pairing, bootstrap intervals, and the 2,552 text-identity comparisons remain unverified. `code/f5an.py:17-20` permits incomplete pairs without asserting coverage.

4. **The frozen rule and implementation differ.** The rejection branch in `code/f5an.py:38-39` omits the wholly-beyond-margin condition specified in `results/frozen_rule_f5.md:21`. This does not change the reported decisions. The previously observed 730 MATH items at seed 162001 also contribute to both margin estimation and F5 evaluation, so F5 is not entirely independent confirmation.

5. **Performance and replay have narrower scope than the conclusion suggests.** Timing and replay use DB7 (`code/kbench181.py:10`, `code/stages/win.sh:5`, `code/dith181.py:11`), whereas F5 uses HX1017. Replay improvement is aggregate. At step 511, layer 21 worsens from 88.3 to 93.1 on Zebra and 92.6 to 105.2 on DeepScaleR (`results/out/ref181e_{a,c}.log:22`). The engine timing also predates the prefill fix.

The compiler-fusion explanation is plausible from `code/diag2_181.py:42-51` and the notebook, but the detailed probe outputs and SASS counts are missing. I could verify the discrepancy itself, not independently establish its proposed cause.

### Settlement

The highest-value measurement is a CPU-only reanalysis of the original F5 scored rows, exporting complete paired records, per-seed results, bootstrap intervals and text-identity counts. Estimated cost is **0 GPU-hours and minutes of CPU time** if the original records remain available. Regenerating all eight runs would otherwise cost approximately 3 GPU-hours.

No experiment or analysis script was executed, and no files were modified.

```text
verdict: problem
level: recomputed
problems: [finding.md:12 incorrect layer-0 denominator and byte/element distinction, finding.md:83 empty decode check and omitted full-reference differences, code/f5an.py:6 missing archived F5 input, code/f5an.py:17-20 incomplete pairing permitted, code/f5an.py:38-39 incomplete frozen rejection rule, results/frozen_rule_f5.md:11-15 prior evaluation overlap, code/kbench181.py:10 DB7 timing versus HX1017 accuracy]
settle_by: Reanalyse and archive the original F5 paired scored rows with coverage assertions, seed splits, bootstrap intervals and text-identity counts; 0 GPU-hours if retained.
```