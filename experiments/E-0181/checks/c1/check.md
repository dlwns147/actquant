## Independent check of E-0181

**Verdict: problem.** The kernel speedup, aggregate replay improvement, and frozen accuracy rejection are supported. I found a prefill/decode codec mismatch that affects the interpretation of the accuracy experiment.

### 1. Numerical verification

| Measurement | Recomputed | Assessment |
|---|---:|---|
| R2H kernel overhead, pass 1 | +9.28% | Pass |
| R2H kernel overhead, pass 4 | +5.88% | Pass |
| Quad kernel overhead, pass 1 | +62.97% | Matches |
| Added PTX instructions per element, R2H / quad | 8.41 / 60.17 | Matches |
| Warm R2H throughput relative to rtn | 97.29% | Matches |
| Sustained R2H throughput | 4,390 tok/s | Below deployment gate |
| PoC R2H vs quad rerun | 155/200 vs 161/200 | −3.0 pp, reject |
| Extended R2H | 587/730 | 80.41% |
| Pooled difference from reported discordances | 15/930 | +1.61 pp |

Timing sources are `results/out/kb5.json:1-29`, `code/kbench181.py:23-36`, `results/out/ptxcount181.json`, `code/ptxcount181.py:34-38`, and `results/out/tp/w181_*_b.log:8-17`.

I independently aggregated the stored replay errors across all 24 layers and 491 heads using the formula in `code/dith181.py:56`.

| Capture | R2H reduction at 255 | At 511 |
|---|---:|---:|
| Zebra | 24.27% | 28.85% |
| DeepScaleR | 21.95% | 30.18% |

All four pass the 20% aggregate gate. The improvement is heterogeneous. At step 511, 179 Zebra heads and 208 DeepScaleR heads have higher error than rtn. The reported aggregate is nevertheless correct (`results/out/ref181e_{a,c}.json:1`).

### 2. Material problems

**Prefill uses the old codec.** `code/run170.py:17-19` installs `d170` for the engine. `code/d170.py:23-26,38-40` uses the original hashed psi and division during prefill, while `code/var/V_R2H.py:64-70,128-129,245` decodes the previous state using the R2 lattice.

At the first prefill encode, both phases coincide because \(t=0\). For prompts spanning multiple 128-token chunks, the final prefill encode can have a nonzero counter. The first R2H decode then reconstructs that state using a different dither.

I counted **11/200 PoC and 32/730 extended prompts** longer than 128 tokens in the scored rows. The mixed-counter probe checks internally consistent R2H arithmetic and does not test this engine handoff. Consequently, the measured accuracy represents the implemented hybrid path.

**The controls do not establish that the accuracy loss is noise.** I independently paired the stored PoC rows and recovered all reported discordances.

| Comparison | First-only correct | Second-only correct | Difference |
|---|---:|---:|---:|
| R2H vs quad rerun | 10 | 16 | −3.0 pp |
| Table vs quad rerun | 12 | 17 | −2.5 pp |
| R2H vs table | 19 | 20 | −0.5 pp |

The controls demonstrate sensitivity to numerical perturbations. They cannot exclude an actual codec effect. Furthermore, all 24 equal-length R2H/quad generations and all 22 equal-length table/quad generations were jointly capped. Equal length provides no evidence of identical trajectories here.

**The compiler impossibility claim exceeds the evidence.** Both table builds demonstrably fail equality (`results/out/eq_pt.json.log:46`, `results/out/eq_h2.json.log:48`). However, the retained records lack the raw reduction-model output, TTGIR comparisons and SASS counts needed to independently establish the exact fusion pattern. Failure of these builds does not establish impossibility by construction.

There is also a denominator error. Layer 5 has 19 active width-2 heads, so its 6,374,016 differing elements are out of 79,691,776 active elements, not approximately 46 million (`results/out/eq_pt.json.log:25`).

### 3. Evidence limits

The apparent seed discrepancy is explained by `../E-0177/code/score177.py:19`, which labels `s1` as 172001 despite the launch seed being 162001. The launch scripts agree.

I verified that the 730 extended item IDs are disjoint from the 200 PoC IDs. The original E-0178 scored baseline rows are absent locally, so I could independently verify the extended candidate totals and arithmetic from reported discordances, but could not reconstruct the original extended pairing. The exact paired bootstrap distribution from the reported counts agrees with the principal reported intervals.

### 4. Single settling measurement

Correct the R2H prefill implementation, verify the actual first-decode reconstruction against the prompt-end state for multi-chunk prompts, and repeat the frozen 200-item PoC with the existing quad baseline. Estimated cost is **0.2–0.3 GPU-hours** on gs15 GPU 1, based on the recorded 569-second candidate PoC run plus instrumentation and startup.

```text
verdict: problem
level: recomputed
problems: [code/d170.py:26-40 and code/var/V_R2H.py:128-129 inconsistent prefill/decode dither, finding.md:7 unsupported attribution of loss to noise, finding.md:4 unsupported impossibility claim, finding.md:12 incorrect layer-5 element denominator]
settle_by: One corrected R2H 200-item PoC with instrumented multi-chunk prefill-to-decode equality, approximately 0.2–0.3 GPU-hours.
```