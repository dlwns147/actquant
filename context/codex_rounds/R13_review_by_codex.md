**TR is empirically distinct from J and worth a prospective test. It missed the registered screen, and its lowest-scoring configuration lost to knapsack at both target budgets.** The strongest evidence for TR is that it correctly reverses J on 14 of 16 eligible disagreements at 5.155 GiB and 8 of 10 at 5.762 GiB. The strongest evidence against adopting it is that simply preferring the larger-memory configuration beats TR’s concordance at both budgets. [Judge output](/login2-data/leesangjun/out/actquant/cpu/sjudge_1687883.out)

### 1. Does TR duplicate J?

I joined the two raw spec files to the judge’s architecture IDs and reconstructed its eight-family macro from common item hashes. Rank correlations use all configurations within each budget. The final three columns use the judge’s eligibility threshold of an absolute macro difference greater than 0.5 points. The two correlation columns matter because the spec probe remeasures J, while the judge reads an earlier J measurement. [Spec probe](/login2-data/leesangjun/SJ/actquant/search/tests/spec_probe.py) · [Judge](/login2-data/leesangjun/SJ/actquant/search/tests/analysis/metric_judge.py)

| GiB | Configs | Spearman ρ, TR vs probe J | ρ, TR vs judge J | Eligible pairs | Correct, TR / J | TR correct on disagreements |
|---:|---:|---:|---:|---:|---:|---:|
| 4.548 | 8 | .857 | .857 | 25 | 18 / 15 | 4 of 5 |
| 5.155 | 11 | .173 | .173 | 39 | 24 / 12 | 14 of 16 |
| 5.357 | 8 | .643 | .690 | 17 | 14 / 15 | 1 of 3 |
| 5.762 | 10 | .529 | .491 | 22 | 16 / 10 | 8 of 10 |

A monotone rescaling cannot produce these reversals. TR is close to J at the lowest budget, but the correlation of .173 at 5.155 rules out a practical near-duplicate there. The metrics share documents, teacher and student outputs. Their distinction is the error they score. TR weights vocabulary coordinates uniformly after centering. J measures a change in the predicted distribution. The probe stores the trace **without** dividing by vocabulary size \(V\). Dividing by \(V\) gives the MSE in the brief and preserves every rank on this model. [Raw part 0](/login2-data/leesangjun/SJ/actquant/search/save/spec/Qwen3-8B_S_p0.jsonl) · [Raw part 1](/login2-data/leesangjun/SJ/actquant/search/save/spec/Qwen3-8B_S_p1.jsonl)

### 2. What survives the attack?

**The screen and the selection objective give different answers.** Equal-budget concordance improves from .561 to .722. At 5.357, however, TR loses one net pair, and the registered rule requires at least a tie there. The item-bootstrap interval for the difference is [−.150, +.154]. That leaves the direction uncertain while the registered result remains a miss. More importantly, selecting the lowest-TR arm gives the following retrospective benchmark results. The differences are eight-family macro points. Parentheses give paired item SEs conditional on the selected arms. [Registered rule](/login2-data/leesangjun/SJ/actquant/search/tests/analysis/metric_judge.py) · [Item scoring](/login2-data/leesangjun/SJ/actquant/search/tests/analysis/verdict_len.py)

| GiB | Lowest-TR arm | Gain over knapsack (SE) | Gain over grid (SE) |
|---:|---|---:|---:|
| 4.548 | `sgap` | +0.05 (1.30) | +5.93 (1.12) |
| 5.155 | `knapJ` | −0.48 (0.56) | +2.20 (0.61) |
| 5.357 | `s0le` | +1.63 (0.53) | +1.40 (0.63) |
| 5.762 | `s0le` | −1.07 (0.47) | −0.23 (0.52) |

The one budget where TR loses concordance to J is the one where its pick beats both baselines by more than a point. At 5.762, its 8-of-10 success on disagreements still leaves it choosing `s0le`. At 5.155, its preferred arm is `knapJ`, so that result cannot establish selection from a knapsack-independent pool.

**Memory is the strongest simple competing explanation at the target budgets.** I recomputed 16K memory from each architecture and scored each fixed rule on exactly the judge’s eligible pairs, giving ties half credit. Attention and MLP weight bits are parameter-weighted. K and V are mean cache bit widths. [Architecture and memory definitions](/login2-data/leesangjun/SJ/actquant/search/tests/analysis/dopt_design.py)

| Prefer | 4.548 | 5.155 | 5.357 | 5.762 |
|---|---:|---:|---:|---:|
| Lower TR | .720 | .615 | .824 | .727 |
| Higher actual memory | .480 | **.744** | .176 | **.864** |
| Higher attention-W bits | .800 | .590 | .353 | .727 |
| Higher MLP-W bits | .140 | .538 | 1.000 | .591 |
| Higher K bits | .560 | .410 | .206 | .318 |
| Higher V bits | .500 | .410 | .118 | .386 |

Where TR and higher memory disagree, TR gets only **3/11** right at 5.155 and **2/7** at 5.762. Yet memory alone does not reproduce TR’s ordering. Its rank correlation with TR preference is only .39 and .33, respectively. Restricting to eligible pairs within 0.01 GiB, TR still beats J **13–8 on 17 pairs** and **5–3 on 8 pairs**. Attention-W bits correlate −.73 with TR preference at 5.155 and +.84 at 5.762. These small, selected panels support a memory-matched trial, but they cannot identify a stable allocation mechanism. The grid arms also use 5.17968 and 5.78612 GiB under this accounting, above the nominal target caps. That matters when specifying the prospective comparator. [Memory implementation](/login2-data/leesangjun/SJ/actquant/search/utils/func.py:297)

**Task composition matters.** At 5.155, the largest improvements in task sign agreement include Qasper (.00→.52), LCC (.57→.93), RepoBench-P (.42→.76) and Banking77 (.40→.73). PopQA (.45→.24), HotpotQA (.50→.37) and reranking (.35→.21) worsen. Removing Code and recomputing macro eligibility reduces the concordance gain from +.308 to +.19. At 5.762, reranking (.65→.96), NQ (.22→.78) and Qasper (.50→1.00) improve, while PopQA drops from .61 to .17. NQ and Qasper have only nine and eight eligible task pairs there. At 5.357, Qasper goes the other way, .88→.59. Removing its family changes the macro concordance difference from −.059 to +.11. These leave-family-out calculations change which pairs clear the threshold, so they measure sensitivity rather than additive task contributions. [Per-task results](/login2-data/leesangjun/out/actquant/cpu/sjudge_1687883.out)

**Multiplicity and dependence limit the inference.** The 39 eligible pairs at 5.155 come from 11 configurations, and all arms share benchmark prompts. Deleting one configuration at a time leaves the TR-minus-J advantage positive at both target budgets, with ranges +.129 to +.400 and +.077 to +.389. That rules out a single indispensable arm on this panel. The judge’s paired item bootstrap also preserves shared prompts across arms within each task. Neither check samples fresh candidate pools or accounts for choosing TR after inspecting roughly 30 metrics. The reported intervals are conditional on this panel. A retrospective multiplicity correction would require the full set of tried metrics and decision rules, including adaptive choices. [Judge bootstrap](/login2-data/leesangjun/SJ/actquant/search/tests/analysis/metric_judge.py)

### 3. Does confidence explain the gain?

**The saved token data give mixed evidence.** I split the 8,192 teacher tail positions at margin quartiles 0.708, 1.817 and 4.565. In each bin I ranked configurations by mean squared signed teacher top-two margin error, `mean(dm_all²)`. Each entry below is concordance on the same eligible macro pairs. This uses one vocabulary contrast per token. The rows store full-vocabulary TR only at document resolution. [Teacher margins](/login2-data/leesangjun/SJ/actquant/search/save/spec/Qwen3-8B_S_p0.jsonl.teacher_margins.json) · [Stored measurements](/login2-data/leesangjun/SJ/actquant/search/tests/spec_probe.py)

| GiB | Lowest-margin quarter | Q2 | Q3 | Highest-margin quarter |
|---:|---:|---:|---:|---:|
| 4.548 | .760 | .800 | .760 | .520 |
| 5.155 | .359 | .385 | .538 | .385 |
| 5.357 | .529 | .765 | .882 | .765 |
| 5.762 | .136 | .000 | .500 | .545 |

Higher-margin positions are more informative by this diagnostic at 5.762. At 5.155, the highest quarter scores only .385 against full TR’s .615. The observation that JSD locally discounts errors at high teacher confidence is mathematically justified for bounded perturbations. The stronger claim that this discount *causes the benchmark gain* remains unverified. The local quadratic term is \(\operatorname{Var}_{p}(\delta z)/8\). Its weighting depends on total teacher tail mass and the direction of the error across the vocabulary. A top-two gap alone identifies neither. [R10 derivation review](/login2-data/leesangjun/SJ/actquant/twin/codex/R10_review_by_codex.md)

**Decisive test.** On fresh, memory-matched candidates, stream four scalars at each identical prediction position: uniform centered logit MSE, \(\operatorname{Var}_{p}(\delta z)/8\), exact token JSD, and teacher top-one probability. Record the implemented J alongside exact JSD because its mixture is clamped. Align by absolute prediction position: `spec_probe.py` captures the final 512 input states in a separate replay, while the loss shifts logits to predict the final 512 labels. The windows differ by one endpoint. Reproduce both aggregate scores before interpreting the split. [Probe replay](/login2-data/leesangjun/SJ/actquant/search/tests/spec_probe.py) · [Shifted loss](/login2-data/leesangjun/SJ/actquant/search/utils/eval.py:591) · [J implementation](/login2-data/leesangjun/SJ/actquant/search/utils/loss.py:20)

Freeze teacher-confidence quartiles and a matched-size random removal control before verdict. On fresh TR–J disagreement pairs, measure whether the highest-confidence quarter drives TR’s correct rank reversals and whether removing it erases more of the gain than removing the lowest quarter or random positions. Resample whole calibration documents and paired verdict prompts. Also save the student and teacher centered logit norms and their inner product. Their decomposition of squared error separates a change in overall scale from a change in direction. The saved difference traces cannot recover the student norm. If the norm control reproduces the ordering, or confidence-specific removal performs like random removal, the proposed mechanism loses its principal empirical prediction.

### 4. Minimal prospective selection trial

1. **Freeze two fresh pools.** At 5.155 and 5.762 GiB, generate 32 unique feasible W/KV architectures per cap from a fixed-seed, knapsack-independent sampler. Exclude previously judged architectures, use the same 16K memory function for all methods, and restrict the TR pool to the final 0.01 GiB below each cap. Lock the sampler, hashes, FP reference, 16 calibration documents, lowest-TR rule and deterministic tie-break. Freeze independently generated, cap-feasible knapsack and grid picks. The historical over-cap grid arms can be reported separately.
2. **Lock before verdict.** Publish the six architecture hashes before opening fresh benchmark items. Run identical 16K decoding on shared items for every arm. Use paired differences in the eight-family macro, with no pair-eligibility filter. Require TR to beat **both baselines at both budgets**. For this single conjunctive claim, require each of four one-sided 95% lower bounds to exceed zero. A tie or an inconclusive cell leaves the joint claim unconfirmed.
3. **Power the four required wins.** The historical target-budget SEs against the two baselines range from 0.47 to 0.61 points. Using 0.613 as the planning SE, a true +1.0-point gain needs approximately **4.1 current item sets’ worth of independent information** for 95% marginal power per contrast, giving at least 80% joint power by the union bound. A +0.5-point gain needs about **16.3×**. These are normal approximations conditional on the fixed picks and task mix. Predefine the meaningful effect, verify that enough independent prompts exist, and count repeated prompts or contexts as clusters. A one-set run is a pilot for a one-point effect.
4. **Budget the verdict separately.** The raw probe median was 20.7 seconds per configuration, so 64 candidates take about **0.37 A100-h** at that rate, plus initialization and the teacher pass. Using the project’s rough planning allowance of one A100-hour per architecture for a benchmark suite, six arms cost about **6 A100-h for a one-set pilot**, or **25 A100-h for the +1-point design** if cost scales linearly with item count. The benchmark-hour figure is an estimate from a related protocol. Time one balanced shard before committing the full allocation. [Probe rows](/login2-data/leesangjun/SJ/actquant/search/save/spec/Qwen3-8B_S_p1.jsonl) · [Benchmark cost assumption](/login2-data/leesangjun/SJ/actquant/twin/codex/R9_claude.md:22)

**Decision:** Carry TR forward as one frozen challenger. A successful trial would establish a result for two locked picks on Qwen3-8B at 16K. Generalizing to a repeatable search advantage would require independently seeded candidate pools. The present audit used CPU only. The workspace was read-only, so the review is delivered here.