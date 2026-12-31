## Recommendation

**Finish step 383, then test whether the strongest published combination can recover the entire 8K lead simply by continuing to compress its state when its KV cache runs out of room.** This is the cheapest way to establish what the joint search contributes beyond the ability to generate more tokens.

The distinction matters for the user's goal. At 8K and the .50 memory cap, the current method earns 7.5 percentage points over PM-KVQ with a 5-bit GGA+PW state. Of those, 6.8 points come after the rival has stopped generating. Before that boundary, the estimated advantage is just 0.8 points, with an interval from −6.0 to +7.2 (`E-0194/log.md`, r4972, 02:32).

That is a real result for dynamic allocation. It leaves a more interesting research question open. Does deciding **when to sacrifice state precision instead of KV precision** preserve the model's ability to finish correctly, or could the published methods recover those answers by making their state smaller only when necessary?

### The decisive comparison

Use Qwen3.5-4B W4, 8K, .50, the existing 200 items and two seeds. Keep the corrected prompt handling, precision menu, cache window, plain nearest rounding, PW and every-write rule.

| Arm | Decision being tested |
|---|---|
| Op, already measured | The project's joint price and search |
| Og, step 383 | The same KV decisions and state byte schedule, with GGA's state cost |
| Extended 5-bit PM-KVQ, proposed | Follow the published combination exactly until its next KV block cannot fit. Then lower state heads by GGA's marginal cost per byte as needed to continue |

For the third arm, derive the continuation from the actual 5-bit plan, allowing only downward transitions. Use the existing GGA cost table and byte accounting in `code/mkw322.py`, `code/mk214.py` and `code/mk383.py`. First check on the CPU that this continuation can attain Op's maximum length under every item's cap. If it cannot, compare at the actual common limit and report the difference in attainable length separately.

This is a diagnostic extension of the published combination. Keep the original published comparison intact. The user explicitly objected to making hand-designed alternatives a requirement for a contribution (`process/goal_sources.md`, 12-28 06:13). This test answers a causal question about the proposed method. It also respects the latest instruction, “GGA+PW + KV 고정 배분 는 재지 마셈” (01-01 00:58). KV remains progressive throughout.

The cheapest implementation reuses the 5-bit arm's already completed answers. Only regenerate its memory-stopped items, verifying that their tokens match the original run up to the boundary. Preserve batch and sampling behavior where necessary. If prefix reproduction fails, run the complete arm instead.

Report paired accuracy over all 400 generations, resampling items with both seeds together. Also report the number of newly correct answers after the old stopping point, termination, and accuracy through the common length limit. Verify packed peak memory and generation speed alongside the comparison.

I would use the existing three-point materiality threshold from step 383.

- **If Op beats the extension by at least three points with the paired interval above zero**, early joint allocation is earning answers even when the alternative can continue. Compare Og with the extension to locate the contribution, then replicate the winning decision on Falcon-H1R.
- **If the upper bound is below three points**, the simple continuation explains most of the practical benefit in this setting. Retain the dynamic allocation result and redirect method development toward the cost of repeated low-bit state updates.
- **If the interval remains inconclusive**, report that uncertainty. Use the 16K results and the Falcon pilot to choose the next informative setting before adding seeds.

Estimated additional cost is roughly 1–3 GPU-hours, based on the current 8K generation jobs, plus a CPU feasibility check. This is an estimate, particularly because reproducing the original sampling may require a complete rerun.

## What changed in six hours

### 1. The allocation result is considerably more credible

The previous review's correction-free comparison was completed and then strengthened.

At .50 on 100 interleaved-counter texts, removing write correction retained the advantage over all four PM-KVQ forms. The researcher then removed the remaining differences in rounding and dither. The resulting plain-code schedule scored 45.4% against the strongest rival's 42.1%, with a gain of 3.32 points [0.90, 5.81]. On lines both wrote, the gain was 2.90 [0.34, 5.39] (`log.md`, r4866, r4928, 22:33–23:39).

This is evidence that allocation can preserve generated content. Its extent is uncertain. The recall-error interval includes zero after removing one influential text, and at .60 the plain schedule did not establish a lead over the strongest rivals (`log.md`, 00:32).

The more important advance is step 376 on natural answers.

| Setting | Plain joint schedule | PM-KVQ + 5-bit GGA+PW | Difference |
|---|---:|---:|---:|
| 4K .50 | 63.2 | 50.0 | +13.2 |
| 8K .50 | 55.8 | 48.2 | +7.5 |
| 4K .60 | 72.5 | 74.5 | −2.0 |
| 8K .60 | 66.5 | 65.8 | +0.8 |

Source: `RESEARCH.md`, steps 368 and 376, r4969–r4976. Differences use the unrounded results.

The added state code contributed only +0.44 points [−2.3, 3.1] pooled across these four settings. Removing it from the main method was justified. At 8K .60 it even concealed a substantial difference between maths and puzzles.

The baseline repairs also matter. PM-KVQ's sensitivity and integer program are now represented in the relevant .60 comparisons. At .50 the program cannot find a feasible assignment at the target length, so the all-2-bit endpoint remains. The asymmetric state code of 2611.38968 was tested, although its error feedback remains omitted. Its very low scores should be reported with that qualification (`log.md`, r4819, r4940–r4943, r4964–r4968, r5000).

### 2. The second contribution has a useful finding but no demonstrated new method

The previous review correctly identified the reversal between architectures as worth investigating.

- Falcon-H1R's stored-path head ordering reduced KL to .835 [.772, .963] of GGA's under stochastic rounding at equal width counts. Allowing the width counts to change brought the ratio to .653 [.577, .739] (r4925).
- On Qwen, stochastic rounding at every write made KL **23.9 times worse at 4 bits and 25.9 times worse at 3 bits**. Nearest rounding also won the corresponding once-in-nine comparisons (r4947).
- Under actual gradual cuts on Qwen, read-shaped rounding accounted for essentially the entire improvement in fixed-text KL from the elaborate state code (r4988–r4999). That improvement did not translate into a demonstrated pooled accuracy gain.

The predictor passed its numerical rule narrowly. It picked the correct side in nine of eleven decided Qwen and Nemotron comparisons. Always choosing nearest picked eleven of eleven. Its two large errors came from individual low-bit heads whose linearized predicted damage grew without bound (`log.md`, r5003, r5070–r5073, 02:31–02:58).

Closing that predictor was sensible. The broader per-head selection, exact-scale diagnostic and published-mask comparison from the previous review were not established. Their absence limits the claim about why architectures differ. It does not justify another broad rounding grid now.

### 3. The current experiment addresses an important part of the score

Step 383 is well chosen. The earlier shuffled-head result already showed that order can matter, with a 12-point loss at 8K .50 (r3541). The stronger question is whether the project's price improves upon an informed published cost.

The researcher also accepted p185's important correction before seeing the output. Og can change both which heads are lowered and how far they are lowered. The width-held control is therefore owed if Op wins (`code/mk383.py`, `log.md`, 03:35, owed 67–68).

The remaining limitation is structural. Og inherits Op's KV cuts and state byte schedule. Even a decisive tie leaves the common joint schedule unevaluated against another way of reaching the same length. A win still leaves the timing decision shared by both arms. That is why the proposed continuation is the next comparison.

## What the preceding three days tell us

The main obstacle has been **using evidence about local quantization damage to choose a research direction before establishing which generated answers a better decision could recover**.

Several earlier results already point to the distinction.

- **December 29.** A state-price improvement appeared after more than 640 writes at low precision, while many actual 8K generations experienced the relevant compression for at most 128 tokens (`log.md`, p117, 04:46). The exchange between state and KV was already being investigated at the level of actual decisions.
- **December 30.** Step 294 showed that accounting for the age of each cut reconstructed gradual KL closely, with ratios .974 and 1.008. The subsequent search over 19 perturbations found improvements of roughly 1.5% in KL, and the per-text improvement failed to transfer to other blocks (r3799, r3811–r3818). Step 308 varied the exchange rate over a factor of sixteen and moved counter accuracy by at most 0.6 points under the older write rule.
- **December 30–31.** Step 289 had already demonstrated the value of continuing beyond an existing stopping point. It recovered 29 correct answers at 4K and 18 at 8K while preserving every original correct answer (r3757–r3758, r3760–r3761). Step 292 then showed that the final low-bit state could rapidly destroy a continuation even when no further compression occurred (r3759). Step 318 similarly separated the effect of releasing storage late from the effect of searching jointly over storage and precision (r4075).

These results explain why a continuation is especially informative now. A later stopping point creates an opportunity to finish. The quality of the state arriving at that point determines whether the opportunity is usable.

The earlier continuation experiment used row removal, which the user questioned as a contribution. The proposed experiment stays entirely inside the current head-width menu. Its purpose is to measure whether the joint schedule reaches the memory boundary with a better usable state.

The earlier evidence was available and several parts were applied. The missing connection is that the project has repeatedly extended **its own** method to diagnose reach, while the strongest progressive rival's stopping boundary still carries almost the entire current headline difference. I found no recorded matched continuation of that rival.

## Why this comes before the alternatives

**Continuing the current plan alone** would establish whether the stored-path state score improves on GGA's head cost. It would leave the central state-versus-KV timing decision largely unexplained. Finish the queued jobs, including the 16K plain-code reading, and add the continuation before opening another search for a score.

**The strongest alternative is a coupled Falcon-H1R answer test.** Falcon has the clearest remaining evidence for a genuine improvement in head allocation. Its KL gain survives the appropriate rounding control, and it provides the cross-architecture evidence the user requested. The cheapest deciding observation is already being purchased by step 375. Read the paired answer disagreement rate, within-item variance and duplicate reproducibility from r4985 and r4987. At 02:54 one part still lacked 59 branches. If the pilot shows useful precision at an affordable sample count, prioritize Falcon immediately after the continuation. The pilot itself cannot establish an accuracy advantage.

**Another state-code search ranks lower.** The architecture reversal is large and scientifically interesting. The current evidence says repeated coding frequency and rounding strongly affect KL, while their benefit on the main endpoint is uncertain. A new method would need to improve upon directly selecting a published rounding on calibration texts and demonstrate a gain under real gradual cuts. The current predictor has earned neither claim.

The equal-measured-peak requirement also remains open for the main accuracy comparison. A ledger advantage is valuable evidence, but the acceptance claim requires the actual packed execution, including transient buffers and throughput (`CHARTER.md` §1.1, `RESEARCH.md` Queue). Measure these on the decisive arms before expanding the table.

## What would make progress faster

**Make the next idea round start from a table of decisions that have actually been isolated.** For every proposed method, record the strongest published rival, which choices are held equal, which choices remain different, the number of recoverable answers, and the cheapest intervention that separates the competing explanations.

There are two concrete reasons to do this now.

First, the i29 briefing omitted the prior shuffled-head result, leading reviewers to propose repeating it. The researcher recovered the record before launching the repetition (`log.md`, 03:04). The earlier step 318 counter threshold had also exceeded the entire gain available from longer reach, as p160 identified. Both problems arise when an idea round starts from a narrative summary that omits the relevant controls or attainable effect. Generate that comparison table from the experiment records before requesting new ideas.

Second, the residual engineering problem is concentrated enough to handle separately. `gpu_use.txt` estimates 42.4 lost GS14 card-hours and 2.1 Slurm card-hours over 24 hours. These are sampled utilization estimates, not a count of recoverable hours, and they cannot be assigned entirely to this six-hour window.

The two largest hybrid replay scripts account for 11.2 estimated hours together. The newer batched replay reached .044 seconds per token against .203 in the original benchmark, with some parity qualifications (r4898). Step 381 reduced state-cut time from 155 to 32 milliseconds and whole-run time from 258 to 224 seconds with identical output files (r5069). Those are useful repairs. The recurring failure in the coupled pilot also cost at least one 19-minute partial attempt because available batch rows and available paired noise sets were treated as interchangeable (r4982). Keep pair-level admission and test asynchronous completion in the shared replay driver.

There is evidence of real queue pressure, including 25 waiting GS14 jobs at 22:24. I see no consequential evidence that the present delay arose from leaving available cards idle. The larger opportunity is to spend fewer generations on comparisons that cannot distinguish the proposed mechanisms.

```review
direction: {next: "Finish step 383 and add one 8K .50 continuation of PM-KVQ with its 5-bit GGA+PW state, lowering state by GGA marginal cost only when another KV block cannot fit.", why: "Almost the entire natural-answer advantage comes after the strongest rival stops. Step 383 shares the joint timing decision between arms. The continuation tests whether the joint search preserves more usable answers than simply enabling further compression at the boundary.", evidence: "E-0194/log.md r4972 at 02:32: +7.5 points overall, +0.8 inside the rival limit, +6.8 beyond. r3757-r3758 and r3760-r3761 recovered 29 and 18 answers through extensions. r3759 showed rapid damage in the final low-bit state. code/mk383.py holds KV decisions and the state byte schedule fixed.", test: "Check attainable lengths on CPU, reproduce the original rival prefixes, continue its stopped items under the existing width menu and plain every-write code, compare Op, Og and the extension over 200 paired items and two seeds, and measure packed peak and speed.", cost: "Estimated 1-3 additional GPU-hours plus CPU feasibility and analysis, alongside the queued step 383 and Falcon pilot.", decide: "If Op gains at least 3 points with the paired interval above zero, isolate the winning schedule component and replicate on Falcon. If the upper bound is below 3, retain the reach result and redirect method development toward repeated low-bit state damage. Otherwise use 16K and the Falcon pilot to choose the next informative setting."}
blockers: []
```