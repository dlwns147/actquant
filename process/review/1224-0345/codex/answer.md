# Review 1224-0345

## Recommendation

**Find out whether early high-precision state buys better reasoning that survives compression.** Keep the current KV investigation running. Make the next experiment a causal decomposition of the state switch at 9,728 tokens, with the subsequent KV schedule fixed.

This is now the most consequential unanswered question. The user changed the goal at 02:20 to dynamically shrinking both memories under a fixed cap. The project has already found a surprisingly strong KV-only solution. What remains uncertain is whether spending the spare early memory on state creates any additional value.

At 99 MB, the current KV-only schedule gets 89.1% against 84.2% static and 89.9% with KV never narrowed. Recovering the entire observed difference between the first and last of those buys just five additional answers in 634. Meanwhile, changing the initial state precision moves MATH and ZebraLogic accuracy in opposite directions by approximately 17 and 3.5 percentage points respectively (`E-0193/step1.txt`, `process/consults/1224-0230/bound.txt`).

That asymmetry offers a larger opportunity and a better research question. **When does preserving more information early actually help a model finish correctly later?**

## The cheapest decisive test

Use the existing FP16/KV3 and S7/KV3 trajectories. S7 is the 7 MB HX1017 state with read-shaped rounding. Keep the KV narrowing schedule fixed to FWD, which narrows the earliest attention layers first.

At 9,728 cached tokens, distinguish three ways early precision can matter.

| Comparison | What it identifies |
|---|---|
| Answers already completed correctly before 9,728 under each starting precision | The benefit or cost already secured before compression |
| FP16-generated versus S7-generated prefixes, both replayed under S7 and continued under S7 | Whether early precision produces better text to continue from |
| The same FP16-generated prefixes, continued from converted FP16 state versus state rebuilt under S7 | Whether useful information survives in the carried state beyond what the text supplies |

Start with the first comparison on CPU. The saved trajectories already contain the answer. Report correct, wrong-finished and still-open counts by task, paired by item. Use the full original denominator when estimating each contribution to accuracy.

For the remaining comparisons:

- Repair the failed conversion check in `E-0193-r11` and verify the dither phase and conversion error before interpreting converted state.
- Use the existing 202 open FP16 trajectories in `code/mk193j.py` and the corresponding S7 histories. Use the same prefill, sampler stream and remaining generation allowance within each comparison.
- For the carried-state contrast, hold the KV history identical as well as the text. Replaying the prefix with different recurrent states can change upper-layer KV even on identical tokens. A state transplant into a common KV snapshot isolates the recurrent contribution.
- Count correct completion at the original deadline as primary. Report closing, wrong completion and tokens alongside it. Bootstrap by item across seeds. Keep the common-open subset as a mechanism diagnostic and account separately for histories that ended under only one starting precision.

I would budget **roughly 2–4 GPU-hours**, extrapolating from the step 1 forks and the larger number of open rows here. The CPU decomposition and conversion smoke come first. This is a diagnostic at existing widths, consistent with the user's instruction at 02:58 to find the cause before trying further allocations.

My forecast is that much of the MATH disadvantage of starting precise is already visible in delayed correct completion, while some ZebraLogic benefit survives in the generated text. The carried-state advantage after conversion will be smaller. The previous six hours give reasons for this forecast, but neither task has been tested this way.

**What changes with the outcome**

- If converted state improves correct completion on identical histories, pursue a model of the value of keeping state precise until a particular time. Measure how long that advantage survives subsequent low-bit writes.
- If the benefit resides in the text or already completed answers, price the effects of earlier writes on reasoning and termination. A cost based on the error incurred at conversion would miss the benefit.
- If precise starts hurt MATH while helping ZebraLogic, investigate the measured beneficial forgetting mechanism at fixed widths and determine whether it predicts that split. A universal preference for maximal early precision would be a poor starting assumption.
- If neither task has a meaningful positive contribution and the pooled upper confidence bound is below two points, put the next effort into KV conversion and a stronger fixed-state rival. Establish the opportunity for joint allocation before developing an optimizer for it.

## What changed in six hours

### 1. The previous review's state intervention produced a genuine causal result

The handover analysis supported correcting the endpoint. At 6,144 tokens, continuing W5S maths texts under HX1017 gained 11.8 points of correct completion and 5.4 points of wrong completion. Roughly two thirds of the additional finishes were useful (`E-0191/log.md`, 21:54).

The corrected state-by-write-rule experiment then separated the two contributions. On 296 open W5S maths texts, subsequent writes accounted for 14.9 of 21.3 points of finishing recovery. For correct completion, the rule contributed 9.0 [5.9, 12.2] points and the carried state 4.9 [2.5, 7.5]. Their interaction was substantial on finishing (`E-0191-r137–139`, 22:45). The apparent deterioration of later W5S text also disappeared under equal continuation horizons at 22:46.

This is unusually useful evidence for the new goal. It demonstrates that the project can distinguish the value of a state already formed from the value of its future update rule. That distinction is precisely what a dynamic allocation method needs.

The proposed promotions-only and demotions-only comparison was cancelled before producing output when the user required root-cause work at 22:51. That was a reasonable change. The fixed-width interventions subsequently answered much of its motivating question more directly.

### 2. Compensation worked, with an important qualification

The previous review's second direction, compensation inside the deployed codec, initially gave opposite results on the two plans.

- W5S correct completion rose from 11.2% to 19.7% under full compensation.
- HX1017 collapsed from 21.2% to 0.9%. Some two-bit heads exhibited positive measured old-content gain. Actual state norms were unavailable, so runaway remains a plausible explanation.

`E-0191-r153–156`, 23:28–23:34. The proposed comparison of plans at a common exact law remains unanswered.

The subsequent work isolated a more credible intervention. Correcting weak updates while removing overshoot raised W5S correct completion by 10.0 [5.8, 14.4] points and HX1017 by 4.7 [0.3, 9.3]. The finishing gap fell from 16.5 to 5.8 points (`E-0192-r19,r22`, 01:00–01:09). This is the strongest fixed-width causal advance of the window.

The mechanism also has a physical explanation. The local grid predicts lost updates at three and four bits with rank correlations of 0.92–1.00 on the small replay sample. At two bits, clipping of the largest entries accounts for approximately all of the measured old-content loss (`E-0192-r3`, 00:46–00:49).

Two findings prevent turning this into a general prescription to preserve state more accurately.

- **Some forgetting helps.** Exact state with only the measured old-content loss of the corrected HX1017 variant increased correct completion from 20.0% to 33.1% on the non-benchmark maths assay (`E-0192-r38–39`, 02:31). With the original HX1017 loss the increase was 5.6 points, while DB7's corresponding loss had little effect (`r30–34`). The identity of the affected heads matters.
- **Some damage survives mean correction.** DB7's failure localized to its 491 two-bit heads (`r40–43`). Their mean write law alone left finishing 1.8 points below exact, with an interval allowing six points of harm. The deployed two-bit heads lost another 8.5 [4.8, 12.5] points of finishing and 8.4 [4.7, 12.7] of correct completion relative to that law (`r44–45`, 03:32). The remaining error could include content-dependent clipping and persistent rounding effects. Its cause is still open.

These are development assays. They do not establish that compensation wins on the long-output benchmarks at measured peak memory and serving throughput. They do establish that state precision has effects of both signs.

### 3. The new goal already has a strong KV-only rival

The project's choice of 99 MB was productive. At 128 MB, a static S7/KV3 plan nearly exhausts the observed pooled opportunity. At 99 MB, the last-token budget essentially forces KV2 within the current S7 menu, while KV3 fits until about 12,560 tokens (`E-0193/plan.md`).

The first causal fork produced the following results.

| KV schedule, fixed S7 | Accuracy on 634 items | Accuracy on 121 open trajectories |
|---|---:|---:|
| Static KV2 | 84.2% | — |
| Narrow all layers together | 87.4% | 24.0% |
| Narrow last layers first | 88.3% | 26.4% |
| Narrow first layers first | 89.1% | 34.7% |
| Keep KV3 throughout, over budget | 89.9% | 38.8% |

`E-0193-r2–5`, `step1.txt`. FWD gained 4.89 [2.52, 7.41] points over static on the full set and 8.26 [1.77, 14.96] over BWD on the open trajectories.

The important qualification is the denominator. The impressive order effect on the open trajectories becomes approximately 0.8 points overall. The 89.9% reference is an empirical comparator, not a mathematical ceiling. A useful change in state dynamics could exceed it.

These are quality measurements with computed live bytes. The current per-layer buffers would peak at 112.8 MB for staggered schedules, and the diagnostic driver retains an unused FP32 state slab. A shared pool and streamed conversion remain necessary for a 99 MB measured claim (`E-0193/log.md`, 02:31–02:35). The recorded prefixes were forced after reruns diverged before the switch. That makes the paired intervention informative, while leaving end-to-end replication outstanding.

### 4. The current KV mechanism investigation is worth finishing

Narrowing K alone loses 7.4 [1.8, 13.4] points of correct completion against unchanged KV on the 121 forks. V alone loses 4.1 [−0.8, 8.9], and both lose 14.9 [8.4, 21.9] (`E-0193-r12–13`, 03:26).

There is a potentially useful task difference. ZebraLogic loses 8.6 points with K alone and zero with V alone. MATH loses 5.9 and 9.8 respectively. The samples are small and the joint effect leaves room for interaction. A repeated-text explanation already looks inadequate because V-only increases repetition on ZebraLogic without the observed accuracy loss of K-only.

The forced-close experiment correctly withdrew its initial interpretation after discovering selection and censoring problems. The extended answer runs `r19,r21` and the full attention measurement `r22` are pending in the available log. The three-text smoke passed reconstruction at 0.06% median relative error and found a 0.12–0.16 loss of attention mass from the recent window across all eight layers (`r20`, 03:40).

Finish these readings. In particular, compare the attention displacement on cases where FWD and BWD disagree. A large displacement shared by every layer could explain damage from bulk narrowing while explaining little about which layer should narrow first.

## The three-day pattern and the source of slow progress

On December 21, the project localized important state effects and obtained finite-width recoveries, but the available prices struggled to predict them prospectively (`decisions.jsonl`, DEC-1221-b through the 21:45 decision).

On December 22, Q9 approximately halved forced-window KL yet lost 1.7 [−4.1, 0.6] points of accuracy. The asymmetric cap counts were 37 against 16. That redirected work correctly toward why generation fails to finish (`decisions.jsonl`, 12-22 16:56).

On December 23, read-shaped rounding raised the 7 MB result to 89.6%, against 83.8% for HX1017 plus quad and 25.4% for GGA+PW. The task-dependent state-by-KV interaction in `E-0190/log.md`, 11:13–11:54, and the subsequent W5S and DB7 interventions showed why a single error magnitude was insufficient. The latest six hours identified multiple signed effects and separated inherited state from ongoing writes.

**The limiting factor is now the choice of explanatory target.** The project generates plausible mechanisms quickly and has improved considerably at testing them. The remaining delay comes from explaining large differences between diagnostic arms without first establishing how much of those differences is available to the intended decision.

The current KV case illustrates this. The bulk switch loses 14.9 points on selected long trajectories. The strongest existing staggered schedule loses 4.1 points on that subset, with an interval including zero. A complete explanation of the former could produce little improvement over the latter. The same issue arises if another day is spent explaining DB7, which is already inferior to the state plan used by the KV-only rival.

A faster research loop would require each proposed mechanism to identify:

1. The actual decision at a memory boundary.
2. The correct answers that decision could plausibly recover over the strongest available rival.
3. A competing explanation predicting a different outcome on the same histories.
4. A held-out intervention whose direction the mechanism must predict.

For the mathematical deliverable, the promising quantity is the **change in probability of correct completion caused by delaying compression**, conditional on reaching the boundary, multiplied by the probability of reaching it. Separate the immediate conversion effect from the effect of subsequent writes. Compare that benefit with the memory released and the alternative use of those bytes. The proposed experiment measures the terms needed to decide whether such a model is worth deriving.

## Comparison with the strongest alternatives

### Continue with attention displacement and correction

This is the strongest immediate alternative. The live literature supports the mechanism. [Quantized Keys Steal Attention](https://arxiv.org/abs/2605.26266) derives a correction for exponential bias from quantization noise in video diffusion. Its correction uses query and quantizer information without additional cache storage. The project has a negative result in a different regime, E-0065, where the measured displacement was much smaller.

The cheapest observation that would change my recommendation is already being purchased in `r22`. If restoring recent-window mass removes most squared K-read error **and** the exposure-weighted error distinguishes FWD-only successes from BWD-only successes, run a fixed-width causal correction on the **FWD** histories as well as the BULK diagnostic. Compare correct completions with the saved uncorrected forks. Approximately 0.5–1 additional GPU-hour should establish whether the promising signal survives free generation.

A recovery confined to BULK would establish a mechanism while leaving the strongest rival largely intact. A substantial recovery on FWD would justify prioritizing the KV correction and strengthening the comparator before evaluating joint allocation.

### Proceed directly to the uniform FP16-to-S7 joint arm

The held joint experiment is close to the right comparison. Its main weakness is interpretability. A pooled near-tie could combine better early ZebraLogic text, delayed MATH answers and harmful state conversion. Each calls for a different allocation rule. The proposed decomposition adds a common replay control and extracts already available early outcomes, making that result much more informative.

There is also a published reason to demand this distinction. [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs](https://arxiv.org/abs/2611.38968) reports substantial asymmetry between the memories and weak interaction under its measurements. The project's opportunity is to demonstrate how the value of state changes during reasoning under a binding cap, including effects that static error measurements miss.

The user-named rivals remain essential. [PM-KVQ](https://arxiv.org/abs/2505.18610) already introduces progressive blockwise precision reduction. [BreadthKV](https://arxiv.org/abs/2610.05685) reports that offline attention error can be unreliable for selecting precision and uses end-to-end calibration. Neither has been properly evaluated at this project's 99 MB setting (`knowledge/literature/2505.18610.md`, `2610.05685.md`). FWD is a useful internal rival. Beating it would establish a reason to invest in the measured engine and published comparisons.

## Material uncertainties

The current 634-item mixture heavily weights ZebraLogic. The additional MATH seeds improve fork diagnosis but do not create additional independent problems. The HX1017 choice used benchmark accuracy, so these histories remain diagnostic. Fresh verdict items must stay separate.

The conversion check failed before the joint runs were held. It must pass before a carried-state result is interpreted. The running attention and extended-answer diagnostics have valid narrower questions on the available record. Their results were unavailable at review time.

```review
direction: {next: "Decompose the 9,728-token FP16-to-S7 switch into early completed answers, generated-text value and carried-state value, with FWD KV narrowing fixed. Finish the running KV diagnostics alongside it.", why: "FWD already comes within five answers of unchanged KV on 634 items. Early state precision has much larger and opposite task effects, and the recent interventions show that some forgetting helps. Establish which early benefit survives compression before designing the joint allocator.", evidence: "E-0193 step1.txt r2–5: static 84.2, FWD 89.1, NOSW 89.9. process/consults/1224-0230/bound.txt: FP16/K3 versus S7/K3 about +3.5 ZebraLogic and -17 MATH. E-0191 r137–139: correct completion rule +9.0, carried state +4.9. E-0192 r38–39: isolated forgetting +13.1 right. E-0193 r13: bulk K/V loss 14.9 on 121 forks.", test: "Count correct, wrong and open before 9,728 from saved runs. After repairing r11, compare FP16 and S7 prefixes under common S7 replay, then converted FP16 versus rebuilt S7 state on identical FP16 text and identical KV. Continue with FWD to the original deadline. Pair by item, report each task and full-population contributions.", cost: "CPU counts first, then approximately 2–4 GPU-hours including conversion smoke and replay controls. Existing r19, r21 and r22 continue.", decide: "If converted state adds correct answers with a paired interval above zero, model how its value decays after switching. If early completions or text carry the benefit, model the signed effect of early writes. If tasks disagree, test beneficial forgetting as the explanation at fixed widths. If neither task shows meaningful gain and the pooled upper bound is below two points, prioritize KV conversion and the strongest fixed-state rival."}
blockers: []
```