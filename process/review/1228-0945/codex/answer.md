# Keep Step 199 running. Test whether the correction must change with precision.

The best opportunity in the next six hours is to establish **why a recurrent state needs a different write correction as its precision falls during generation**. This is the contribution the user identified at 09:44. The current experiment is the right first half of that argument.

Finish `r3057–r3062` as planned. In parallel, prepare one additional ablation **inside X**, with exactly the same allocation, in which each head keeps one calibrated pair of write-correction coefficients throughout generation. Compare that with X, which switches coefficients whenever the head changes width.

This distinguishes three possibilities that matter for the paper.

| Comparison | What it establishes |
|---|---|
| X versus O, already running | Whether correcting writes improves the deployed dynamic method |
| X versus one fixed correction per head | Whether adapting the correction to changing precision earns its place |
| Measured write errors before and after actual width changes | Why the adaptation works, and whether the proposed explanation survives measurement |

The second comparison is more informative than another allocation experiment. A win over O alone would still be compatible with an ordinary correction calibrated once at a fixed precision.

## What changed in six hours

The project has advanced substantially toward the experimental goal. The remaining difficulty is explaining which part of the method deserves credit.

The current main comparison uses a common KV codec, the PW write queue, natural generation, no added forgetting, and termination when the lowest widths exhaust memory. The latest results are these, in percentage points of correct answers.

| Memory ratio | Length | X, current method | N, progressive KV with fixed 8-bit state | X − N, simultaneous 95% interval |
|---|---:|---:|---:|---:|
| .50 | N4 | 64.2 | 28.0 | +36.2 |
| .50 | N8 | 58.2 | 34.8 | +23.5 [16.3, 30.7] |
| .50 | N16 | 65.5 | 52.5 | +13.0 [7.2, 18.8] |
| .60 | N4 | 75.2 | 50.8 | +24.5 [16.8, 32.2] |
| .60 | N8 | 66.5 | 62.8 | +3.8 [−1.8, 9.3] |

Sources are `experiments/E-0194/log.md`, `r3016–r3021`, `r3047`, `r3049`, especially the combined reading at 09:40. N16 at .60 was still outstanding at review time.

The .50 result is a credible reason to pursue the problem. At N8, 17.2 of the 23.5 points come from generating farther before memory fills. At N16, 8.2 of the 13-point gain is already present at N's length limit. The benefit changes with length. At .60 N8, where an 8-bit state nearly lasts to the target, the advantage remains uncertain.

There is also a promising result within the method. X beats Z, which lowers directly to the fixed A2 widths, by 4.75, 4.00 and 4.75 points at .50. The average is +4.50 [1.8, 7.2], calculated after seeing the results. Each individual interval includes zero, and Z changes both the width assignment and the lowering policy. This gives a reason to investigate the method further, without establishing the value of its search criterion (`log.md`, 09:40; `partner/p99.md`).

These remain development results with memory matched by the ledger. Physical peak memory is still owed under `CHARTER.md §1.1`. Neither the current results nor the proposed ablation settle that acceptance condition.

### What the last chosen direction established

The 03:49 decision in `decisions.jsonl` committed to three things.

1. **Faster state writes succeeded.** `r2832` reduced a 100-row L40S step from 124.9 to 69.0 ms, with identical values on the 16 smoke texts for both relevant implementations. At 200 slots the early rate reached 1,732 tokens/s. This is useful experimental acceleration, with the separate D3 throughput goal still open.

2. **The concern about lowering state unnecessarily was substantially narrowed.** At .60 N8, the earlier R and P tied at 89.8 (`r2795`). Under the settled settings X is 3.8 points ahead of N with an interval covering zero (`r3049`). The feared systematic loss has not appeared there. The .60 N16 comparison remains important.

3. **The fresh-text queue test was left unfinished in the record.** Step 182 passed its corrected read smoke at 05:37 (`r2891`). I found no completed paired damage comparison covering the promised R, restricted queue, unrestricted queue and state-last paths. The original 10% improvement question therefore remains unanswered. In accuracy, the earlier stepwise Q gained 0.5 points over R at .50 N4 and lost 1.2 at N8, both uncertain (`r2882`, `r2914`). Those arms also carried added forgetting, which the user subsequently excluded.

I would leave that older queue experiment deferred. The user’s latest question concerns a different mechanism, and reviving the old treatment would produce an answer for a configuration the project has retired.

## The strongest idea was already in the three-day record

The important distinction is between a state that starts inaccurate and a state whose **subsequent updates behave differently because its representation has changed**.

Several observations already support pursuing this.

- **December 25.** Step 93 showed that the measured average recurrence alone reproduced 20.9 [17.7, 24.1] points of a 22.1-point deployed gap between two static plans on 746 unused items (`r1095`). Step 92 found that the old-content component accounted for most of that particular difference (`r1105`). This makes the recurrence a serious object of study and warns against attributing every improvement to write strength.
- **December 26.** Step 104 found that damage after narrowing was just .17 of the continuously compressed plan's damage in the first 64 tokens, increasing to .67 after 1,024–2,048 tokens (`r1159`). A precision change leaves a long-lived dependence on the inherited state.
- **December 27.** Step 169 isolated sets of state heads with equal bytes and equal summed squared effects whose measured damage differed by a factor of 1.55 [1.42, 1.70] (`r2392`). Step 176 subsequently found that incorporating this effect moved only 2.2% of freed state bytes. The discovery was real, but its leverage on the allocation was small.
- **December 28.** Step 178 showed that the calibrated write coefficients met the prescribed tolerances on the served head-width combinations (`r2761`). The 06:38 kernel check then verified that all 158 tested heads switched constants when their widths changed. X subsequently opened the remaining width combinations, so the earlier restricted-menu validation cannot automatically be extended to every transition X now takes.

The current implementation contains the essential mechanism. `code/joint187.py` selects the destination width's coefficients from the next write onward. `code/joint199.py` and `code/mk199.py` remove both coefficients at all five widths while preserving the schedule. The 09:36 smoke passed.

The literature also supports a narrower contribution. [Preserving Updates in Low-Bit Recurrent State Quantization](https://arxiv.org/abs/2610.15709) already identifies coherent errors from updates lost to rounding and proposes low-rank bypass and directional rounding. The project recognized that overlap in its 06:49 reading of `k55`. The paper leaves room for a result about maintaining a calibrated update rule across **successive changes of precision in the same inherited state**. Whether this space is genuinely novel needs further comparison before a priority claim.

### Where the research slowed

The weak link has been **choosing a comparison that separates the proposed mechanism from other changes that improve accuracy**.

At 08:44 the researcher had independently ranked the write law first, then set it aside because correcting weak writes was published. The ensuing work investigated the damage buildup instead. That investigation was inexpensive and useful. The corrected Step 198 calculation, prompted by `partner/p99.md`, reduced held-out damage by only 0.2–1.2%, below the frozen 3% threshold (`log.md`, 09:20). Step 197 likewise found little promise in the tested text-specific prices and returned to interactions the user considered settled (`log.md`, 08:54).

The consequential mistake was treating the publication of a **general remedy** as a reason to deprioritize the question of **whether its calibration transfers between precision regimes**. The project had both the measurements and the switching implementation to ask that question sooner.

The same issue explains why the large earlier results did not resolve the contribution. Added forgetting alone moved N4 and N8 accuracy by roughly 24–34 points (`r2904`, `r2905`, `r2948`), and it also improved the unquantized model in the earlier Step 37. Most of the strongest headline gains were consequently ambiguous. The user has now removed that ambiguity from the main experiment. Keep that decision.

## The cheapest decisive experiment

### 1. Finish the existing ablation unchanged

Use the frozen Step 199 simultaneous intervals on X − O across .50 N4, N8 and N16. Retain accuracy as the primary outcome. Report completion and length as explanations where useful.

There are six jobs, each requesting 1.4 GPU-hours, or 8.4 GPU-hours requested in total. This work is already underway.

The result has three useful readings.

- A positive lower bound at one length with no demonstrated loss elsewhere supports keeping the correction.
- Intervals spanning zero leave its benefit unresolved.
- Upper bounds below three points throughout make a substantial contribution from the correction unlikely under these settings.

Do not launch additional baseline variants, forgetting arms, or independence tests.

### 2. Prepare a strong fixed-correction control while O runs

For every head, fit one pair of coefficients across the widths it actually occupies, using calibration texts and the amount of time spent at each width. Permit the fixed fit to use the best available calibration information. A control that simply keeps the 8-bit coefficients would be too easy to beat if those coefficients are nearly zero.

Keep the head's correction fixed throughout generation. Preserve X's widths, transition times, PW queue, state codec, KV operations, cap and samples. Both arms must use the same absence of added forgetting.

Start with existing calibration records and a small held-out replay of **actual successive transitions**, especially heads that spend meaningful time at multiple widths. The replay should preserve the quantized inherited matrix and queued updates across each transition. `code/replay186.py` initializes separate width trajectories and clears the queue at the fork, so it needs a small adaptation for this question.

Measure three quantities on the same texts.

- The observed deviation of the two write terms from their intended values after each cut.
- The accompanying old-content coefficient, since changing the write correction can also change effective retention.
- Paired downstream damage over the same remaining tokens.

That second measurement matters. The earlier `E-0194/log.md` entry at December 24 11:53 found that correcting writes moved effective forgetting dramatically in several 2-bit heads. The Step 186 amendment in `plan.md` likewise records residual decay of about −.047 per write at 2 bits even with zero explicit added forgetting. Setting the explicit coefficient to zero does not guarantee identical effective retention.

My proposed spending rule is to require a repeatable reduction in write error and at least 10% lower paired held-out damage against the fitted fixed control before buying another complete accuracy row. This is a proposed threshold, separate from Step 199's existing rule. Start with 12–16 texts and a few representative transition windows. Budget roughly 0.5–1.5 GPU-hours for the pilot, subject to measured replay throughput.

### 3. Buy one accuracy comparison only if the mechanism survives

If X beats O and the fixed-control replay shows meaningful separation, run the fixed correction at .50 N8 first. This is the most useful middle case, with substantial room for improvement and a long sequence over which errors can accumulate. Budget approximately two to three GPU-hours for two seeds, based on the current requests.

If the fixed correction matches X, retain the simpler interpretation that write correction transfers to dynamic allocation. Drop the stronger claim that its adaptation is necessary. If X beats O but the replay metric predicts no improvement, investigate whether the replay misses the generation behavior before concluding that the fixed control is equivalent.

If X fails against O, stop expanding the correction experiment. The strongest remaining direction is to isolate progressive lowering from width selection using X's own final widths and the same correction, with a cheap fixed-text comparison before committing to generation. The post hoc X − Z result makes that alternative worth preserving.

## What would make the next six hours faster

The GPU-side improvements have been substantial. The 04:34 log identified four to eight minutes of repeated compilation per run and introduced shared Triton caches. The 08:35–08:45 entries show that sending waiting work across Slurm pools actually advanced .60 X before the local duplicates started. Continue that practice, including the compatible 48 GB pool.

The larger preventable loss was generating the original U comparison without PW after the user had been told every arm included it. The 08:30 entry identifies the cause precisely—settings existed in several prose records and were never checked against the driver. The replacement S runs recovered the agreed configuration, although the .60 selection grid still came from measurements without PW (`r3054`, `r3055`; `partner/p99.md`). The available record does not establish the total GPU-hours spent on those superseded runs.

`settings.json` and `code/setcheck.py` are a good correction. Extend the same check to **derived ablations**, recording their parent and the only fields allowed to differ. The current main-arm registry contains X, N, G and S. Step 199 instead has its own explicit construction and assertions. Those are sufficient evidence to let it finish. Making the parent comparison reusable would prevent the next ablation from depending on another bespoke check.

The guiding research change is equally small. Every proposed contribution should name the strongest simpler method that would explain the same observation, then identify the cheapest comparison that separates them. Here that simpler method is one corrective calibration per head. The existing results do not settle whether it suffices.

```review
direction: {next: "Finish Step 199 X versus O, then isolate precision-dependent write correction inside X with one strongly calibrated fixed pair of coefficients per head and the identical dynamic schedule.", why: "The user identified adapting write correction to mixed dynamic state precision as the contribution. Removing correction tests its value, while comparing against one fitted correction per head tests whether the adaptation itself is necessary.", evidence: "process/goal_sources.md 09:25, 09:30, 09:44; E-0194/log.md r1159 damage ratio .17 to .67 after narrowing, r2392 reinforcement 1.55, r2761 served law pass, 06:38 constants switched 158/158, r3016-r3021 X at .50 64.2/58.2/65.5 and post hoc X-Z +4.50 [1.8,7.2], r3056 smoke pass, r3057-r3062 running; code/joint187.py and joint199.py.", test: "Fit one exposure-weighted correction per head on calibration data. On 12-16 held-out texts replay real successive X cuts with inherited state and PW queue, comparing fixed versus switched coefficients for write error, effective retention and downstream damage. If warranted, run the fixed control at .50 N8 with two seeds.", cost: "Step 199 already requested 8.4 GPU-hours. Additional estimated 0.5-1.5 GPU-hours for the pilot and 2-3 GPU-hours for conditional N8 accuracy.", decide: "Keep Step 199's frozen decision. If X beats O and switching reduces measured write error and held-out damage by at least 10% against the fitted fixed control, buy N8 accuracy. If the fixed control matches X, limit the claim to correction within dynamic allocation. If X fails against O, isolate progressive lowering with X's own final widths before further accuracy runs."}
blockers: []
```