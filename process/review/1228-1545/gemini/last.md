# Research review 1228-0945 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-28 09:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1228-0945 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Let step 199 (X against O) finish with paired length added to its reading, and run the reference row (W4 weights, BF16 KV, unquantized state, nothing added) on the same items, seeds and target lengths at N4 and N8, then N16; read every arm as tokens-to-finish against it
- why: Ended texts are 96 to 100 % right in every arm, so the table measures length under a cap; no row says how much of that length compression causes, and an older record says W4 alone leaves a third of such items unfinished; the same row decides whether 'state error is paid twice, as damage and as KV for extra tokens' is the joint-setting problem the user asks for and whether forgetting is a repair or a base-model edit
- evidence: log.md:1641 (W4 + FP16 state closes 68.1 % of items the original closed), log.md:561; r3047 X .60 N4 never fills memory, 24.8 % past target; step 192 len192.txt 1,393 tokens = 6.4 MB vs 7.6 MB freed; step 191 GGA score same order .97-.99; r2904/r2905/r2976 forgetting +24 to +34, PM-KVQ 52.5 -> 83.8; C - N -2.5 [-7.8, 2.8]; read179b50_XYZNG.txt
- test: Reference against X and O on the same item-seeds: share ended by the target length, and paired tokens on texts both end; cost: about 5 to 6 GPU-h for N4 and N8 two seeds, 4 to 6 more for N16; the length reading of step 199 is free
- decide: if the reference ends at least 95 % and X - O has shorter texts with the lower end of right answers above 0 then claim: lowering state lengthens output, length is memory, the write law held through each width change removes it; otherwise (reference misses about what X misses) state the contribution as released state bytes and treat forgetting as a base-model edit in all rows or none; if X - O holds 0, put KL-derived retention (arm K) to the user once

### D1: the reviewer's whole analysis (read it all before choosing)

#### Research review 1228-0945

#### Recommendation

**Let step 199 (ours with and without the write correction, r3057 to r3062) finish, and beside it measure the one row the new table lacks: W4 weights with nothing compressed, on the same items, seeds and target lengths.** Then read every arm as tokens-to-finish against that row, not only as right answers.

**Why this is the next step.** In every step 179 arm, texts that end are 96 to 100 % right; all the lost accuracy is texts that do not end (`read179b50_XYZNG.txt`, log 07:11, 07:40). So the table measures output length under a cap, and nothing on file says how much of that length the compression causes.

- **An older record says much of it may not be compression at all.** On items the original closed by 16K, W4 weights with an FP16 state closed only 68.1 % (log.md:1641), and W4 alone cost 12 points of finishing (log.md:561). The class items were picked because the original ends them in one draw (plan.md Settings; c148).
- **At .60 N4 our arm never fills the memory**, yet 24.8 % of texts run past the target length (r3047). If the uncompressed W4 row misses about as many, X is already at the ceiling there.
- **The same row decides what the forgetting result means.** Forgetting gave R +24 to +34 points and took PM-KVQ from 52.5 to 83.8 at N16 (r2904, r2905, r2976). It also helps the unquantized state (step 37), so it may be an edit of the base model, not a repair of compression.

**What this gives the user's question** (08:41 to 09:44: a problem of the joint setting and its solution, not a mix). The candidate problem is already on file, measured but unused:

- **A state head's error is paid twice under a shared cap**: once as token damage, once as extra tokens that must be bought as KV from the same memory.
- **The second payment is as large as the first.** Equal-byte state plans differ by up to 1,393 tokens, 6.4 MB of 2-bit KV against 7.6 MB freed by the whole state drop (step 192, `len192.txt`).
- **No published score prices it, and ours does not either.** GGA+PW's cost in our queue gives the same order (.97 to .99, step 191).

Step 199 can show whether the write correction is the solution to that problem, but only if length is read. Its frozen reading has right answers and the reach split; add, before output lands, paired tokens on texts both arms end and the not-ended share. The reader already prints both.

**Decide.**
- **Reference ends at least 95 % and X − O shows shorter texts with the lower end of right answers above 0:** the claim is "lowering a state head lengthens the output, length is memory, holding the write law through each width change removes it". That is the user's 09:44 wording, with a mechanism.
- **Reference itself misses about what X misses at .60:** compression damage is small there and the table shows reach only. State the contribution as releasing state bytes (X − N +36.2, +23.5, +13.0 at .50), and report forgetting as a base-model edit in all rows or none.
- **X − O holds 0:** the write correction is not the contribution inside our method. The pairs on file already lean that way (C − N −2.5 [−7.8, 2.8] at 8 bit; D against G 2.0 against 1.2 at 2 bit). The only lever on file that moves length is then retention; put arm K to the user once (KL-derived, zero at 8 and 6 bit, smoke passed r3028).

**Against continuing unchanged.** X − O alone gives a number in points with no ceiling, and its forecast (+6, +10, +10) comes from static plans.

**Strongest unmeasured alternative: retention chosen per head by whole-text KL (arm K).** The user paused it at 08:57. The cheapest observation is the reference row itself: if the reference misses as much as X, K would be editing the base model and is not worth buying as a compression method.

#### Progress

**Six hours.**
- **A table at the new caps, nothing added, now exists.** X against PM-KVQ on a plain 8-bit state: +36.2, +23.5, +13.0 at .50 (N4, N8, N16); +24.5 at .60 N4; +3.8 [−1.8, 9.3] at .60 N8, open. GGA+PW and 2611.38968 are far below. N16 .60 is pending.
- **The lead is reach.** At PM-KVQ's own length limit it is −1.0 at N4 and +6.2 at N8 (r3017, r3019), and Z has nearly all of it (p99).
- **Six candidate terms for the criterion were tested and none changed held-out damage by 3 %**: decay price, forgetting per head and width, ramp, age, text-own price, cross terms (steps 181, 186, 196, 198, 197, 197b).
- **Stepwise against at-once is open**: X − Z averages +4.5 [1.8, 7.2] over three lengths, post hoc.
- **Engine**: fused state write, same bits, 1.81 times faster (r2832).

**Last direction (D1 D2 D3).**
- The kernel gate was met.
- The reach split was done and changed the reading.
- The measured damage of the queue on fresh texts (step 182) passed its smoke (r2891); I found no result of its main parts. The menu limit was removed by argument at 07:50 (arm X), not by that test.

**Three days and root cause.** The arc went from the forgetting law, to a joint win, to a per-head queue, to finding that reach and ending carry the accuracy. The stall has one cause: every idea is judged by first-order KL on fixed texts, which cannot see length, while accuracy is almost only length. Bytes-to-finish was found at 07:25 and set aside as not computable before generation; it does not need to be a score to be the problem statement.

#### Work bought twice

These share one cause: settings inherited in constants and drivers, listed nowhere. `settings.json` and `setcheck.py` (08:30) end it for specs. The one remaining change is to have the check also read each driver's forgetting constants, PW and menu file.

- **2611.38968 ran without PW**; every row was withdrawn (about 12 GPU-h by the logged run lengths).
- **Added forgetting was hidden in U8a and U8h**; all R, Q, P and M rows became side rows (tens of GPU-h; I did not sum them).
- **The served-menu leftover**: Y was rerun as X (about 8 GPU-h, +1 to +2 points).

#### Uncertainties

- I found no uncompressed W4 row under step 179 settings; if one exists, use it and skip the run.
- The 68.1 % figure is from other items and a 16K cap.
- I made no literature search and did not open the cited arXiv papers; the recommendation rests on the project's records.
- I ran no code and wrote nothing.

## D2 (direction)
- next: Finish Step 199 X versus O, then isolate precision-dependent write correction inside X with one strongly calibrated fixed pair of coefficients per head and the identical dynamic schedule.
- why: The user identified adapting write correction to mixed dynamic state precision as the contribution. Removing correction tests its value, while comparing against one fitted correction per head tests whether the adaptation itself is necessary.
- evidence: process/goal_sources.md 09:25, 09:30, 09:44; E-0194/log.md r1159 damage ratio .17 to .67 after narrowing, r2392 reinforcement 1.55, r2761 served law pass, 06:38 constants switched 158/158, r3016-r3021 X at .50 64.2/58.2/65.5 and post hoc X-Z +4.50 [1.8,7.2], r3056 smoke pass, r3057-r3062 running; code/joint187.py and joint199.py.
- test: Fit one exposure-weighted correction per head on calibration data. On 12-16 held-out texts replay real successive X cuts with inherited state and PW queue, comparing fixed versus switched coefficients for write error, effective retention and downstream damage. If warranted, run the fixed control at .50 N8 with two seeds.; cost: Step 199 already requested 8.4 GPU-hours. Additional estimated 0.5-1.5 GPU-hours for the pilot and 2-3 GPU-hours for conditional N8 accuracy.
- decide: Keep Step 199's frozen decision. If X beats O and switching reduces measured write error and held-out damage by at least 10% against the fitted fixed control, buy N8 accuracy. If the fixed control matches X, limit the claim to correction within dynamic allocation. If X fails against O, isolate progressive lowering with X's own final widths before further accuracy runs.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Keep Step 199 running. Test whether the correction must change with precision.

The best opportunity in the next six hours is to establish **why a recurrent state needs a different write correction as its precision falls during generation**. This is the contribution the user identified at 09:44. The current experiment is the right first half of that argument.

Finish `r3057–r3062` as planned. In parallel, prepare one additional ablation **inside X**, with exactly the same allocation, in which each head keeps one calibrated pair of write-correction coefficients throughout generation. Compare that with X, which switches coefficients whenever the head changes width.

This distinguishes three possibilities that matter for the paper.

| Comparison | What it establishes |
|---|---|
| X versus O, already running | Whether correcting writes improves the deployed dynamic method |
| X versus one fixed correction per head | Whether adapting the correction to changing precision earns its place |
| Measured write errors before and after actual width changes | Why the adaptation works, and whether the proposed explanation survives measurement |

The second comparison is more informative than another allocation experiment. A win over O alone would still be compatible with an ordinary correction calibrated once at a fixed precision.

#### What changed in six hours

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

#### What the last chosen direction established

The 03:49 decision in `decisions.jsonl` committed to three things.

1. **Faster state writes succeeded.** `r2832` reduced a 100-row L40S step from 124.9 to 69.0 ms, with identical values on the 16 smoke texts for both relevant implementations. At 200 slots the early rate reached 1,732 tokens/s. This is useful experimental acceleration, with the separate D3 throughput goal still open.

2. **The concern about lowering state unnecessarily was substantially narrowed.** At .60 N8, the earlier R and P tied at 89.8 (`r2795`). Under the settled settings X is 3.8 points ahead of N with an interval covering zero (`r3049`). The feared systematic loss has not appeared there. The .60 N16 comparison remains important.

3. **The fresh-text queue test was left unfinished in the record.** Step 182 passed its corrected read smoke at 05:37 (`r2891`). I found no completed paired damage comparison covering the promised R, restricted queue, unrestricted queue and state-last paths. The original 10% improvement question therefore remains unanswered. In accuracy, the earlier stepwise Q gained 0.5 points over R at .50 N4 and lost 1.2 at N8, both uncertain (`r2882`, `r2914`). Those arms also carried added forgetting, which the user subsequently excluded.

I would leave that older queue experiment deferred. The user’s latest question concerns a different mechanism, and reviving the old treatment would produce an answer for a configuration the project has retired.

#### The strongest idea was already in the three-day record

The important distinction is between a state that starts inaccurate and a state whose **subsequent updates behave differently because its representation has changed**.

Several observations already support pursuing this.

- **December 25.** Step 93 showed that the measured average recurrence alone reproduced 20.9 [17.7, 24.1] points of a 22.1-point deployed gap between two static plans on 746 unused items (`r1095`). Step 92 found that the old-content component accounted for most of that particular difference (`r1105`). This makes the recurrence a serious object of study and warns against attributing every improvement to write strength.
- **December 26.** Step 104 found that damage after narrowing was just .17 of the continuously compressed plan's damage in the first 64 tokens, increasing to .67 after 1,024–2,048 tokens (`r1159`). A precision change leaves a long-lived dependence on the inherited state.
- **December 27.** Step 169 isolated sets of state heads with equal bytes and equal summed squared effects whose measured damage differed by a factor of 1.55 [1.42, 1.70] (`r2392`). Step 176 subsequently found that incorporating this effect moved only 2.2% of freed state bytes. The discovery was real, but its leverage on the allocation was small.
- **December 28.** Step 178 showed that the calibrated write coefficients met the prescribed tolerances on the served head-width combinations (`r2761`). The 06:38 kernel check then verified that all 158 tested heads switched constants when their widths changed. X subsequently opened the remaining width combinations, so the earlier restricted-menu validation cannot automatically be extended to every transition X now takes.

The current implementation contains the essential mechanism. `code/joint187.py` selects the destination width's coefficients from the next write onward. `code/joint199.py` and `code/mk199.py` remove both coefficients at all five widths while preserving the schedule. The 09:36 smoke passed.

The literature also supports a narrower contribution. [Preserving Updates in Low-Bit Recurrent State Quantization](https://arxiv.org/abs/2610.15709) already identifies coherent errors from updates lost to rounding and proposes low-rank bypass and directional rounding. The project recognized that overlap in its 06:49 reading of `k55`. The paper leaves room for a result about maintaining a calibrated update rule across **successive changes of precision in the same inherited state**. Whether this space is genuinely novel needs further comparison before a priority claim.

#### Where the research slowed

The weak link has been **choosing a comparison that separates the proposed mechanism from other changes that improve accuracy**.

At 08:44 the researcher had independently ranked the write law first, then set it aside because correcting weak writes was published. The ensuing work investigated the damage buildup instead. That investigation was inexpensive and useful. The corrected Step 198 calculation, prompted by `partner/p99.md`, reduced held-out damage by only 0.2–1.2%, below the frozen 3% threshold (`log.md`, 09:20). Step 197 likewise found little promise in the tested text-specific prices and returned to interactions the user considered settled (`log.md`, 08:54).

The consequential mistake was treating the publication of a **general remedy** as a reason to deprioritize the question of **whether its calibration transfers between precision regimes**. The project had both the measurements and the switching implementation to ask that question sooner.

The same issue explains why the large earlier results did not resolve the contribution. Added forgetting alone moved N4 and N8 accuracy by roughly 24–34 points (`r2904`, `r2905`, `r2948`), and it also improved the unquantized model in the earlier Step 37. Most of the strongest headline gains were consequently ambiguous. The user has now removed that ambiguity from the main experiment. Keep that decision.

#### The cheapest decisive experiment

#### 1. Finish the existing ablation unchanged

Use the frozen Step 199 simultaneous intervals on X − O across .50 N4, N8 and N16. Retain accuracy as the primary outcome. Report completion and length as explanations where useful.

There are six jobs, each requesting 1.4 GPU-hours, or 8.4 GPU-hours requested in total. This work is already underway.

The result has three useful readings.

- A positive lower bound at one length with no demonstrated loss elsewhere supports keeping the correction.
- Intervals spanning zero leave its benefit unresolved.
- Upper bounds below three points throughout make a substantial contribution from the correction unlikely under these settings.

Do not launch additional baseline variants, forgetting arms, or independence tests.

#### 2. Prepare a strong fixed-correction control while O runs

For every head, fit one pair of coefficients across the widths it actually occupies, using calibration texts and the amount of time spent at each width. Permit the fixed fit to use the best available calibration information. A control that simply keeps the 8-bit coefficients would be too easy to beat if those coefficients are nearly zero.

Keep the head's correction fixed throughout generation. Preserve X's widths, transition times, PW queue, state codec, KV operations, cap and samples. Both arms must use the same absence of added forgetting.

Start with existing calibration records and a small held-out replay of **actual successive transitions**, especially heads that spend meaningful time at multiple widths. The replay should preserve the quantized inherited matrix and queued updates across each transition. `code/replay186.py` initializes separate width trajectories and clears the queue at the fork, so it needs a small adaptation for this question.

Measure three quantities on the same texts.

- The observed deviation of the two write terms from their intended values after each cut.
- The accompanying old-content coefficient, since changing the write correction can also change effective retention.
- Paired downstream damage over the same remaining tokens.

That second measurement matters. The earlier `E-0194/log.md` entry at December 24 11:53 found that correcting writes moved effective forgetting dramatically in several 2-bit heads. The Step 186 amendment in `plan.md` likewise records residual decay of about −.047 per write at 2 bits even with zero explicit added forgetting. Setting the explicit coefficient to zero does not guarantee identical effective retention.

My proposed spending rule is to require a repeatable reduction in write error and at least 10% lower paired held-out damage against the fitted fixed control before buying another complete accuracy row. This is a proposed threshold, separate from Step 199's existing rule. Start with 12–16 texts and a few representative transition windows. Budget roughly 0.5–1.5 GPU-hours for the pilot, subject to measured replay throughput.

#### 3. Buy one accuracy comparison only if the mechanism survives

If X beats O and the fixed-control replay shows meaningful separation, run the fixed correction at .50 N8 first. This is the most useful middle case, with substantial room for improvement and a long sequence over which errors can accumulate. Budget approximately two to three GPU-hours for two seeds, based on the current requests.

If the fixed correction matches X, retain the simpler interpretation that write correction transfers to dynamic allocation. Drop the stronger claim that its adaptation is necessary. If X beats O but the replay metric predicts no improvement, investigate whether the replay misses the generation behavior before concluding that the fixed control is equivalent.

If X fails against O, stop expanding the correction experiment. The strongest remaining direction is to isolate progressive lowering from width selection using X's own final widths and the same correction, with a cheap fixed-text comparison before committing to generation. The post hoc X − Z result makes that alternative worth preserving.

#### What would make the next six hours faster

The GPU-side improvements have been substantial. The 04:34 log identified four to eight minutes of repeated compilation per run and introduced shared Triton caches. The 08:35–08:45 entries show that sending waiting work across Slurm pools actually advanced .60 X before the local duplicates started. Continue that practice, including the compatible 48 GB pool.

The larger preventable loss was generating the original U comparison without PW after the user had been told every arm included it. The 08:30 entry identifies the cause precisely—settings existed in several prose records and were never checked against the driver. The replacement S runs recovered the agreed configuration, although the .60 selection grid still came from measurements without PW (`r3054`, `r3055`; `partner/p99.md`). The available record does not establish the total GPU-hours spent on those superseded runs.

`settings.json` and `code/setcheck.py` are a good correction. Extend the same check to **derived ablations**, recording their parent and the only fields allowed to differ. The current main-arm registry contains X, N, G and S. Step 199 instead has its own explicit construction and assertions. Those are sufficient evidence to let it finish. Making the parent comparison reusable would prevent the next ablation from depending on another bespoke check.

The guiding research change is equally small. Every proposed contribution should name the strongest simpler method that would explain the same observation, then identify the cheapest comparison that separates them. Here that simpler method is one corrective calibration per head. The existing results do not settle whether it suffices.

## D3 (direction)
- next: Finish Step 199 (X - O, r3057-r3062) and .60 N16 X (r3042-r3043); in parallel (1) audit U{8,6,4,3,2}z_cmp.npz on CPU and run a closed-loop replay removing X's three write-correction heuristics (1.05 guard, 0.5 clip, grid-edge lam=32) per c145, and (2) measure physical peak VRAM of X vs N and prototype a shared state slab to close the 5-store / 2x-ring gap; then branch on X - O to either lock heuristic-free X for fresh-set + 9B transfer or run X_nearest at N4 .50
- why: Clean zero-forgetting .50/.60 tables now show X decisively beats N, G, S, while every score-formula novelty (comp191, Steps 186/196/197/198) failed to separate from simpler rules; turning dynamic mixed-precision write correction into a clean, heuristic-free mechanism and closing the physical-VRAM loophole directly answers the user's 08:41-09:44 top-tier contribution requirement before spending on fresh-set and 9B verdicts
- evidence: goal_sources.md 08:41-09:44; read179a50_XYNG.txt (X 64.2 vs N 28.0); read179b50_XYZNG.txt (X 58.2 vs N 34.8); read179c50_XYZNG.txt (X 65.5 vs N 52.5); comp191.txt (r=.97-.99 vs GGA); log.md L4485 (guard/clip/lam), L4766 (Step 198 fail), L4773-L4782 (Step 199 r3056 PASS, r3057-r3062 running); c145/answer.md; partner/p99.md
- test: While r3057-r3062 finish: (a) CPU variance decomposition of bh, ch across (head, width) + closed-loop replay on the 12 Step 186 texts comparing X's write correction with/without guard=1.05, clip=0.5, and lam>32/0; (b) physical peak VRAM measurement of X vs N at N4/N8 .50; (c) conditional on small X - O, run X_nearest (plain nearest state codec, same X schedule) at N4 .50; cost: 0 GPU-h CPU audit + ~1-1.5 GPU-h closed-loop heuristic replay + ~0.5-1 GPU-h physical VRAM benchmark; conditional ~1.5 GPU-h for N4 .50 X_nearest if X - O < +5
- decide: If X - O >= +5 (CI > 0 at N8 or N16 .50) and heuristic-free write correction matches X in closed-loop KL, lock heuristic-free X with a shared physical state slab and run locked fresh-set (.50) + Qwen3.5-9B (.50 N4/N8) transfer; otherwise (X - O upper CI < +5) run N4 .50 X_nearest to separate quad+RSR from dynamic memory sharing, then proceed to shared-slab physical memory + fresh-set + 9B validation

### D3: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish the running Step 199 write-correction ablation (`X - O`, `r3057–r3062`) and `.60 N16 X` (`r3042–r3043`), and in parallel turn the write correction into a clean, heuristic-free dynamic mixed-precision mechanism while closing the physical-peak-memory gap — then branch on `X - O` to either lock the method for fresh-set + 9B validation or isolate the true codec driver.**

Over the next six hours, execute two cheap parallel gates (~2–3 GPU-h total) while `r3057–r3062` finish (~10:55):

1. **Audit and de-heuristicize `X`'s write correction (`b, c`) on CPU + closed-loop replay (~1–1.5 GPU-h):**
   - **0 GPU-h (CPU):** Inspect `U{8,6,4,3,2}z_cmp.npz` to quantify how `bh, ch` scale across `(head, width)` — specifically whether they follow a simple width/step-size law or are an arbitrary 768×5 lookup table — and verify whether `X` actually enters different `(b, c)` regimes than static `Z` during generation.
   - **~1–1.5 GPU-h (12 held-out Step 186 texts, closed-loop replay per [c145/answer.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/consults/c145/answer.md)):** Test removing the three hand-set heuristics inside `X`'s write correction (`1.05` head guard, `0.5` step clip, and `lam = 32` at its grid edge; [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L4485)) against a single closed-form / unguarded rule.
2. **Measure true physical peak VRAM of `X` vs `N` and close the concurrent-store loophole (~0.5–1 GPU-h):**
   - `X` currently allocates **five separate state stores** (`8, 6, 4, 3, 2`-bit concurrently in `state179.py`) plus **256-slot KV rings** (`2×` the 128-token ledger allowance in `pkv179k.py`), so its physical peak VRAM exceeds `N`'s even when the ledger matches. Before claiming an equal-memory win on a fresh set or 9B, measure `torch.cuda.max_memory_allocated` for `X` and `N` at N4/N8 `.50` and plan/prototype a single shared byte-pool (or reclaimed-slab state store) so the dynamic memory release is physically real.
3. **Branch decisively when Step 199 (`X - O`) lands (~10:55):**
   - **If `X - O >= +5` points (95% CI > 0 at N8 or N16 `.50`) AND the heuristic-free write correction matches `X` in closed-loop replay:** Lock the heuristic-free `X` as the paper's method — **(a) unified marginal-KL/byte dynamic joint KV+state allocation** coupled with **(b) heuristic-free, width-indexed write-law preservation** that prevents low-bit write attenuation after mid-sequence state downgrades — and spend the rest of the 6-hour window on the two remaining Charter/paper gates: **one locked fresh evaluation set** (held-out MATH + ZebraLogic, `.50`) and **Qwen3.5-9B transfer** (`.50` N4/N8, exact gate already passed in `r2087`).
   - **If `X - O` is small (upper CI `< +5` across N4/N8/N16):** `b, c` is *not* what carries `X`'s win. Immediately run a **1-cell codec ablation (~1.5 GPU-h, N4 `.50`)**: `X_nearest` (arm `X`'s schedule with plain nearest state quantization, removing `quad phase + RSR` as well as `b, c`) vs `O` vs `X`. That separates whether `X`'s edge over `N`/`G` comes from `quad + RSR` or purely from dynamic joint memory release; either way, stop searching for a new score formula and shift to physical shared-pool memory + fresh-set + 9B validation.

#### Why this matters now (and vs. alternatives)

- **The three-day arc converged on a stark reality:**
  - *12-25 → 12-26:* Isolated the forgetting-law cause of `HX1017` (`r1095`), then decoupled bit-width from forgetting (`Step 142`).
  - *12-27:* Built per-head KV + state pricing in one nat unit and unified the codec/window (`Step 179`).
  - *12-28 03:45 → 09:45:* Removed the massive added-forgetting confound (`+24` to `+34` pts, `r2904–r2905`, `r2948`, `r2976`), proved `X` cleanly beats all three published baselines (`N, G, S`) at `.50` (`64.2 / 58.2 / 65.5` vs `N` `28.0 / 34.8 / 52.5` and `G=S` `1.2 / 0.0 / 0.0`, [read179a50_XYNG.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read179a50_XYNG.txt), [read179b50_XYZNG.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read179b50_XYZNG.txt), [read179c50_XYZNG.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read179c50_XYZNG.txt)), and **systematically falsified every "clever score" novelty candidate**:
    - Price formula vs GGA+PW's published squared-gradient cost: `.97–.99` rank correlation, identical reach, only `+5–10%` damage difference by our own price ([comp191.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/comp191.txt)).
    - Width-dependent forgetting (`Step 186/188`): missed its `5%` gate over per-head `x`; `8`-bit `x = 0` (`+0.01 [-0.03, 0.05]`, `r2964`); set aside by user (`08:57`).
    - Post-switch damage ramp (`Step 196/198`): real observation, but pricing it in the greedy queue (even at actual age) saves only `0.2–1.2%` held-out damage (failed `3%` gate, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L4766)).
    - Per-text and cross-head signed pricing (`Step 197`, [c155/answer.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/consults/c155/answer.md)): `1–8%` oracle ceiling, `~0` state×KV correlation.
    - Bytes-to-finish (`Step 192`, `c151`): huge effect (`1,393` tokens = `6.4 MB` KV), but uncomputable before generation.
  - Meanwhile, the user's newest words ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L406-L416), `08:41–09:44`) are explicit: *the problem setting and benchmark numbers alone are not a top-tier main-paper contribution; the method itself must have a clean, non-heuristic contribution — currently anchored on write correction adapted to dynamic mixed-precision state.*
- **vs. Continuing the current course unchanged:** Just grading `X - O` and declaring static offline `b, c` constants as the contribution leaves two fatal reviewer objections intact: (1) three unprincipled heuristics (`1.05` guard, `0.5` clip, `lam = 32` grid edge) inside `b, c` that make it look ad-hoc next to BDR (`2610.15709`), and (2) `X` using *more* physical VRAM than `N` due to 5 concurrent state stores and 2× KV rings. And if `X - O` turns out small, continuing without the `X_nearest` fallback leaves the method story empty again.
- **vs. Strongest unmeasured alternative — Calibration-free / online analytical write-law correction:** Instead of fitting 768×5 offline `(b_h(w), c_h(w))` constants on calibration trajectories, derive the write-gain compensation analytically from the live quantizer step size and update SNR (zero offline fitting, automatic across widths and models). **Cheapest observation (~0 GPU-h):** The CPU variance decomposition of `U{8,6,4,3,2}z_cmp.npz` in Step 1 above immediately reveals whether `bh, ch` collapses to a low-parameter analytical function of `(width, step_size / write_norm)`; only if `> 80%` of variance is explained (and `X - O >= +5`) is it worth buying a ~1 GPU-h closed-loop replay of an analytical formula.

---

#### Progress

#### Last six hours (12-28 03:45 → 09:45)
- **Fused state-write kernels & startup speed (last review D1/D2):** **Established.** `kern180` (`r2799`, `r2832`) passed bit-exact (`0` of `39.3 G` bytes differ) and sped up step time `1.81×` (`124.9 → 69.0 ms/step`; `1,732 tok/s` at 200 slots); shared Triton cache (`seed180.sh`) eliminated 4–8 min per-run compile stalls.
- **Clean, zero-forgetting main table (`.50` complete; `.60` N4/N8 complete, N16 `X` running):**
  - **`.50` (`X` vs `N` / `G=S` / `Z`, 400 texts each):**
    - N4: `X 64.2` vs `N 28.0` (`+36.2 [29.7, 42.8]`), `G=S 1.2` (`+63.0`), `Z 59.5` (`+4.8 [-0.8, 10.2]`, `r3017`).
    - N8: `X 58.2` vs `N 34.8` (`+23.5 [16.3, 30.7]`), `G=S 0.0` (`+58.2`), `Z 54.2` (`+4.0 [-0.8, 8.8]`, `r3019`).
    - N16: `X 65.5` vs `N 52.5` (`+13.0 [7.2, 18.8]`), `G=S 0.0` (`+65.5`), `Z 60.8` (`+4.8 [-0.5, 10.0]`, `r3021`). Post-hoc mean `X - Z = +4.5 [1.8, 7.2]` across `.50`, though `Z` differs in both widths and at-once lowering.
  - **`.60` (`X` vs `N` / `G` / `S`):**
    - N4: `X 75.2` vs `N 50.8` (`+24.5 [16.8, 32.2]`), `G 47.0` (`+28.2`), `S 14.0` (`+61.2`, `r3047`, `r3054`).
    - N8: `X 66.5` vs `N 62.8` (`+3.8 [-1.8, 9.3]`, open — importantly, `X` does **not** lose to `N` where 8-bit state nearly fits!), `G 37.2` (`+29.2`), `S 22.2` (`+44.2`, `r3049`, `r3055`).
- **What the last chosen direction (`1228-0345`, `D1 D2 D3`) established, left open, or never tested:**
  - *Fused state write (`kern180`):* **Established** (`1.81×` faster, bit-exact).
  - *Common-horizon `R - P` / `X - N` decomposition (`reach179` / `reach190`):* **Established.** At N4 `.50`, `X`'s `+36.2` over `N` is entirely reach (`-1.0 [-6.5, 4.5]` by `N`'s limit); at N8 and N16 `.50`, `X` also leads by `N`'s own limit (`+6.2 [0.5, 12.0]`, `+8.2 [4.0, 12.8]`), though at N8 `Z` already captures `23` of `X`'s `25` extra successes ([p99.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p99.md)).
  - *Fresh fixed-text measured damage of `R`, `Q`, unlimited `Q` (`Step 182`):* **Never tested** beyond smoke `s182b` (`r2891`), as `R/Q` were retired when added forgetting was dropped.
  - *Physical peak VRAM (`256`-slot rings, 5 separate state stores):* **Still untested.**
- **Root cause where it stalled:** The project spent the window chasing a *scheduling/scoring* novelty that kept collapsing to simpler rules (`comp191`, `Step 186`, `Step 196/198`, `Step 197`), while the one component that *does* separate `X`'s low-bit state from naive quantization — the write-law correction (`b, c`) — remained an unexamined, heuristic-laden offline table (`guard=1.05`, `clip=0.5`, `lam=32`), and physical memory / fresh-set / 9B proofs waited behind repeated re-runs of the 4B dev table.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

1. **Hidden defaults (`U8a + A2F` / `U8h` added forgetting, missing PW in `U`, and leftover `cells178.npz` in `Y`) caused ~60–75 GPU-h of superseded runs:**
   - *Added forgetting (~35–45 GPU-h):* `R`, `Q`, `P`, and `M` ran across N4/N8/N16 `.60`/`.50` (`r2802–r2888`, `r2921–r2926`, `r2954–r2957`, `r2972–r2977`, `r3008–r3009`) before the user cut added forgetting (`08:19`) and retired all four arms (`settings.json`). `P` was even described as plain 8-bit until `04:45` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L4412)).
   - *`arm U` without PW (~12–15 GPU-h):* Ran from 12-27 through `08:30` without PW despite the user's 12-27 `20:57` rule; withdrawn and re-run as `S` (`r3034–r3037`, `r3044–r3045`, `r3054–r3055`).
   - *`arm Y` with `cells178.npz` (~10–12 GPU-h):* Inherited Step 178's `A2F`-based mask into zero-forgetting `Y` (`r2980–r2995`), banning 2-bit on 403/768 heads and forcing a full `.50`/`.60` re-run as `X` (`r3016–r3021`, `r3042–r3049`).
   - *`.70` baselines (~0.5 GPU-h + queue churn):* 18 runs (`r2927–r2945`) launched at `06:10` and cancelled at `06:21`.
   - **Why it could happen:** Experimental settings and artifact compatibility lived in scattered prose and driver scripts rather than one machine-checked contract; `settings.json` + `setcheck.py` (added `08:30`) fixed spec-level checks, but still does not verify driver internals (codec rounding/dither, `guard/clip/lam`, sampling) or artifact provenance (`cells*.npz`, `U*cmp.npz`).
   - **One change that ends it:** Extend `settings.json` + `setcheck.py` so every driver and input artifact (`cells`, `coef`, `codec`, `sampling`) carries a required contract header asserted equal to `settings.json` at launch, rejecting any run whose driver or artifact carries an undeclared flag.

2. **Minor launch/env failures (~2–3 GPU-h):** Hook variable collision (`r2820–r2822`), `x > 0` overflow (`r2908–r2913`), missing `V178w*.pt` on shared storage (`r2984–r2986`), launcher name check (`r3010–r3015`), full `/` disk on gs14 (`r3025`). All fixed promptly; Slurm utilization was high (`process/status.txt` `08:46`: gs14 8/8 busy, shared pools congested).

---

#### Material Uncertainties

- **Pending Step 199 (`X - O`, `r3057–r3062`) and `.60 N16` (`r3042–r3043`):** Neither has graded yet. If `X - O` is near zero, `b, c` is not the contribution and the `X_nearest` diagnostic becomes urgent; if `X - O` is `+6` to `+10` as forecasted, de-heuristicizing `b, c` and proving physical memory + fresh-set + 9B transfer is the straightest line to a paper.
- **`S` loss grid without PW:** `S`'s `.60` N4/N8 picks (`4`-bit / `6`-bit uniform state) still come from the pre-PW loss grid ([p99.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p99.md), [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L4766)); disclose as a limit (at `.50` bytes alone force 2-bit).
- **Development-set selection & single model:** All Step 179–199 results are on the 200 development items per class (selected because uncompressed 4B finishes them) on Qwen3.5-4B only; locked fresh evaluation and 9B transfer remain required by [CHARTER.md](file:///login2-data/leesangjun/SJ/actquant/rloop/CHARTER.md).
- **Scope read:** `PROMPT.md`, `root.txt`, `event.md`, `last.md`, `CHARTER.md`, `RESEARCH.md`, `process/goal_sources.md`, `prompts/gap.md`, `process/status.txt`, `experiments/E-0194/settings.json`, `plan.md` (lines 1–100, 1590–1626), `log.md` (lines 4356–4784), `jobs.jsonl` (tail 35), `partner/p96.md–p99.md`, `process/consults/c145/answer.md`, `c153/answer.md`, `c154/answer.md`, `c155/answer.md`, `read179a50_XYNG.txt`, `read179b50_XYZNG.txt`, `read179c50_XYZNG.txt`, `read179a60_XYZNG.txt`, `read179b60_XYNG.txt`, `comp191.txt`, `ramp196.txt`, `code/joint187.py`, `code/joint199.py`, `code/mk199.py`. Ran no project code, wrote nothing, opened no other review folder.


## The researcher's choice
{"review": "process/review/1228-0945", "time": "2026-12-28 10:02", "chosen": "own: D2, with D3's removal of the hand-set guards, after step 199", "why": "Step 199 decides first (N4: +3.0 [-2.8, 8.8], not shown). D2's one fixed fitted correction a head is the right simple rival for a claim that the correction must follow the width. D3's removal of guard and clip was tried as step 200's derived rule and failed on read error. D1's uncompressed reference row is useful but the user said to measure only the three settled baselines, so it is put to the user, not launched", "test": "X - O at N8 and N16 .50 by the frozen reading; then whole-model KL in closed loop on held-out texts with real cuts: nearest, table, one fixed pair a head, derived rule"}
