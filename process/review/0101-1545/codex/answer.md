# Recommendation

**Finish steps 403 and 404, then isolate the cause of Qwen’s state-storage loss before designing another allocation score or rounding rule.** The next experiment should separate repeated rounding of the recurrent matrix from repeated compression of the eight pending updates. This is already identified in `partner/p193.md` and owed item 82. The new evidence makes it the highest-value unresolved question.

The strongest finding of the last six hours is that **delaying KV compression preserves generated content on two different hybrid architectures**. The strongest remaining opportunity is to improve how the recurrent state is stored before and during compression.

The project has yet to establish that its own scoring method improves on a simple, well-chosen schedule, or that its own state quantizer improves long-output accuracy. These are the two problems the user explicitly wants solved.

## What changed in six hours

All experiment references below are under `experiments/E-0194/`.

| Question | Evidence from the latest window | What we learned |
|---|---|---|
| Does the KV score select better heads? | Step 396, r5165, 10:32. Fresh draws against ordinary layer order gave +1.25 points [−1.4, 3.9]. Step 397, r5169, gave +3.81 [1.0, 6.6] against shuffled heads. | The score beats random ordering. Its advantage over a practical simple order remains unproved. Almost all the gain against shuffling comes from finishing. |
| Does delaying individual KV cuts matter? | Qwen r5175, `read399_when.txt`, +2.68 [1.06, 4.25]. Falcon r5174, r5184–r5186, `read398c_all.txt`, +4.30 [3.49, 5.14]. | Yes. The gains on lines both methods wrote were +3.21 and +5.45 respectively. This is the clearest replicated content result. |
| Does the state-head score transfer? | Falcon r5197, 12:26, −0.92 [−1.78, −0.10] against GGA+PW’s published order. | The earlier improvement in fixed-text KL failed to translate into better answers. Retiring this score was justified. |
| Must state precision fall? | Step 400, r5213–r5216. Step 401, r5217–r5233, read at 15:12–15:13. | On Qwen’s main tasks, falling precision earns +10.0 [5.2, 14.8] over the best fixed width with gradual KV compression. Inside that rival’s length limit the difference is +0.56 [−4.3, 5.6]. On counters, the best fixed width comes within 0.14 points on Qwen and 0.06 on Falcon. |
| Where does Falcon lose content? | Step 402, r5236–r5239, 15:05. With no width reductions, exact state restores +3.13 [1.00, 5.66], exact KV +2.00 [0.42, 3.94], both +3.88 [1.57, 6.44]. | The initial state representation is a demonstrated cause. Its benefit on shared lines is +1.95 [0.54, 3.36]. The corresponding KV result remains uncertain. |

Step 401 establishes an important deployment benefit. Allowing state precision to fall releases memory for longer answers. Its result also explains why the user has repeatedly questioned the interpretation of the main benchmark. Correctness among completed answers barely changes.

The distinction matters because the user explicitly rejected earning allocation credit from inducing earlier endings alone (`process/goal_sources.md`, December 29, 15:1x–15:2x).

## What the previous direction established

The choice recorded in `last.md` was productive. It removed several explanations for the original result.

- **Matched state coding.** Steps 369–372, r4866 and r4928, established that Qwen’s counter advantage at .50 survives removal of the write correction, dither and read-shaped rounding. With exactly the rivals’ state code, the gain over their strongest arm was +3.32 [0.90, 5.81]. At .60 the advantage was unproved. The first-recall-error result at .50 was sensitive to one text.
- **Matched head selection.** Step 374, r4925, found that the project’s Falcon head order reduced KL to .835 [.772, .963] of GGA’s cost under stochastic rounding. The coupled answer pilot, r4985, gave only +0.5 [−5.0, 6.0]. Today’s counter result went against the proposed score.
- **Rounding across architectures.** Step 373, r4947, found that stochastic rounding worsened Qwen KL at every tested width under both write schedules. At four bits the ratio was 23.9 with every-write coding and 1.40 with coding once in nine writes. Falcon had previously given .348 and Nemotron 2.24 under the latter schedule.
- **Predicting the preferred rounding.** Step 380, r5073, correctly predicted nine of eleven decided Qwen and Nemotron cases. Always choosing nearest predicted all eleven. The decision to stop expanding that predictor was sound. The proposed exact-scale diagnostic and a complete comparison against the decay-based mask remain unresolved. Owed items 45, 48 and 53 were dropped at 03:04 when the predictor was retired.

The last result is particularly important for research speed. A model of quantization error can pass its own prediction threshold while offering less useful guidance than a constant decision. The comparison with the simple rule needs to be part of the initial test.

## The unresolved mechanism

Qwen’s results now present a useful contradiction.

With no width reductions, changing the write rule restores **3.50 points [1.77, 5.27]** of a **4.21-point** loss against the same engine without compression. It also restores 1.98 points on lines both arms wrote (`read399z.txt`, r5190).

Under actual falling widths, the same change gives the following results (`read399d.txt`, r5206–r5207).

| Outcome | Once in nine writes minus every write |
|---|---:|
| Counters .50, all lines | +1.76 |
| Counters .50, shared lines | +0.32 |
| Counters .60, all lines | +3.71 |
| Counters .60, shared lines | +0.86 |
| Main tasks pooled | −3.00 |
| 8K .50 main task | −7.25 |

The new write rule preserves the requested output structure longer, yet loses main-task accuracy through later endings. Keeping the existing rule on Qwen was the right decision.

The unanswered question is which operation produces each effect.

`code/kern180.py:53–57,111–112` updates and requantizes the pending vectors in FP8 at every token. `code/kern300.py:1–14` stores the original keys and gates, retains an FP8 value, and replays pending updates before folding them into the matrix. The comparison changes both the frequency of matrix rounding and the representation of recent writes.

The earlier Falcon investigation, r4440, found that exact pending writes retained 99.4% of the KL loss. That is persuasive evidence for Falcon’s matrix problem. Qwen has a different recurrence, including the removal of an existing state component at each update. Transferring the Falcon explanation to Qwen would be premature.

### The cheapest decisive experiment

Use Qwen’s existing 100 counter texts, the .50 limit of 10,881 tokens, the same prompts, seeds and 35-slot execution as r5190. Begin with the eight-bit state and four-bit KV, without width reductions.

Add a diagnostic implementation that replays the same stored updates as the once-in-nine implementation but introduces intermediate matrix quantization after each update. Keep the update inputs, value precision, scale fitting, final rounding and read timing matched. Compare the resulting state against a direct sequential reference before generating answers.

This creates two interpretable contrasts.

1. **Intermediate rounding versus one final rounding**, with the same replay inputs.
2. **The original every-write implementation versus replay with intermediate rounding**, measuring the remaining effect of the queue representation and update implementation.

Start on saved prefixes. Measure accumulated state error, error in the actual read direction, and how both change immediately before and after a width reduction. Then generate the additional counter arm, reusing r5190’s controls wherever parity holds. Report paired text-level intervals for all lines, shared lines and recall errors before the first program failure.

I would budget **1–3 GPU-hours including validation**, with engineering time the larger uncertainty. The existing r5190 run consumed 0.41 GPU-hours (`jobs.jsonl`). A diagnostic implementation may require extra scratch space. It earns no deployment claim until a packed version passes measured peak-memory and throughput checks.

- If intermediate matrix rounding accounts for at least 1.9 points with an interval above zero, pursue a state codec that reduces recurrent rounding damage while preserving recent writes. Test it under actual width changes before expanding the benchmark.
- If replay with intermediate rounding retains the improvement, prioritize the representation and repeated quantization of pending updates. This offers a way to preserve the every-write behavior that currently performs better on main tasks.
- If both effects matter, measure their interaction at the first material width change. If neither contrast resolves the difference, leave the mechanism open and spend the next experiments on independent answer validation.

This is a more promising route to a new state method than another uniform rounding variant. [LoReS](https://arxiv.org/abs/2611.01864) already combines state quantization, decay-dependent precision and stochastic rounding. The distinctive opportunity here is how the representation of pending updates interacts with repeated matrix encoding **while precision falls**.

## How this compares with continuing the current course

Both running steps deserve completion.

**Step 403, r5240–r5243**, is the correct immediate Falcon test. It freezes the allocation schedules while changing stochastic rounding. This repairs an attribution problem discovered by `partner/p196.md`, which found that all eight schedules changed in the earlier .534 KL comparison.

A positive result on the uncut state would establish that the published remedy recovers answers. Adoption should depend on its result in the actual gradual method and the fixed-state competitors as well. A gain confined to the uncut arm would make width transitions the next question.

**Step 404, r5244–r5251**, is the strongest remaining allocation comparison. It asks whether the project’s interleaving of state and KV reductions earns anything over exhausting the KV options first, with the same final reach. The alternatives begin at eight bits and at mean five-bit state precision.

The user explicitly permitted state-last allocation as a possible outcome on December 27. It was previously set aside as a hand-designed order (`log.md`, January 1, 03:04). The fixed-width results now make that comparison necessary.

Keep the frozen three-point decision threshold. A positive result based on more endings establishes an accuracy benefit at equal logical reach. It still leaves the general content mechanism unresolved. If a simpler schedule meets the retirement criterion, adopt it as the working baseline and stop optimizing the exchange rate.

The latest project log I found ends at 15:34, before either step has a recorded verdict.

### Strongest unmeasured alternative

The strongest alternative is **a score computed from the actual compressed state and KV history at a decision**, instead of prices derived from an uncompressed trajectory.

There is a theoretical reason to consider it. A head that has already accumulated substantial error can respond differently to its next precision reduction. Step 318b, r4095, found that state and KV damage approximately added for one real schedule, but this does not establish that the ranking of marginal cuts remains correct on every compressed prefix.

The cheapest observation is to fork saved prefixes at decisions where the joint schedule and step 404’s KV-first schedule disagree. Apply the two competing reductions from the same compressed state, equalize released bytes over the shortest feasible sequence of cuts, and compare subsequent read errors and forced continuation loss.

I would buy that observation only if step 404 shows a meaningful advantage for interleaving, or identifies a reproducible subset where the simple schedule fails. The current uncut-versus-gradual counter gaps of +1.02 on Qwen and +0.67 on Falcon offer little evidence of a large remaining allocation opportunity. They are estimates, not mathematical upper bounds.

## Why progress has been slower than the number of experiments suggests

Over the preceding three days, three lines of work have converged.

- **December 29–30.** The project established that premature compression can damage generated content, introduced counters to measure that damage, and found that less frequent state coding improved fixed-text fidelity. The main-task improvement failed to follow, as already seen in r3913.
- **December 30–31.** The search over state widths and pending-update slots improved some KL results. The actual counter experiment, r4072, gained only +0.05 points for joint slot and width search. KOR-Bench’s forced-answer test, r4053, also found no substantial loss when the reasoning text was supplied identically. Simply repeating that test would have little value.
- **December 31–January 1.** Corrected prompt processing, reconstructed published allocation rules, cross-hybrid experiments and increasingly strict controls separated the benefits of timing, reach, head selection and state storage.

The central weakness has been **choosing the next method before measuring how much of the observed loss its particular decision can recover**. The project has generated many plausible ideas. Too many have entered large comparisons because they explain fixed-text KL or improve a comparison containing several changes.

The best correction is to make every proposed score or codec pass three checks before expansion. Locate a substantial loss against a strong simple control, isolate the operation responsible, and demonstrate that the proposed decision improves the relevant generated outcome. Record separately the number of correct answers, the number completed and the correctness of shared content.

This directly implements `prompts/gap.md` and the user’s December 29 instruction:

> "기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지"

### Records and GPU time that could have accelerated this work

**Falcon’s counter task was available sooner than the project realized.** At 09:03, r5148 was corrected after inspecting generated text. The parser had rejected answers beginning with `Step 12.`. The original uncompressed result for 20 counters rose from 9.6% to 44.0%. Falcon had been excluded since December 31. The 60% admission threshold also exceeded Qwen’s own score. Before rejecting another architecture, inspect representative failures, measure formatting coverage and compare the threshold with the primary model. This would have brought the strongest cross-architecture content result forward.

**The baseline reconstruction was necessary, and its results should now become executable checks.** The repaired PM-KVQ allocator matched enumeration on 242 feasible budgets after normalization (r4819). Its feasibility on Falcon at .50 was already resolved in owed item 78 at 10:39, yet the same question was entered again as item 85 at 13:06. Link each baseline question to its model, budget, requested length and completed feasibility result before opening another investigation. The original [PM-KVQ paper](https://arxiv.org/pdf/2505.18610) makes sensitivity-based allocation a substantive part of the method. The remaining port differences and physical memory measurements still matter.

**GPU utilization has improved.** `gpu_use.txt` records 163.2 gs14 card-hours at 80% mean utilization and 23.9 Slurm card-hours at 94%, compared with 68% and 90% in the previous review. Estimated lost time was 32.3 and 1.5 card-hours over the latest 24 hours. These are sampling estimates, with 429 E-0194 runs unseen.

The most useful engineering action is already specified in owed item 83. `k399d.sh` lost an estimated 1.8 card-hours, with 292 seconds spent processing 100 counter prompts sequentially. Implement the batched prompt recurrence with byte-equivalence checks before a larger Qwen counter sweep. The earlier conversion optimization, r5069, already demonstrated that a shared implementation can improve throughput by 18.5%. The nonblocking upload experiment, r5001, gained only 1.6%.

There was also a planning opportunity. At 12:32, the counter result had already ruled out adopting the once-in-nine method under its frozen rule. Cards 2 and 3 remained free while the main results finished. The queue comparison identified at 12:06 still needed an implementation. Preparing its reference and parity test then would have shortened the next decision. The record does not establish that a ready experiment was left waiting.

## What should be established by the next review

The useful outcome is a defensible answer to three questions.

1. Does the joint allocation score improve on the simplest equal-reach schedule?
2. Does stochastic rounding restore Falcon’s generated content under actual falling widths?
3. Which part of Qwen’s write representation causes its recoverable content loss?

Together these determine where a genuinely better method can come from. The remaining acceptance conditions include measured peak memory, throughput, independently judged long-output tasks and evidence across hybrid families. The current ledger comparisons and diagnostic counters do not settle them.

```review
direction: {next: "Finish steps 403 and 404, then run owed 82 on Qwen to separate repeated matrix rounding from repeated compression of pending updates.", why: "Delayed KV cuts already preserve content across two hybrids. The largest demonstrated remaining content loss lies in the starting state representation, and the existing Qwen write-rule comparison changes two mechanisms together.", evidence: "E-0194 r5175 and r5186 give +2.68 and +4.30 points for delayed KV cuts. r5190 gives +3.50 [1.77, 5.27] for changing the whole write rule. r5206-r5207 give only +0.32 and +0.86 on shared counter lines and -3.0 pooled main accuracy. r5239 restores +3.13 [1.00, 5.66] with exact Falcon state. partner/p193.md, code/kern180.py:53-57 and code/kern300.py:1-14 identify the coupled changes.", test: "Add intermediate matrix quantization to the same replay representation used by the once-in-nine implementation. Validate on saved prefixes, then compare with r5190's two controls on the same 100 Qwen counter texts at 10,881 tokens. Measure shared correct lines and recall errors alongside all lines, then check the winning mechanism at width changes.", cost: "Estimated 1-3 GPU-hours plus implementation and parity checks. Reuse existing controls where verified. The running steps need no additional arms.", decide: "If intermediate rounding accounts for at least 1.9 points with a paired interval above zero, pursue matrix-error reduction. If replay retains the gain despite intermediate rounding, pursue pending-update representation. If both contribute, test their interaction at a width change. If unresolved, park the mechanism and validate the strongest simple schedule independently. Retain the joint price only if step 404 earns it."}
blockers: []
```