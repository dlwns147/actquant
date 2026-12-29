**A. Fact 2 is right about capacity, but weaker about accuracy.**

The all-2-bit endpoint is invariant. The probability of reaching it is not. Changing the order can change the generated text, including its length. The .80 trajectory is one counterfactual, not an upper bound on completion under compression. Fact 3 shows how large the distinction can be, although forgetting is excluded.

The cheapest check uses existing paired runs. At the common cutoff, count separately the items rescued and lost by .80 relative to X. Compare their completion lengths and report the paired confidence interval. A net gain of two points could hide twenty points of turnover. Small turnover would make the argument against further work on ordering much stronger.

**B. The immediate cause is running out of tokens before finishing.**

At .50 the binding constraint is physical memory. At .60 and above it is the permitted generation length. The 97% accuracy among completed texts leaves little evidence that incorrect final decisions are the main problem.

Fact 4 establishes a persistent source of logit distortion. It does not establish that this distortion prolongs reasoning. In particular, the negative N16 differences in fact 2 caution against assuming that cleaner logits produce shorter answers.

The specifically joint problem is that growing KV storage can force a temporary reduction in recurrent precision whose effects survive restoration. But in a single monotonically growing text there is ordinarily no restoration. The strongest new finding therefore concerns a situation the current experiment barely exercises.

**C. I would change one thing and move to a shared memory pool.**

I would stop searching for another single-text allocation contribution under these constraints. The observed room from reproducing cleaner trajectories averages only 0.5 points at .50 and 0.4 at .60 across the three classes. Larger gains would require a demonstrated mechanism for shortening generations. We do not have one within the allowed methods.

In a shared pool, completion of one text releases memory to others. Now temporary compression and restoration occur naturally. The question becomes which storage should absorb a temporary shortage when restoring its bit width cannot restore its contents.

I would investigate pricing a compression episode by the damage remaining **after memory returns**. Measure each unit’s response to a finite low-precision interval followed by restoration, using the same label-free log-probability criterion as X. Integrate damage during the interval and its measured recovery tail. Average over shortage durations observed in the serving workload. Charge KV for the continued use of previously rounded entries and state for propagated rounding errors. Compare against ordinary X under the identical pool schedule.

The nearest relevant work in the supplied evidence is PM-KVQ. The proposed distinction is the cost of irreversible errors across reversible memory allocations. Fact 4 establishes the state side. The corresponding KV pulse experiment is still needed.

For scale, moving X from .50 to .60 buys 11.0, 8.3 and 3.0 points. Those are empirical benchmarks for the value of obtaining another ten percentage points of memory while needed. They are neither guaranteed pooling gains nor estimates of the recovery pricing advantage alone.

**D. First test**

Replay existing .80 completion traces in synchronized batches of eight at a total .50 budget. Release each completed text immediately. Give survivors access to every released byte. Use the exact all-2-bit storage curve to determine feasibility, removing one unfinished text when necessary. For an optimistic bound, remove the text with the longest remaining generation, using hindsight only for evaluation. Compare with independent .50 cutoffs on the same traces.

This needs no GPU inference. **Kill the shared-pool direction for this workload if even the optimistic replay gains less than five percentage points in completion.** If it passes, test whether recovery pricing adds anything beyond ordinary pooled X.