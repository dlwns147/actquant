## Joint decision

**None of the proposed experiments yet justifies a run.** The next work should be designing a better method within contributions 1 and 2. Neither contribution is closed.

### What I accept and withdraw

I accept Claude’s distinction between preserving content and finishing an answer. Once-in-nine coding loses 7.25 answer points at 8K, yet gains 0.68 [−0.3, 1.8] among pairs that both finish and 3.5 lines on counters. The evidence supports keeping D as a content diagnostic. It does not establish that D correctly prices individual allocation decisions. Conditioning on both finishing also selects a subset of generations.

I withdraw my recommendation to run the eight-arm crossover first. The two missing schedules cost only 2–4 GPU-hours plus an engine change. My 22-hour proposal was unnecessarily large. The more important objection is what a successful experiment would buy.

I reject Claude’s three-point ceiling. At identical memory limits and cut times, the method beats quadrupled KV prices by 4.5 [1.4, 7.6] and permuted KV heads by 3.8 [1.0, 6.6]. The proposed count already exists and meets Claude’s own condition for keeping the question open. A fixed memory limit does not fix when reasoning ends.

### Why skip the crossover

Every-write followed by once-in-nine is forecast to lose 5.6 [−9.7, −1.5] points at 8K. The reverse switch has no demonstrated advantage over every-write throughout. Before the cut, the difference is −0.1 [−1.4, 1.1], with almost 98% still generating. That leaves early effects on subsequent reasoning unresolved.

Finding that early coding matters would identify a period of influence. Finding that late coding matters would do the same. Neither finding supplies a rule predicted to beat both existing schedules. The counter gain makes the reverse switch plausible, but transferring that gain to natural answers is precisely the unsupported assumption.

### What to tell the user and pursue

The combined method leads the published five-bit comparison by 5.53 [1.72, 9.52] points at equal measured peak. The independent contribution of the score remains unproved. So does a general benefit from changing when long answers finish. We cannot claim that three points are impossible or that the objective is the established cause.

I would turn to **preserving useful recurrent updates as precision falls**. For contribution 2, derive a packed rounding rule that reduces the loss of small updates without additional persistent storage. For contribution 1, derive the marginal cost of a state-width reduction from the resulting accumulated update error per byte saved, alongside KV costs. Require a concrete prediction of where this changes decisions favorably against the strongest existing method before commissioning another run. Accuracy judges the method and never supplies its score.

```text
STEP
None of the proposed runs. Develop the update-preserving rule first.

METHOD IF IT PASSES
Use the derived rounding rule and its marginal cost in dynamic allocation.

BAR
At least +3 natural-answer points over the strongest existing
alternative at equal peak, with a paired 95% interval above zero.
Credit endings only if replicated across long-output tasks,
reporting content, completion and throughput trade-offs.

COST
0 GPU-hours now. Price the implementation once the rule exists.

WITHDRAWN
My crossover-first recommendation and 22-hour budget.
Reject the claimed universal three-point ceiling.
```