**Apply 1.5 as a separate experimental condition now. Keep zero as the historical baseline.** I would not commit to a bit allocation before testing this. The [model card](https://huggingface.co/Qwen/Qwen3.5-4B) makes 1.5 a legitimate deployment setting, and your short cap makes stopping unusually consequential.

### 1. Mechanics

At temperature 1, the odds of `</think>` against each previously generated token increase by a factor of 4.48 before sampling filters. Against unseen tokens they are unchanged. Top-k and top-p can make the effect much larger by admitting a previously excluded closing token.

This matters even with zero loops. Late in reasoning, much of the probability mass may belong to familiar tokens. The penalty gives closing a relative advantage without repairing recurrent memory.

It also penalises legitimate reuse of digits, operators, names and formatting tokens, including when writing the final answer. It can shorten useful verification or encourage novel mistakes.

I expect the plans that currently struggle to close to gain more, potentially erasing HX1017’s advantage. That prediction needs testing.

### 2. Cheapest decisive experiment

First, replay saved late prefixes across FP, HX1017 and DB7. Apply both penalties to identical logits. Measure closing probability before and after sampling filters, including how often closing enters the candidate set. This isolates the immediate mechanical effect cheaply.

Then run a paired 3 × 2 experiment.

- Use W4 with FP state, HX1017 and DB7, each at penalties 0 and 1.5.
- Use the same 200 development prompts and seeds. Reuse matching zero runs. That costs 600 new generations.
- Freeze everything else, including the cap. Score correctness, unfinished fraction, length and final-answer formatting failures.

Freeze the primary comparison as the change in HX1017’s accuracy advantage over DB7. Compute paired 95% bootstrap intervals by prompt. Treat five percentage points as practically material.

If the advantage changes materially with an interval excluding zero, optimise allocation separately by sampler. If the interval lies entirely within ±5 points, retain the allocation. Otherwise expand the sample before declaring robustness.

Confirm the winning configurations on representative MATH and ZebraLogic items. Adopt 1.5 for future deployment experiments only if it improves overall accuracy with a paired interval excluding zero and neither task loses materially. Preserve the historical series and report both settings for external comparisons.

### 3. Interpretation and traps

If closing equalises, the head mechanism still stands. Its practical importance depends on decoding. If the gap survives, the allocation result is stronger. If completion improves while accuracy falls, retain zero.

Development prompts have radically different truncation rates from benchmarks. Late-prefix replay misses earlier trajectory changes. The W16 sample is selection-biased. Verify that the inference engine actually applies the penalty throughout thinking and final generation.

**The decisive metric is correct answers per fixed memory budget. Finishing is a diagnostic.**