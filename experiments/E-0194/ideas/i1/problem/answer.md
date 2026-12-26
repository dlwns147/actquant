```text
## Problem

Does losing old recurrent information actually improve reasoning when the KV cache still preserves the evidence needed to reconstruct it? If so, the optimal choice of which memory to shrink depends on what the other memory retains.

## Who would decide differently, and how

Developers serving Qwen3.5 under a fixed memory limit would sometimes lower state precision before KV precision, even when they could afford to preserve the state. The decision would depend on whether the remaining KV cache can recover discarded information.

## Why it is open (closest work and what it leaves)

E-0192 found that isolating the loss of old state content improved accuracy by 13.1 percentage points over exact recurrence on 160 maths problems. This is an experimental intervention, not yet an achievable allocation gain.

[Forget Faster, Think Shorter](https://arxiv.org/abs/2611.40077) reports that doubling recurrent decay shortens reasoning without detectable accuracy loss. It makes uniform faster forgetting a serious competing explanation.

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/abs/2611.38968) concludes that the memories can be allocated nearly independently from weak interactions in prediction loss. Neither study establishes whether preserving KV changes the accuracy benefit of forgetting.

## First measurement (a first sign within 2 GPU-h, or the charter's smaller cap; then what a deciding test needs) and what each outcome means

On 64 independent calibration problems whose original answers approach 8K or 16K tokens, branch identical live prefixes at the first binding memory limit. Cross the E-0192 isolated forgetting intervention with preserved versus aggressively compressed KV. Include uniform doubled decay as a diagnostic control. Measure naturally correct answers, separately recording lost constraints, wrong solutions and unfinished answers.

Estimate the paired difference in forgetting benefit across KV conditions. A reversal supports joint search. An unchanged benefit supports independent state optimization. Uniform decay matching the intervention removes the case for specialized forgetting.

Then replace ideal interventions with affordable width changes starting at KV4 and state8+PW. Freeze choices on calibration and judge fresh MATH and ZebraLogic at equal packed peak bytes against tuned prefix-preserving static plans, [PM-KVQ](https://arxiv.org/abs/2505.18610), [BreadthKV](https://arxiv.org/abs/2610.05685) and fixed-state progressive KV. Stop tuning after the same preregistered calibration budget.

## What ends it

Retire the joint mechanism if replication fails, or if paired intervals exclude a three-point achievable advantage over the strongest control.

## Best candidate from the other way in

Serving developers choose cache precision expecting more concurrent requests. [vLLM issue 55196](https://github.com/vllm-project/vllm/issues/55196) reports FP8 capacity gains of 1.00× at short context and 1.84× at 32K because recurrent pages constrain allocation. Replay actual generation lengths through shared and separate page pools, computing the maximum additional live requests from joint shrinking. Separate pools eliminating the deficit would settle this as engineering. Its research case is weaker until that control fails.
```