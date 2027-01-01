# NONE

I cannot derive a new state code and joint allocation score that I would forecast to gain three natural-answer points over the strongest existing method at equal measured peak. The records leave that possibility open.

## 1. What property survives the evidence?

**The effect of repeated rounding on when reasoning ends** is the strongest candidate.

The falsifiable claim is that, at identical memory limits and cut times, the rounding rule that produces more completed reasoning traces before memory runs out will generally produce more correct answers, provided reasoning quality among completed traces remains comparable.

Step 399d supports this. Coding once in nine writes instead of every write loses 7.25 points at 8K, despite improving distribution fidelity. Among pairs where both finish, it gains just 0.68 [−0.3, 1.8] points across the tested settings.

This does not explain why the sign reverses at 4K, why Falcon benefits from stochastic rounding, or why counters improve under delayed rounding. Conditioning on completion also selects examples. The evidence identifies an outcome that matters, without identifying a local rounding property that controls it.

## 2. Where the derivation fails

For a rounding residual \(r_t\), define the propagated disturbance at a later read as

\[
z_{t,k}=(A_{t+k}\cdots A_{t+1})r_tq_{t+k}.
\]

A natural objective minimizes accumulated read disturbance. Step 410e directly challenges it. At four bits, correcting through the newest waiting write reduces relative accumulated state error from .093 to .068 and read error from .034 to .027, yet increases KL by 1.36–1.47 times.

Even predicting KL perfectly would leave the answer problem unresolved. Step 423 finds lower divergence on the model’s own generated text alongside substantially worse answers.

The quantity suggested by the completion hypothesis is instead

\[
C(a)=
\frac{\Pr(T>B\mid a)-\Pr(T>B\mid\text{keep})}
{\Delta\mathrm{bytes}(a)},
\]

where \(T\) is completion time, \(B\) is a common token limit, and \(a\) is a state or KV cut. This would put both cuts in the same units.

But the current state, incoming write, eight waiting writes and scales do not supply those counterfactual probabilities. Neither does the measured divergence of ending tokens, which is approximately zero throughout step 423. There is no demonstrated estimator implementable with zero extra bytes and a few operations per entry. Consequently I cannot specify a defensible new rounding operation at the cut.

## 3. Published overlap

[GGA+PW](https://arxiv.org/abs/2610.39931) already combines prediction-loss sensitivity with head allocation and delayed FP8 writes. [Preserving Updates in Low-Bit Recurrent State Quantization](https://arxiv.org/abs/2610.15709) already targets update direction. [Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/abs/2611.38968) already studies the shared budget.

Pricing successive cuts by their effect on completion would distinguish the proposal from these works. The missing estimator prevents claiming that contribution.

## 4. Numerical verdict

The closest measured interventions give the following forecasts for repeating them at .50.

| Intervention | Expected gain | Reported interval |
|---|---:|---:|
| Qwen 4K, once in nine | +1.75 points | [−4.8, 8.0] |
| Qwen 8K, once in nine | −7.25 points | [−11.8, −2.5] |
| Falcon, stochastic rounding | +1.98 counter points | [−0.10, 4.12] |

Falcon’s natural-answer gain remains unknown. The earlier write correction gives +2.25 [0.0, 4.5] pooled, while the later combined state code gives +0.44 [−2.31, 3.12].

**One change that would reopen the problem:** permit correctness-labelled calibration on separate examples. Estimate the marginal loss of completed correct answers per byte saved from paired continuations, then compile the resulting decisions into the existing allocation schedule. This preserves the deployed storage format and width menu. It would require independent validation.

The first check costs zero GPU-hours. Cross-validate the ranking on saved paired generations, holding out entire items and tasks. Step 415 already warns that selection using three draws failed on the fourth.

```text
PROPERTY  Completion timing is implicated. Its rounding cause is unknown.
RULE      NONE meeting the three-point forecast.
PRICE     Completion risk per byte lacks a validated estimator.
FORECAST  Qwen +1.75 / −7.25. Falcon +1.98 on counters only.
KILL      No held-out three-point gain with paired interval above zero.
          No build or GPU run recommended.
```