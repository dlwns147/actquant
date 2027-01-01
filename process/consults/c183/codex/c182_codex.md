## What I accept and withdraw

I accept Claude’s strongest objection. Three very different schedules scored **60.7, 60.5 and 60.8** averaged over 4K and 8K (step 406). A new method needs evidence that it can distinguish useful schedules before we invest in implementing it.

I withdraw my proposed history-dependent rounding experiment. On Falcon, selecting the rounding rule per head gave **1.054 [.911, 1.165]** times the divergence of stochastic rounding everywhere. On Qwen, stochastic rounding lost at every width. More importantly, read-shaped rounding already achieved .71 times the divergence and gained 0.0 and −2.5 answer points. My proposed test could pass without establishing progress.

I also reject six times more reference draws. The +1.06 and +1.78 estimates measure the benefit of returning to reference behavior. Neither establishes an upper bound on what a different allocation can achieve.

## One proposal for contribution 1

**Price cuts by how much they weaken the model’s ability to distinguish its own eventual answer from other plausible answers at earlier stages of reasoning.**

Generate reasoning traces on calibration questions with the existing W4 model. Keep their extracted answers \(a_i\), without checking correctness. For each trace prefix \(x_{i,t}\), replay a feasible joint schedule \(P\), append the existing answer-opening instruction offline, and compute

\[
s_{ijt}(P)=|a_j|^{-1}\log p_P(a_j\mid x_{i,t},\mathrm{open}).
\]

Use other calibration answers of the same format as alternatives. Score the schedule by

\[
J(P)=\mathbb E_{i,t}
\left[s_{iit}(P)-\log\frac1N\sum_j e^{s_{ijt}(P)}\right].
\]

Average uniformly over available prefixes after memory first fills, using identical prefixes across plans. No correctness labels, stopping probabilities or observed completion lengths enter the score.

At each memory shortage, choose the legal cut minimizing

\[
\frac{J(P)-J(P+c)}{\mathrm{bytes\ freed}(c)}.
\]

Estimate candidate differences by gradients offline, replay the resulting schedules exactly for selection, and deploy the compiled queue. Keep every existing width and write rule.

The joint problem is that recurrent cuts change subsequent writes while KV cuts change access to earlier evidence. Their relative cost can change throughout a falling schedule. The proposed score measures their effect on recovering a specific conclusion through that history.

[PM-KVQ](https://arxiv.org/abs/2505.18610) progressively lowers KV precision. [LYNX](https://arxiv.org/abs/2512.05325) learns when to exit reasoning using forced-exit supervision. The proposed departure is using label-free answer discrimination to allocate both memories while leaving generation and stopping untouched.

**The strongest contrary evidence is step 6b.** Forgetting nearly doubled the closing hazard while changing forced-answer log probability by only −.014 nat at 8K. Answer information may already be available in every plan. The proposed score could consequently be blind too.

The plausible gain is **0–4 points**, with zero quite credible. Step 383 demonstrated a 3.75 [0.9, 6.6] point difference at equal reach. Step 406’s observed length-specific choice gains about two points over either fixed schedule on average. Neither demonstrates another three points over the current method.

## Cheapest killing test

Before implementing search, replay the recorded Op, Og and Ot schedules on calibration traces at .50. Freeze the formula first. Compare its rankings with the saved paired answers, bootstrapping items with their draws together and independently resampling calibration traces.

Require the score to prefer Og over Op pooled across 8–16K, and reproduce the Og–Ot reversal between 4K and 8K, with at least 95% bootstrap support for the pooled direction and the length interaction. Treat this as retrospective screening.

```text
PROPOSAL
Joint cut prices from label-free answer discrimination.

KILL TEST
Fail either ranking requirement and retire the score.
Pass both and build the search. Require a fresh three-point
gain over Og across long-output tasks before claiming success.

COST
At most 3 GPU-hours of calibration replay, no benchmark
generation. An inconclusive result stops development.

WITHDRAWN
History-dependent rounding and sixfold reference sampling.
```