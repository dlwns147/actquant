## 1. What matters

Letter-case slips are worth fixing for HG7, but they are unlikely to explain the main MATH gap. They demonstrate that compression can induce **confident, directional mistakes**. That observation matters more than the particular mistake.

I would leave KV at 3 bits. Moving to 2 bits introduces another source of error before we understand what the existing one does.

## 2. The root question

**How does the direction and temporal structure of recurrent-state rounding error change the model’s decision to continue reasoning, conditional on what it has already written?**

The dependent variable should be the causal change in the probability of closing within the next \(H\) tokens, starting from an identical prefix. Call this \(V_H\). Report it separately for prefixes with and without a verified solution already present.

The distinction matters. A model that closes earlier everywhere could improve MATH and damage Zebra without becoming better at reasoning.

The existing closing probabilities are conditioned on actually closing. They cannot tell us whether DB7 suppresses closing at opportunities HX1017 takes, or whether DB7 stops producing those opportunities altogether.

## 3. Three competing explanations

| Mechanism | Distinguishing prediction |
|---|---|
| **Direct stopping bias** | On identical text, signed state error systematically changes the odds of `</think>`. Correcting those odds alone recovers most of the length gap. |
| **Changed reasoning trajectory** | Error changes which nonclosing tokens are chosen, steering generation toward verification or repetition. Even with identical closing probabilities at every shared prefix, the gap persists. |
| **Loss of decision confidence** | Perturbations flatten strongly preferred decisions, including closing. Both signs of the same error tend to impair decisive transitions. The effect depends primarily on the original margin. |

I favor a directional effect over generic confidence loss because of the broken-sign result and HX1017 outperforming exact. The evidence does not yet distinguish the first two explanations.

## 4. One study — separate the stopping decision from the continuation policy

Every next-token distribution factors exactly into

\[
h(x)=P(\texttt{</think>}\mid x),\qquad
r(y\mid x)=P(y\mid x,y\ne\texttt{</think>}).
\]

This gives us a causal intervention with no guessed vocabulary of rechecking words.

Take common prefixes from independent calibration problems, sampled at predetermined checkpoints, including unfinished runs. Replay HX1017 and DB7 together on each prefix. During free continuation, feed both rows the same sampled token, maintaining their own recurrent states. Keep KV precision, decoding settings and starting text fixed.

Generate the four combinations of closing probability and conditional continuation distribution from the two rows. Use paired random numbers. Measure \(V_H\), restricted mean remaining length, and premature closes. Start with \(H=1024\), batching short branches across many prefixes.

Within the same replay, inject each plan’s accumulated signed state error into the exact row with both signs. At shared prefixes, measure the odd and even components of the change in closing log-odds and nonclosing token margins.

- If outcomes follow the source of \(h\), stopping itself is the mediator.
- If they follow \(r\), the model is writing itself into longer reasoning.
- If sign reversal reverses the relevant effect, the error has a directional projection. If both signs flatten large margins similarly, confidence loss becomes credible.
- A large interaction means the stopping effect depends on the trajectory the error creates.

The study is uninformative if the original two policies fail to reproduce a gap within the sampled horizon, or if reversed errors produce grossly abnormal logits. Do not interpret either as a null mechanism.

## 5. From mechanism to widths

Derive the allocation objective **after** identifying the mediator.

For direct stopping bias, estimate each width’s signed contribution to closing log-odds at decision opportunities. For trajectory effects, weight changes in nonclosing token probabilities by how much those tokens change subsequent \(V_H\). Estimate these values from paired continuations.

Preserve joint contributions where rounding errors interact. Eight-head calibration may have worked because it retained precisely those interactions.

Before allocating anything, require the resulting model to predict the **sign and approximate magnitude** of held-out joint interventions on independent problems, including premature stopping. Failure there kills the rule early. Benchmark accuracy never selects widths.

## 6. Closest work

[Spend Bytes on Breadth](https://arxiv.org/abs/2610.05685) reports reasoning runs derailing into the length cap under KV compression and unreliable offline error prediction. [RATIO](https://arxiv.org/abs/2609.39801) studies quantization-induced overthinking and token-level correction. Both are relevant preprints. I know of no verified publication establishing this particular signed recurrent-state mechanism.

The central opportunity is to explain **whether compression changes the decision to stop or the reasoning that makes stopping likely**. Those require fundamentally different width rules.