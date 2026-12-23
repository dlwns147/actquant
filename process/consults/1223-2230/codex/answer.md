## 1. What the table establishes

**The strongest lead is a failure to convert apparent completion into actual termination.** HX1017 and W5S produce statements at similar rates, but HX1017 has 4.35 times the adjusted exit odds. The difference persists from identical W5S prefixes. The synthetic laws reproduce much of this separation, implicating write dynamics.

There are important qualifications.

- **Survivors.** Later statements belong to runs that failed to exit earlier. The populations change differently under each plan. The rise is suggestive, especially despite depletion of easy finishers, but does not establish within-run accumulation.
- **Difficulty.** Item stratification controls prompt identity, leaving trajectory difficulty, elapsed tokens and solution quality uncontrolled.
- **Regex.** A proposed answer, a repeated correct answer and an assertion subsequently retracted may count identically.
- **Window.** Crediting only the last statement makes another statement a competing event. Local clustering and right censoring can change the statistic independently of termination propensity.

**Potential overturning check.** Reanalyse existing texts using token-level exit hazards, with elapsed-token bins, item effects, time since statement and cumulative repetitions of the *same normalized answer*. Cluster uncertainty by prompt. Include exits without statements. If the plan difference disappears after matching genuine confirmations and timing, abandon the conversion interpretation.

## 2. Mechanism

My leading hypothesis is a leaky evidence accumulator, potentially distributed across heads. At confirmation \(j\),

\[
z_j=R_jz_{j-1}+G_ju_j+\epsilon_j,\qquad
\operatorname{logit}h_j=d(x_j)+\lambda z_j.
\]

Here \(u_j\) measures corroboration, \(R_j\) retention across the intervening tokens, and \(G_j\) effective write gain. For constant positive evidence,

\[
E[z_j]=Gu(1-R^j)/(1-R).
\]

Quantization can reduce \(G\), erase small coherent increments, or reduce retention through repeated old-state attenuation. Slower decay can conversely increase retention. **The signs of the three write coefficients alone cannot predict the result.**

The 500–1,000-token forgetting result argues against a passive counter spanning the entire run. Progress would need continual refresh, a protected direction, or reconstruction from attention.

A serious rival is that full-attention KV and text carry progress. DeltaNet quantization instead disrupts the transient computation that recognizes sufficient evidence and enters the closing sequence.

## 3. Most decisive GPU experiment

**Cross confirmation history with recurrent-state transplantation.**

Construct paired forced prefixes containing several consistent confirmations versus length-matched neutral derivations, followed by an identical final confirmation. Match answer, position and recent wording. Replay under HX1017 and W5S.

At the final confirmation boundary, independently cross donor DeltaNet states and recipient attention caches. Continue all branches under identical exact recurrent updates. Measure immediate closing-sequence log-likelihood on common forced continuations and free exit probability over 1,024 tokens. Include unchanged combinations and several common-suffix lengths.

- **Recurrent carrier:** The extra-confirmation benefit transfers with recurrent state, more strongly from HX1017. A sufficiently powered null transfer with a preserved cache effect kills this account.
- **Attention carrier:** The benefit follows the cache. Reciprocal transfer with recurrent state at fixed cache kills the pure attention account.

A plan effect without a confirmation-history interaction implicates generic closing competence. Mixed effects indicate distributed storage. Check transplantation artifacts against intact branches.

Earlier replay averaged mostly ordinary tokens, sampled few late confirmations, and suppressed feedback. Higher marginal `</think>` odds can coexist with lower probability of reaching the contexts where termination becomes likely.

## 4. Benchmark-free allocation

Measure **retained confirmation response per byte** on synthetic matched passages. For each head and width, quantize only that head and measure loss relative to exact in the confirmation-minus-neutral closing log-odds contrast across repetition counts and delays of 64–1,024 tokens. Allocate bits by marginal recovery per byte, then rescore joint plans for interactions. Validate the ranking prospectively.

## 5. Closest prior work

- [Towards a Progress Bar for Reasoning](https://arxiv.org/abs/2506.23274) decodes reasoning progress from hidden representations.
- [Answer Convergence as a Signal for Early Stopping](https://arxiv.org/abs/2506.02536) connects answer consistency, internal activations and stopping.
- [ES-CoT](https://arxiv.org/abs/2509.14004) uses consecutive agreement of intermediate answers.
- [Weiss et al.](https://arxiv.org/abs/1805.04908) demonstrate learned counting in finite-precision recurrent networks.

None establishes a causal endogenous confirmation counter in DeltaNet. That is the specific hypothesis worth testing.