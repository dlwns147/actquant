## My bet

H protects a recurrent representation of **whether the current line of reasoning has earned advancement**. D repeatedly corrupts that representation, increasing the probability of reopening a question whose answer is already available. A small, stationary distortion of this transition probability can produce a large difference in completion times without growing logit errors or worse first-answer times.

This explains why average forced KL is a poor price for state precision. The relevant quantity is the effect of a write error on *future reasoning transitions*, weighted by their consequences.

## What the mixer established

The direct hazard channel is small under these generation conditions. It does **not** establish that H and D differ primarily in their choice of discourse markers. Three readings remain open.

- **Lexical trigger.** Writing “Wait” itself recruits a reconsideration trajectory. The model largely follows its own sampled cue.
- **Latent decision.** D has already shifted toward reconsideration. “Wait” is one of many interchangeable manifestations. Removing it produces a paraphrase.
- **Diffuse degradation.** D writes slightly less coherent intermediate arguments, creating legitimate reasons to reconsider. High-entropy transitions expose the damage particularly clearly.

The last two make “Wait” a symptom. Even the same-prefix preference cannot distinguish them. Entropy alone also does not explain the consistent *direction* of the preference.

## The single next experiment

**Reciprocally transplant only the probability mass of reconsideration cues during free generation.**

Freeze a small, semantically defined cue set \(C\) before running, including tokenizer variants of reopening expressions. Exclude ambiguous advancement or contrast markers. Use fresh prompts or held-out prompt clusters.

At every shared prefix, hold \(h\) fixed to H. Define \(m_i=r_i(C)\). Sample from

\[
r_{ij}=m_i r_j(\cdot\mid C)+(1-m_i)r_j(\cdot\mid\bar C).
\]

Run the two crossed arms alongside the existing diagonal conditions, with matched prompts and seeds. This exchanges one scalar per step while preserving the recipient’s relative preferences within both branches.

Primary endpoint is closure by 16,384. Estimate the factorial cue-mass effect and remaining conditional-distribution effect, with prompt-cluster bootstrap intervals. Also measure paraphrased reconsideration, repeated arguments, and time from first correct answer to closure where answers are available. Verify that realized cue frequencies actually move.

Use an equally frequent, similarly entropy- and logit-discrepancy-matched neutral token set as a negative control. Prioritize the reciprocal crosses and same-plan validation within the GPU budget.

**Preregister the interpretation** against the roughly 11-point fixed-H gap.

- Reciprocal transfer of most of the gap, with little neutral transfer, kills the claim that cues are merely passive readouts.
- Substantial cue-frequency transfer with an upper confidence bound below one-third of the closure gap kills cue mass as the dominant mediator. Paraphrased reopening would favor the latent-decision account.
- Comparable neutral transfer favors broader sampling sensitivity. Strong asymmetry indicates context-dependent amplification. Wide intervals leave the question open.

## Getting back to widths

On saved identical prefixes, run D with an FP32 shadow for layers 11/12/14 jointly, using 19/20/22 as a control. Measure rescue of the **signed cue log-odds difference**, conditional residual KL, and subsequent reopening propensity. Separate accumulated state error from current-write error by resetting to the shadow and varying the replay horizon.

If cue transplantation succeeds, price heads by how much their write errors move that causal scalar over time. If it fails, abandon that scalar as the pricing target.

The KV interaction is a real constraint. I predict weaker KV increases dependence on recurrent progress tracking on Zebra, while on MATH it introduces earlier substantive errors that reduce the opportunity for post-answer rescue. Check first-answer incidence and conditional post-answer delay separately. Failure of that decomposition weakens my account.

I would **not** spend the remaining budget ranking layers by KL, sweeping cue penalties, or inferring a slow-head mechanism from the prior alone. The missing evidence is whether the conspicuous logit difference actually carries the behavioral effect.