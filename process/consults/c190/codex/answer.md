**No. Gradient and KL are not the end of the scoring problem. What is running out is evidence that a better score will earn enough answers under the present constraints.**

### What is actually closed

At .60, removing every cut gains −1.17 [−4.08, 1.75] points. At .50, even perfect selection among four saved orders gains only 0.75 [0.12, 1.50] points on completed texts. Both upper bounds fall below 3.

Neither experiment bounds every possible head order. The 12-point loss from shuffling proves that head identity matters. Step 235 proves that gradient prices can miss consequential differences. KL captured those differences well, but its failure across write rules shows that distributional fidelity and useful computation can diverge.

The remaining question is whether the present order sacrifices a specific computational function that another feasible order could preserve.

### One score — loss of selective retrieval per byte

Take unlabelled texts containing repeated field names, counter identifiers or variable names. At a later occurrence of an identifier, independently perturb the value previously associated with it and the value associated with another identifier. Use equal-sized substitutions drawn from the same text.

For head \(h\) at width \(b\), measure

\[
R_h(b)=\mathbb E\left[
\frac{d_{\rm own}-d_{\rm other}}
{d_{\rm own}+d_{\rm other}+\epsilon}
\right].
\]

Here \(d_{\rm own}\) and \(d_{\rm other}\) are the Euclidean changes in the head’s read vector under the respective interventions, relative to its unperturbed read at **the same width**. Average over repeated identifiers and texts. \(\epsilon\) prevents division by zero. Replay the actual coding and write history.

For each legal next cut \(b\to b'\), charge

\[
S=\frac{R_h(b)-R_h(b')}{B_h(b)-B_h(b')}.
\]

\(B\) is occupied bytes at the current length. For state heads measure the recurrent read. For K or V, change only that component and average over its associated query heads. Cut the smallest score first.

The hypothesis is that compression destroys the ability to distinguish which stored value belongs to which identifier. A head producing large, indiscriminate changes in punctuation logits could receive a high KL or gradient price and a low retrieval price. A quiet head that starts retrieving the wrong counter could receive the reverse. Ordinary output sensitivity does not identify that causal distinction.

### Nearest published score

[Wu et al., Retrieval Head Mechanistically Explains Long-Context Factuality](https://arxiv.org/html/2404.15574v1) measure how often maximum attention points to a matching token in the supplied needle. Their score lacks a recurrent-state counterpart, a distractor intervention and a marginal price for successive precision cuts.

### Cheapest way to kill it

First use the saved step 399c counter traces. Count mutually written lines lost through fresh recall slips and their propagated errors that keeping KV at four bits repairs. Give the proposed mechanism every such recovery and charge no regressions. Stop if its paired 95% upper bound is below 1.9 lines per hundred.

The measured KV restoration gains 2.01 [0.57, 3.41] lines overall, but only 1.50 [0.31, 2.71] on mutually written lines. Even recovering 95% of the overall gain would barely pass. The measured reduction of 0.59 fresh slips per hundred would require over 3.2 recovered lines per prevented slip.

**There is a genuine research hypothesis left. There is currently no defensible forecast above the contribution threshold.**