## A. Cause

My bet is that 8-bit W0 preserves obsolete reasoning commitments. A thought writes a direction into several slow heads. Reading it makes the model write related thoughts, refreshing that direction. The model keeps reconsidering an issue it has already settled. Small losses on repeated writes weaken this feedback. The resulting text takes a different path, eventually permitting closure.

The evidence identifies a beneficial intervention, not its physical cause. At 3 bits, the extra retention factor over 115 writes is \(0.9993^{115}=0.923\). At 2 bits it is \(0.953^{115}=0.004\). That explains why 2 bits could destroy useful puzzle memory. The large 4-bit benefit makes me suspicious of attributing everything to mean attenuation.

Here are competing predictions. “Early” means 3 bits only through token 2,048. “Late” means starting there.

| Cause | 6 bits throughout | Late | Early |
|---|---|---|---|
| Accumulated loss \(a\) | Little gain if \(a_6\) is tiny | Gradual rescue over head lifetimes | Gain persists through changed text, physical effect fades |
| Rounding noise breaks repeated thoughts | Gain follows noise projected onto those thoughts | Immediate chance of escape | Escaped paths stay escaped |
| Scale refitting selectively erases old directions | Gain follows scale movement and clipping | Strongest on large scale changes | Depends on early scale changes |
| First conversion shock | Small | Large immediate benefit from converting populated states | Little benefit from converting empty states |
| Residual errors in corrected \(b,c\) | Follows measured residuals | Follows erase/write activity | Persists where altered writes survive |

Measure these components separately on identical writes, including the FP8 delay. Scale refitting can cause both attenuation and noise. Check conditional residuals even when average corrections are exact.

## B. Score

Measure how a write changes the probability of generating a **trajectory that finishes within budget**.

Sample unrestricted continuations from the current plan on unlabeled maths and puzzle prompts. Let \(F_i\) indicate a complete answer by the deadline. Replay each sampled continuation. For head \(h\), width \(w\), interval \(I\), run a shadow state with that intervention and identical incoming model signals. Let \(\Delta r_{iht}\) be its change in head output, including subsequent recovery.

My score in predicted percentage points is

\[
G_{hwI}=\frac{100}{N}\sum_i(F_i-\bar F_{-i})
\sum_t \nabla_{r_{iht}}\log p(y_{it}\mid y_{i,<t})
\cdot\Delta r_{iht}.
\]

Use independent same-prompt replicates for the baseline. Differentiate with recurrent propagation inside the shadowed head counted only once, by injecting its output difference as an external perturbation.

This is the likelihood derivative for interpolating the head output toward its shadow. Every generated word gets credit for eventual completion. Closure hazard misses that route. KL discards its sign.

My prediction is positive aggregate early W0 credit, negligible fast-head credit and negative credit for disrupting useful heads. These are falsifiable predictions. The supplied results cannot establish individual scores.

For 768 heads, one shared generation batch, one reverse replay and one vectorized shadow recurrence per candidate width and interval suffice. No 768 separate generations. Report paired uncertainty. Large simultaneous changes require rescoring because the derivative is local. Completion alone cannot detect confidently finished wrong answers.

## C. Search

For each head and KV block, enumerate width histories over successive token intervals. Score entire histories, retaining conversion effects. Choose one history per unit maximizing summed credit subject to actual packed bytes including scales and buffers at every interval. Solve as a multiple-choice integer program. Positive credit permits immediate cuts with slack. Generate under the winning plan, rescore and retain improvements on independent prompts.

## D. Prior work

[Forget Faster, Think Shorter](https://arxiv.org/abs/2611.40077) already supplies the forgetting explanation. [DAMP](https://arxiv.org/abs/2608.27513) connects decay to precision allocation. Our proposed contribution is signed trajectory credit for actual codec histories and joint scheduling under growing memory pressure. If \(a\) explains everything, the mechanism is forgetting again.

## E. First test

Spend approximately 2.8 GPU-hours at the quoted rate on seven paired plans with XN’s other cuts fixed. Test XN, XG, 6-bit, late, early, and early 3-bit on matched fast-cheap and slow-expensive groups.

I forecast gains over XN of roughly 15, 2, 6, 10, 0 and −4 completion points respectively. Freeze score predictions before evaluating plans. Reject my early-feedback account if early gains under 3 points while late gains over 10. Reject the proposed ranking if either control beats W0 by 5 points with paired uncertainty excluding zero.