## 1. Root cause

**Hypothesis:** Quantization weakens recurrent reinforcement of already-generated reasoning in fast heads, benefiting both tasks, while weakening persistent hypotheses in slow heads releases maths from unsuccessful approaches but erases valid puzzle deductions.

\[
\Delta U_{hb}\simeq \sum_{k\ge1}
(r_h^k-r_{hb}^k)
\big[R_h(k)-F_h(k)\big]-N_{hb}
\]

Here \(r\) is measured retention, \(R\) the cost of reinforcing redundant reasoning, \(F\) the value of retaining useful facts, and \(N\) noise damage. Fast heads have \(R>F\) locally. Slow puzzle heads have \(F\gg R\).

**Refutation:** Paired free continuations show fast cuts improve accuracy without reducing repeated deductions per generated token, or slow puzzle cuts leave previously established fact recall intact.

## 2. Method — learn the value of advancing a cut

The missing quantity is **the signed return from making an irreversible cut earlier**. Advancing a state cut changes reasoning immediately and buys time before another cut becomes necessary. Advancing a KV cut releases progressively more bytes.

On calibration items, generate paired free continuations with identical sampling randomness, advancing or delaying cuts relative to X. Score verified correctness by the common physical length limit.

For each adjacent width transition \(e\), measure features \(z_e\) by replay:

- Change in log-odds of repeating a previously expressed deduction versus making a new one.
- Change in log-odds of the correct versus competing previously deduced facts, using calibration annotations.
- X's squared sensitivity.

Use identical measurements for K and V. Measure each at the actual target width with PW unchanged.

For schedule \(s\), let \(t_e(s)\) be its cut time and \(H\) the physical limit. Fit separately by task:

\[
\Phi(s)=\sum_e z_e\otimes
(1-t_e/H,(1-t_e/H)^2),
\]
\[
\hat\theta=\arg\min_\theta\sum_i
[\Delta\mathrm{Correct}_i-\theta^\top\Delta\Phi_i]^2+
\lambda\|\theta\|^2.
\]

Choose \(\lambda\) by item-held-out validation. Perturb feature-ranked halves for statistical power. Deployment decisions remain individual.

Compile one chronological queue by maximizing \(\hat\theta^\top\Phi(s)\) subject to ordered transitions and, at every allocation step,

\[
\sum_{e:t_e\le t}\Delta B_e(t)\ge B_{\rm initial}(t)-M.
\]

Use integer optimization offline. State savings are constant, KV savings grow with cache length. Beneficial cuts can occur immediately. No added forgetting or fitted decision threshold.

## 3. Novelty

[DAMP](https://arxiv.org/abs/2608.27513) prices decay, [Shapley MPQ](https://arxiv.org/abs/2508.03002) attributes static precision contributions, and [joint KV/state quantization](https://arxiv.org/abs/2611.38968) evaluates fixed configurations. None learns signed timing returns under competing memory trajectories. That is the proposed contribution. The claim is thin if timing adds nothing.

## 4. Tests

**55-head forecast:** protected versus matched controls, puzzles 24% versus 7%, maths 59% versus 62%. Partial concentration.

First spend ≤3 GPU-hours on paired calibration continuations, advancing X's fastest half to their eventual widths immediately versus X timing. Keep all remaining cut times identical. Predict +4 points pooled correctness and reduced deduction repetition. Kill immediate advancement if pooled gain ≤0. Report uncertainty.

Then freeze calibration, test .50 against X, forced-wait scheduling and random advancement, same 200 items × two seeds, paired item bootstrap.

## 5. Forecast

**+1 / +3 / +4 points at 4K / 8K / 16K.** Earlier beneficial cuts and delayed fact-destructive cuts, with unchanged physical reach. Low confidence. The weakest assumption is that the late-fork benefit transfers to early reasoning and can be predicted from replay features.