## 1. Possible as a hypothesis, impossible as identification

Let \(P_0,P_h\) denote continuation laws before and after cutting head \(h\). The accuracy gain is

\[
G_h=\int r(y)\,[dP_h(y)-dP_0(y)].
\]

Replacing \(r\) by \(1-r\) reverses every gain while preserving every unlabelled observation. Thus **no unlabelled statistic identifies the sign of accuracy gain without an additional assumption**. The original model's inferiority makes imitation particularly unsuitable.

## 2. My proposed assumption and test

Useful reasoning preserves information shared across independent continuations. Unproductive reasoning preserves information peculiar to its own previous trajectory.

Measure **excess dependence on one's own past**. Use the two independent unlowered continuations \(a,b\) of each calibration prefix. At every common position \(t\), let \(q_a,q_b\) be empirical token distributions of their respective post-fork histories, with Jeffreys smoothing,

\[
q_a(v)=\frac{n_a(v)+1/2}{t+|\mathcal V|/2}.
\]

Replay \(a\) with and without the individual cut. Define

\[
S_h=E\left[
\sum_v(P_0(v|a)-P_h(v|a))
\log\frac{q_a(v)}{q_b(v)}
-D_{\rm KL}(P_h\Vert P_0)
\right].
\]

Average symmetrically over both directions, positions and calibration items. Exclude special tokens and renormalize. No sampled outcome receives a reward.

Equivalently, this measures improvement in KL toward \(Q\propto P_0q_b/q_a\). Its linear term need not vanish under self-sampling. Its weakness is explicit: legitimate trajectory-specific deductions also look like repetition.

Start at 8/4. Take positive incremental scores immediately, highest score per byte first. When full, take the highest remaining incremental score per byte across state and KV. Zero follows from the objective.

**Kill test.** Sum individual scores for the existing calibration interventions, without fitting anything. Require W2 positive on maths, V3 and C3 negative on puzzles, D2 opposite across tasks, A2/B2 comparatively neutral. Bootstrap by item. Reject if W2 cannot separate from V3/C3 in the predicted direction. My forecast is that V/C separate but W's positive sign fails. Token counts are probably too crude.

## 3. Honest fallback

Test whether anticipatory irreversible cuts change accuracy at identical final widths and memory limits. Compare against the same ordering forced to wait, X, and PM-KVQ with GGA+PW at every reported mean width. Require paired gains over the strongest comparator at both budgets, especially the .60 4K tie at 75.2 and .60 8K at 66.5. An early-W oracle alone establishes opportunity, not a deployable contribution.

## 4. Nearest work

[Unlikelihood Training](https://arxiv.org/abs/1908.04319), [Cannot Forget, Cannot Stop](https://arxiv.org/abs/2612.29580), [PM-KVQ](https://arxiv.org/abs/2505.18610).