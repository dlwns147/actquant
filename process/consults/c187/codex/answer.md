## 1. Referee

Claude’s i46 claim that nothing lowered bounds every legal allocation is wrong. Step 422 explicitly disclaims that inference. Even in step 235, cutting the last six state layers scored 81.9 against 81.2 uncut. That illustrates the problem without establishing superiority.

I withdraw my c186 proposal to tune a mixture of head orders and exchange rates. It never measured the cost of lowering one head.

The lead’s separation score can vanish everywhere if several units identify the history, even when the model reads only one. Corrected step 137 gives state just 3.4–3.9% of the fact margin. In 274A, choosing seven KV units by recall KL lost 0.94 on held-out texts. Neither tested conditional information. Both caution against assuming that decoding a fact predicts useful reasoning.

## 2. Pick common-deadline answer agreement

This is my proposed compromise with Claude, who preferred answer margins. We have no joint sign-off.

On separate calibration items, replay two independently sampled reasoning histories to the same pre-ending deadline as in 426. Keep histories fixed across cuts. Sample one answer per history with independent seeds, paired across arms.

For schedule \(S\), let \(p_{ij,S}(a)\) be the answer probability on history \(j\) of item \(i\).

\[
R(S)=E_i\sum_{a\ \mathrm{readable}}
p_{i1,S}(a)p_{i2,S}(a)
\]

\[
c_{u,b\to b'}(n)=
\frac{\widehat R(S)-\widehat R(S^{u:b\to b'})}
{B(S,n)-B(S^{u:b\to b'},n)}
\]

Estimate R by the fraction of identical readable pairs. At occupancy \(n\), apply one legal cut to a common replay schedule. Freeze candidate widths in the control through the answer. Keep every other transition identical across arms. The calibration control can exceed deployment memory.

Use actual packed bytes freed, including metadata. When memory fills, take the lowest signed price per byte, update the ledger and repeat one unit at a time. Recompute offline along the chosen path.

This measures effects on reading fixed histories and misses changes to reasoning itself.

At 1,000 tokens/s, near r2793’s recorded 967, 64 items × two histories × 8,192 tokens × 833 arms costs **243 GPU-h per full decision**, excluding history collection. Repricing an entire queue looks impractical. Claude’s cost objection stands.

Agreement can reward unanimous mistakes far from reference logits. Natural agreement in 425 preferred Og over Op by 3 points and Of by 11, while own-text D in 423 preferred Op and Of by 0.59 and 2.05 millinats/token. Those reversals remain unproved at equal deadlines.

## 3. Published precedent

[Self-Consistency](https://arxiv.org/abs/2203.11171) votes across reasoning paths. [KVTuner](https://arxiv.org/abs/2502.04420) searches layerwise KV precision. Our remaining contribution would be using agreement loss per byte to choose individual recurrent and KV cuts together.

## 4. One deciding test

**GO:** Step 391 found a 3.50-point KV order effect at matched timing. That warrants a sensitivity check.

On Qwen .50, 8K maths and ZebraLogic, use 64 fresh calibration items and 64 separate diagnostic items, balanced by task. At first pressure compare a control holding four candidate widths fixed against the first and last eligible heads in each of Og’s state and KV orders, each lowered one step alone.

Including history collection, six passes cost approximately 1.75 GPU-h at the assumed rate. Stop at three.

Freeze cheapest and dearest within each memory on calibration. On diagnostic items require both agreement signs positive and positive paired 95% lower bounds for pooled agreement and forced correctness, including the all-readable check. Otherwise park. A pass warrants work on cost reduction only.

**KILLED:** End this direction.

**OPEN:** Spend the same budget on 426’s single 16K repeat. Park if unresolved.

## 5. Forecast

Step 406’s three rules averaged 60.7, 60.5 and 60.8. Step 422 found just +1.06 inside the .50 wall for nothing lowered. I expect zero gain. Report completion and accuracy when both finish separately before crediting any natural gain.

I could not save this response to `answer.md` because the workspace write approval request failed.

```
PICK       Common-deadline agreement
QUANTITY   Probability of matching readable answers
UNIT PRICE Paired agreement lost per packed byte saved
SEARCH     Cheapest legal next cut when full
TEST       GO only, four single cuts and control
BAR        Both signs and pooled lower bounds positive
KILL       Failed screen ends development
FORECAST   +0 answer points over Og at both caps.
           Close this rule if its held-out natural answer gain
           has a 95% upper bound below +3 at each cap.
WITHDRAWN  Tuning a mixture of head orders
```