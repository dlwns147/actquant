## 1. What the early heads probably preserve

My leading hypothesis is **control over downstream recurrent writes**.

HX and DB7 assign at least six bits to 45 and 47 heads respectively in layers 1–6. W5S assigns eight. Yet DB7 still trails HX by 7.6 points. Early protection looks necessary but insufficient. The middle-layer distribution matters too.

Three competing explanations:

- **Downstream amplification.** Small early read errors systematically perturb later gates, keys or update directions. A locally accurate output can corrupt thousands of subsequent writes. Predict modest local error but growing downstream error on identical tokens.
- **Delayed retrieval.** These heads preserve features rarely queried within 1,024 writes. Predict sparse, large late errors in their own delivered outputs, preceding downstream excursions. The 127 late inversions strengthen this possibility.
- **Generation feedback.** Small perturbations occasionally change a reasoning branch or suppress stopping. Predict little sustained separation under forced replay but substantial differences in free completion length and repetition.

Mean forced KL averages away rare consequential decisions and removes token feedback. It can register downstream damage without measuring its consequences for termination. W5S buys a spectacular early KL improvement and ties HX late while losing 9.3 accuracy points.

The delayed rescue evidence favors an ongoing error source. It does not establish which mechanism dominates under RSR.

## 2. One experiment

**Run W5S with one group restored to exact precision** from the first write. Select every DB7 head at six or eight bits in layers 1–6 that W5S demotes below six.

Spend extra bytes diagnostically to eliminate donor confounding.

Reuse paired W5S runs on long non-benchmark prompts. Match seeds and KV settings. Measure excess length and cap hits relative to exact decode. Replay identical exact-decode traces through both arms beyond 4,096 writes.

In 512-token blocks, record residual-normalized delivered-output errors against exact decode separately for the selected heads and subsequent layers. Examine means and upper tails.

| Observation | Reading |
|---|---|
| Free rescue, modest local error, growing downstream improvement | Amplification |
| Free rescue, disappearance of large late local spikes preceding downstream improvement | Delayed retrieval |
| Free rescue, neither forced signature | Generation feedback |
| No credible paired free rescue | Abandon this group as the leading explanation |

Mixed signatures remain inconclusive. Exact rescue cannot establish that six bits suffice.

## 3. Conditional benchmark-free cost

If amplification wins, measure **downstream recurrent consequences directly**.

Perturb one head at candidate width \(b\) under actual recurrent RSR on long generic traces. Keep other states at full precision, recompute downstream writes, and hold tokens fixed.

For each prompt, score the worst 512-token window:

\[
C(h,b)=\mathbb E_p\max_W
\frac1{|W|}\sum_{t\in W}
\sum_{\ell\geq\ell_h}
\frac{\|\Delta y_{\ell,t}^{h,b}\|_2^2}
{\|r_{\ell,t}\|_2^2+\epsilon}.
\]

Here \(y\) is the delivered recurrent-layer contribution and \(r\) the reference residual stream.

Run byte-constrained DP using measured curves without imposing monotonicity. Check additivity on assembled plans.

The proposed distinction from [GGA](https://arxiv.org/abs/2610.39931) and [KVTuner](https://proceedings.mlr.press/v267/li25dd.html) is explicit measurement of sustained downstream propagation under repeated rounding. I claim no priority for the individual ingredients.

## 4. Budget

**Freeze DB7 as the reproducible baseline and HX1017 as the empirical reference. Move the main budget to joint KV × state.**

HX is only 2.8 points below exact state, although its selection history prevents a clean benchmark-free claim. The observed KV penalty exceeds that remaining gap.

Fund the single diagnostic above. Reopen state allocation only if it produces substantial paired rescue and a distinguishable mechanism. Full downstream replay is expensive, and the existing evidence does not yet justify another solver campaign.

---

I couldn't save this to `answer.md` because workspace write approval failed.