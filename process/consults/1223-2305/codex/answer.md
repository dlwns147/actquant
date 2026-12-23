## 1. What is established

W5S has a **selective deficit in initiating closure on otherwise successful reasoning trajectories**. The sign reversal against ordinary windows is particularly convincing. The early “Ready” result argues against a purely late-context deterioration. The crossover implicates ongoing writes more strongly than inherited state, with substantial nonadditivity. DB7 establishes that nontermination has more than one route.

Unproven are whether W5S recognizes completion, whether it suppresses its verbal expression, and whether the measured deficit explains the free-run gap.

My biggest confound is **lexical preference masquerading as a decision deficit**. Exact-model sampling selects particular ways of expressing completion. W5S might prefer alternatives. At identical prefixes, measure aggregate probability of closing versus reopening reasoning, including paraphrases, using short sampled continuations classified blind to plan. Include matched nonterminal uses of the same words and compare both plans against exact. The relevant observable is closure hazard, not reference-token likelihood.

## 2. Mechanism

My leading hypothesis is attenuation of a weak, repeatedly updated representation of *progress toward commitment*.

Write \(A_t=g_t(I-\beta_t k_tk_t^\top)\), \(U_t=\beta_t k_tv_t^\top\). Your fitted dynamics imply

\[
\hat A_t=(1+a_t)I+(1+b_t)(A_t-I),\qquad
\hat U_t=(1+c_t)U_t.
\]

For a slow mode with exact retention \(1-d\),

\[
\hat x_t=[1+a-(1+b)d]\hat x_{t-1}+(1+c)u_t.
\]

Its steady-state gain relative to exact is

\[
R=\frac{(1+c)d}{(1+b)d-a}.
\]

Even tiny negative \(a\) can dominate small \(d\). Negative \(c\) weakens fresh evidence; negative \(b\) prolongs stale evidence. Importantly, equal \(b,c\) with \(a=0\) preserves DC gain but slows response.

If closure log-odds are \(m_t=w^\top x_t-\theta\), a coherent negative shift can repeatedly prevent threshold crossing while contributing negligibly to average KL. Rarity alone doesn't explain the sign; alignment does.

A rival is immediate distortion of a discourse-transition readout, independent of accumulated progress. Early “Ready” fits either.

## 3. Single next experiment

**Age-resolved causal restoration of write contributions**, guided by whichever correction rescues both assays.

On forced trajectories, replay each head with identical recorded inputs. Unroll its recurrence and separate contributions by write age (0–15, 16–127, 128–511, 512+), using ordered transition products. Compute exact-minus-quantized contributions, retaining additive residual noise separately. At decision prefixes inject each age band's difference into W5S before readout, jointly across heads. Reverse the intervention in exact. Measure closure log-odds and matched ordinary controls. Verify that summed components reconstruct the replay gap and that full restoration rescues the phenotype.

- **Leaky progress memory** predicts disproportionate rescue from older contributions and reciprocal damage, especially if correcting \(a\) works. Recent-only rescue kills it.
- **Sluggish updating** predicts rescue from recent writes and removal of stale contributions around completed calculations or verification. No event dependence weakens it.
- **Local readout distortion** predicts immediate rescue even at matched nonterminal lexical occurrences. Selective long-age rescue kills it.

Frozen-input replay misses upstream feedback. Failure of full restoration makes the decomposition inconclusive.

## 4. Benchmark-free cost

On unlabeled model-generated traces, estimate each head's causal distortion of teacher-defined transition margins, retaining signed bias and tail risk:

\[
C_h=E[\mathrm{KL}_t]+\lambda\,\mathrm{CVaR}_{.95}
[(m_t^* - m_t^{(h)})_+^2].
\]

Balance transition types, including commitment, revision and ordinary content decisions. Include prefixes generated under quantization, rescored by exact, plus short rollout divergence. That last component targets DB7's trajectory degradation, which clean forced prefixes can miss.

## 5. Prior work

[Quantized Reasoning Models Think They Need to Think Longer](https://arxiv.org/abs/2606.00206) reports correct intermediate answers followed by excessive reconsideration and sensitivity at high-entropy decisions. [RTAQ](https://arxiv.org/abs/2611.37751) directly identifies missed `</think>` and termination-specialized MoE experts overlooked by conventional sensitivity metrics. [Quantization Inflates Reasoning](https://aclanthology.org/2026.emnlp-main.2059/) establishes broader token inflation.

The open contribution here is identifying the recurrent write dynamics and memory timescale that causally produce selective closure suppression at fixed precision.