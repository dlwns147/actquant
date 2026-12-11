**R14 decision: the historical Qwen3 pool fails the feasibility test for a winning selector.** At 5.155 GiB, even a selector given the benchmark answers would finish 1.01 macro points behind knapsack on the five independent arms I checked. At 5.762 GiB it would finish 0.92 behind knapsack and 0.08 behind grid. I propose one benchmark-free metric for a fresh pool and would spend **zero GPU-hours** trying to demonstrate a selection win on this one.

### Rules and feasibility

The proposed search scores intact W/KV configurations under the hard memory cap. Knapsack and grid enter only as unchanged comparators. Every candidate receives every calibration document through the production quantizer and cache path. The same objective applies at both search stages, with the unquantized background in stage 1, and the same procedure applies across models, lengths and budgets. The score uses observed prose bytes and model logits. It requires no benchmark labels, component prices, part swaps, allocation matching, partial-document racing, JSD, KL or CE. [Project rules](/login2-data/leesangjun/SJ/actquant/twin/codex/PROTOCOL.md)

I recomputed the eight-family macro on the intersection of item hashes across arms within each budget. I restricted the candidate set to the available `s0le`, `rjsd`, `sgap`, `genome` and `cpf` finals. That restriction is my choice, so the ceiling applies only to the named set. Historical metrics identify where these configurations came from and play no role in the proposed score. The table gives the **best observed candidate minus each comparator**, in macro points. [Panel manifest](/login2-data/leesangjun/SJ/actquant/search/save/rule/panel_rows.json) · [Item and family definitions](/login2-data/leesangjun/SJ/actquant/search/tests/analysis/verdict_len.py)

| Qwen3 budget | Available candidates | Best observed arm | vs. knapsack | vs. grid |
|---|---:|---|---:|---:|
| 4.548 GiB | 5 | `s0le` | +2.59 | +8.47 |
| 5.155 GiB | 5 | `rjsd` | **−1.01** | +1.67 |
| 5.357 GiB | 4 | `s0le` | +1.63 | +1.40 |
| 5.762 GiB | 5 | `sgap` | **−0.92** | **−0.08** |

These are exact hindsight ceilings on the scored items. Population effects remain uncertain. The enlarged verdict separately estimated knapsack’s advantage over `s0le` at +0.87 and +1.06 at the two targets. R9’s often-cited +0.86 measured headroom *over `s0le`* in a panel that included the comparator. Those three calculations answer different questions. [Enlarged verdict](/login2-data/leesangjun/SJ/actquant/search/PROJECT.md:378) · [R9 headroom analysis](/login2-data/leesangjun/SJ/actquant/search/PROJECT.md:407)

### Proposal 1 — Next-byte prediction under equivalent tokenizations

**Observation.** A fixed byte prefix can have two token sequences of exactly the same length. They preserve the text, context length, cache length, and positions of all subsequent tokens, while giving the model different embedding and cache histories. This supplies a controlled perturbation of an intact quantized model. Prior work establishes that tokenization affects byte predictions. It also supplies adverse evidence: training for retokenization consistency improved robustness while reducing benchmark accuracy in some settings. Transfer to ordinary deployment is the hypothesis that needs testing. [Phan et al., arXiv:2410.09303](https://arxiv.org/abs/2410.09303) · [Wolf et al., arXiv:2611.39274](https://arxiv.org/abs/2611.39274)

**Research gap and nearest ledger row.** R6 crossed-context assignment changed which document licensed a continuation. Its score reached .462 concordance against .561 for J and fell to .18 at 5.762. Here both inputs contain *identical evidence* and predict the same observed byte. The distinguishing observation is a configuration that assigns continuations to the correct documents under canonical encoding, yet loses the correct next byte when a boundary moves inside the same byte string. R6 rewards the successful assignment. The proposed score penalizes the lost byte. Conversely, a model that ignores both prefixes can be equally consistent on both and will still lose whenever it predicts the wrong byte. [R6 result](/login2-data/leesangjun/SJ/actquant/search/PROJECT.md:416)

**Hypothesis and derivation.** For each ordinary calibration prefix, keep the canonical prefill \(u\). Construct a second prefill \(v\) by scanning disjoint adjacent token pairs left to right. Where the same bytes admit a different split into two ordinary tokens, use the lexicographically first alternative token-ID pair. Preserve special tokens, verify exact byte equality, and feed the same canonical continuation through each cache. Include documents with no alternative split and report their frequency. This fixes the intervention without inspecting model scores.

At each established continuation scoring position, let \(y\) be the observed next byte. For encoding \(e\), compute the byte action from next-token logits \(z_c\) of configuration \(c\),

\[
a_c(e)=\arg\max_b\sum_{t:\,\mathrm{firstByte}(t)=b}\exp z_c(t\mid e).
\]

Keep termination as a separate action and use raw token bytes so partial UTF-8 sequences are handled exactly. This is the next-byte action **conditional on the supplied token history**. For an evaluator allowed either encoding, worst-case zero-one loss on this observation is exactly

\[
\max_{e\in\{u,v\}}\mathbf1\{a_c(e)\ne y\}
=1-\mathbf1\{a_c(u)=a_c(v)=y\}.
\]

Minimize its mean across positions and then documents. The equality derives the calibration objective. The empirical claim is that quantization configurations which retain a correct decision under both histories will also make fewer continuation errors on ordinarily encoded deployment inputs. The derivation alone gives no benchmark guarantee.

**Committed prediction and falsifier.** On the fixed 16-document calibration set, I predict the unchanged knapsack final will exceed `s0le` in jointly correct next-byte decisions by **at least 1.0 percentage point at each of 5.155 and 5.762 GiB**, reversing J at both. I also predict that, at each target, the reversal will be larger than the corresponding knapsack advantage using canonical next-byte accuracy alone. Either missed inequality rejects the proposed mechanism. An identical-copy control \(v=u\) must reproduce canonical accuracy exactly. These numerical margins are forecasts, not fitted estimates.

**Minimal PoC.** The cheapest mechanism test is FP16 and the four intact Qwen3 finals at the two targets, each on all 16 documents in both views. Budget **0.5–1 A100-hour**, a planning estimate for ten full calibration passes including setup. Record seconds per configuration alongside J. Save aligned token IDs, byte actions and winning-versus-runner-up byte logit gaps for each view, and report paired document uncertainty. A miss ends the proposal before search. A pass earns only a selection test.

For that test, freeze the score and independently seed the candidate pools before opening fresh verdict items. Use the registered 50×200 search and count both views in the compute comparison. Lock every feasible pick before judgment. My downstream prediction is **at least +0.51 macro points over each baseline at both target budgets**. Adoption requires simultaneous positive lower bounds against both baselines, reporting all ten budgets and every task on Qwen3 and Llama across 16–128K. On paired discordant generations, also test whether the selected arm more often restores the correct next byte at the first erroneous byte boundary with a shared correct prefix. A nonpositive paired effect rejects the proposed transfer explanation even if the macro rises. [Selection and power protocol](/login2-data/leesangjun/SJ/actquant/search/PROJECT.md:407)

**Red team.** The strongest objection is that deployment uses canonical tokenization. A model can preserve whitespace and common word starts under unusual encodings while still producing the wrong TREC label or corrupting a copied suffix. The canonical-only control tests whether the second forward buys any information. The fresh generated-byte endpoint tests whether that information transfers. Equal token counts remove a length confound but leave token-frequency and embedding-familiarity effects. If the reversal disappears on canonical generations, I would drop the score. I would also withdraw my R13 recommendation to spend a prospective run on TR on the strength of its pair reversals alone. At 5.762, TR reversed J correctly on eight of ten disagreements and still selected the losing `s0le` arm. [R13 pick audit](/login2-data/leesangjun/SJ/actquant/twin/codex/R13_review_by_codex.md)

### Section E — the question that most changes the project

**Can a knapsack-independent candidate pool contain a configuration that beats both baselines at each loss budget while preserving the favorable budgets?** This comes before the question of which scalar ranks candidates best. A negative answer for a well-powered fresh pool would direct work toward how the search generates configurations. A positive answer would justify spending compute to discriminate among selectors. The CPU result above resolves that question for one small historical pool on its observed items. Whether the larger admissible search space contains those winners remains open. [Ledger, section E](/login2-data/leesangjun/SJ/actquant/twin/codex/LEDGER.md)

The feasibility calculation ran on CPU. The metric predictions remain untested. This response is the independent R14 record delivered in the read-only session. `R14_codex.md` was empty, and I did not read a Claude R14 proposal.