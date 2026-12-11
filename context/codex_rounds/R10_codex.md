I propose one search metric: **minimize the largest recurrent error in a vocabulary contrast across the answer span**. Two configurations can have exactly the same JSD at every position while one repeatedly distorts the same distinction between possible answers and the other disperses its error across unrelated distinctions. J assigns them the same score. The proposed metric separates them. My prediction is **0.60 and 0.58 all-pair concordance** at 5.155 and 5.762 GiB. These are falsifiable forecasts. I have not measured the new score.

## Observation

I checked the raw records, including the item hashes. Three details affect what a new metric should try to explain.

- At 4.548 GiB, `s0le` scores **118/200** on `json_kv` and the knapsack scores **156/200**, a 19-point gap. On the 82 `s0le` failures, the first-token probe ranks an accepted gold first token highest **69/82 times, or 84.1%**. Across all 200 items it does so 178 times. Nine successful outputs also have a negative first-token probe. The evidence supports looking beyond the first decision. It does not identify the first erroneous generated token on every failure. [First-token records](/login2-data/leesangjun/SJ/actquant/search/save/logit/Qwen3-8B_a.jsonl) · [Scored outputs](/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/m_helmet200_a100/helmet_0_len16384/json_kv.jsonl)
- At 5.155 and 5.762 GiB, averaging the 200-item HELMET task results and LongBench results within the eight families gives knapsack gains of **0.87 and 1.06 points**. The separate split-half panel analysis reports **1.38 and 1.17**. The knapsack does use more attention-W bits, averaging 3.65 versus 3.40 and 3.90 versus 3.88 across attention linears and layers. Yet swapping only MLP weights into `s0le` recovers **4.63 of the 5.95 points** and **8.63 of the 7.82 points** on the two TREC label sets. Those hybrids differ in memory. This is evidence that weight allocation can change a downstream label decision even with the attention allocation held fixed. The swap establishes that result for two of the four ICL label sets. [Task results](/login2-data/leesangjun/SJ/actquant/search/save/rule/all_budget_task_tokens.json) · [Hybrid architectures](/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2612011430_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_icswap/archs.csv) · [Split-half results](/login2-data/leesangjun/out/actquant/cpu/phold_1686713.out)
- I get a different J baseline from the named panel files. Using the exact saved J values, the panel script’s item-matched family macro relative to `s0le`, and every within-budget pair with both J values present gives **17/28, 18/55, 21/28, 23/45**, or **0.607, 0.327, 0.750, 0.511**. The panel has 40 configurations, three with missing J. At 16K I matched the architectures in the two measurement plans. Mean per-document \(\ln J_{\rm s0le}-\ln J_{\rm knap}\) is **−0.056, −0.006, +0.032, −0.029** at 5.155, 5.357, 5.560 and 5.762. The lead largely washes out from 5.357 onward, although its sign still varies. [Panel rows](/login2-data/leesangjun/SJ/actquant/search/save/rule/panel_rows.json) · [Raw J readings](/login2-data/leesangjun/SJ/actquant/search/save/tail/Qwen3-8B_verdict.jsonl) · [Panel aggregation](/login2-data/leesangjun/SJ/actquant/search/tests/analysis/panel_trust.py) · [16K search measurements](/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611170330_j16kSR/Qwen3-8B) · [16K comparison measurements](/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611170140_j16kT5/Qwen3-8B)

## Research gap

KIVI identifies different quantization axes for K and V. ThinK uses query-dependent channel importance to preserve attention, and QuaRot exploits rotations that preserve the full-precision computation while changing quantization error. These results explain why the *direction* of error can depend on the configuration. They leave open a search question: after the errors traverse the remaining attention and MLP blocks, does a candidate repeatedly distort the same answer distinction? That question applies equally to a change in MLP weight bits and to a change in cache precision. [KIVI, arXiv:2402.02750](https://arxiv.org/abs/2402.02750) · [ThinK, arXiv:2407.21018](https://arxiv.org/abs/2407.21018) · [QuaRot, arXiv:2404.00456](https://arxiv.org/abs/2404.00456)

## Hypothesis and derivation

Consider one head at one answer position. Write its FP16 read as \(o=aV\), with \(a=\mathrm{softmax}(qK^\top/\sqrt d)\). Let primes denote the actual candidate states on the same prefix. Then the following identities are exact:

\[
s'-s=\frac{\Delta q K^\top+q\Delta K^\top+\Delta q\Delta K^\top}{\sqrt d},
\qquad
o'-o=(a'-a)V+a'\Delta V.
\]

Here \(\Delta K,\Delta V\) include changes in the incoming hidden state, AWQ projections, rotated quantization groups, and the candidate’s ThinK masks. The implementation normalizes Q and K before RoPE, computes query-driven K and attention-driven V masks, and has distinct prefill and cache-update paths. The weight table also conditions some scale and clipping choices on *tuples* of bit assignments. Substituting independent, zero-mean noise for each bit choice would discard dependencies the code actually creates. [Qwen3 attention](/login2-data/leesangjun/SJ/actquant/search/model/qwen3_kivi.py:56) · [Cache implementation](/login2-data/leesangjun/SJ/actquant/search/model/KIVICache.py) · [Hadamard wrapper](/login2-data/leesangjun/SJ/actquant/search/model/kv_rotation.py:98) · [AWQ table](/login2-data/leesangjun/SJ/actquant/search/quant/awq_table.py:124)

The same quantized weights act at every suffix position, and successive queries can read the same damaged cache entries. After the residual additions, gated MLPs and final norm, let \(D\in\mathbb R^{T\times d_{\rm model}}\) contain the candidate-minus-FP16 final normalized hidden states on a natural teacher-forced suffix. Let \(U\in\mathbb R^{V\times d_{\rm model}}\) be the unchanged output head and \(P=I-\mathbf1\mathbf1^\top/V\). The centered logit-error matrix is **exactly** \(E=DU^\top P\). Vocabulary centering removes the arbitrary constant in a logit vector.

Suppose several decisions depend on a common vocabulary contrast \(v\), with \(v^\top\mathbf1=0\) and \(\|v\|_2=1\). For a literal choice between tokens \(i,j\), take \(v=(e_i-e_j)/\sqrt2\). Across the suffix, the mean squared error in that contrast is \(\|Ev\|^2/T\). If the relevant contrast is unknown, the smallest bound that holds for every such unit contrast is given by the Rayleigh quotient. This yields one scalar to **minimize**:

\[
\boxed{\displaystyle
S(c)=\frac1{N}\sum_{d=1}^{N}
\lambda_{\max}\!\left(\frac{D_{c,d}\,G\,D_{c,d}^{\top}}{T_d}\right),
\qquad G=U^\top P U .}
\]

The maximization is within each document. A code document and a natural-language document can have different vulnerable directions. There are no bit prices, label lists, margins, family weights, or fitted constants. Compute \(G\) once per model. No per-candidate vocabulary logits, softmax, vocabulary-sized covariance, or backward pass are needed.

**What J loses can be shown exactly.** Take two positions, a uniform teacher over four tokens, and \(u=(a,-a,0,0)\), \(w=(0,0,a,-a)\). Candidate A has error rows \((u,u)\). Candidate B has \((u,w)\). Every single-position JSD is identical because \(w\) is a permutation of \(u\). Any window, weighting, or power mean of those divergences also ties the candidates. Yet \(S_A=2a^2\) and \(S_B=a^2\). A repeatedly perturbs the same token-pair margin. This distinction survives even when both metrics use exactly the same corpus, length, and positions.

The empirical assumption is that downstream decisions reuse a small number of vocabulary contrasts strongly enough for this bound to predict quality. I expect the best transfer for repeated identifiers, labels, digits, and delimiters. On an exact-copy sequence, one corrupted distinction can invalidate the answer. In many-shot classification, the same small output alphabet serves many different examples. Re-ranking and code also reuse restricted symbols. The argument is weaker for abstractive prose, where several wordings earn credit. The algebra establishes the quantity being measured. It gives no theorem ordering the eight-family benchmark macro.

## Falsification

Freeze the existing 16 non-benchmark calibration documents and suffix protocol, tokenize at the requested deployment length, and apply the same formula at every length supported by the model. If a fixed document stream is too short, continue through the same frozen corpus in order with its normal document separator. Use benchmark items only after all 40 candidate scores are frozen.

| Budget | J in brief | J reproduced | Predicted \(S\) concordance on identical J-covered pairs |
|---|---:|---:|---:|
| 5.155 GiB | 0.31 | 18/55 = 0.327 | **33/55 = 0.600** |
| 5.762 GiB | 0.45 | 23/45 = 0.511 | **26/45 = 0.578** |

Per-family predictions below are signs of **change in concordance versus J**. Give tied family outcomes half credit. For each budget, use the same pairs for both metrics.

| Budget | Recall | RAG | Re-ranking | ICL | Single-doc QA | Few-shot | Summarization | Code |
|---|---|---|---|---|---|---|---|---|
| 5.155 | + | + | + | + | + | + | − | + |
| 5.762 | 0 | + | + | + | + | + | − | + |

Recall is constant across the reported 5.762 panel, so its zero is structural. Summarization is the predicted regression. A worst-direction score can penalize a lexical distinction that barely affects summary credit. Report the new score on all 40 rows as well, including the three missing J readings. For uncertainty, resample item hashes within tasks jointly across candidates and recompute the rankings. Pairs sharing a candidate are dependent.

**Decisive mechanism control:** independently permute the vocabulary coordinates of each error row for analysis. This preserves each row’s Euclidean norm and destroys repeated directions. Also compare with the exact trace control \(\|E\|_F^2/T\) using the same forward. If the trace matches or exceeds \(S\) at both budgets, the claim that *directional recurrence* earns its computational cost fails, even if both beat J. A miss on either numerical forecast should be reported as such.

## Minimal PoC and search cost

First measure the exact score on the 40 candidates. Use real candidate prefill and the existing cache path, including W bits 2/3/4 at group 128, candidate K/V bits and groups 32/64/128, residual 128, sink 8, rotation, and per-layer pruning. Capture only the final normalized suffix states. The existing logit job took about 373 seconds for 200 `s0le` recall items. At that observed rate, \(41\times16\) document evaluations would take **0.34 GPU-h**. That is a throughput anchor from a different workload. I would budget **1–3 A100-hours** for the exact 16K panel including candidate materialization, cache handling, suffix capture and eigensolves. The 1M-token cost needs separate measurement. [Observed timings](/login2-data/leesangjun/out/actquant/cpu/logit_1685073.out)

For a search with thousands of candidates, the cheaper implementation I would test is **shared FP16 prefix replay**. Save each layer’s FP16 prefix inputs. On those fixed inputs, memoize each distinct AWQ Q/K/V tuple’s prefix projections and each requested K/V encoding and mask, using the actual grouping, positional transforms, sink and residual handling. Assemble a candidate prefix cache from those entries, then execute all candidate blocks on the suffix. This removes candidate-specific prefix attention and prefix MLP forwards. It preserves candidate MLP errors along the suffix and cache-read errors, but drops the effect of earlier candidate blocks on later *prefix* states. That omission could be decisive here. Measure replay and exact \(S\) on the same panel, and charge table construction, I/O, and cache assembly to the timing. I would claim a search-efficiency gain only if replay itself beats J at both budgets and takes less amortized time per candidate than the existing 4K J evaluator.

## Red team

1. **The relaxation can reward the wrong configuration.** The leading singular vector may be a dense contrast among thousands of implausible tokens. A classification head deciding between two labels only cares about the difference of two coordinates. The bound can be large while all four ICL label sets are unaffected. This is the strongest objection to the exact metric.
2. **Suffix failure does not establish recurrent error.** One isolated wrong digit also breaks exact recall. The 69/82 result motivates scoring multiple positions, but supplies no evidence that their errors align. That is why the trace control is essential.
3. **The sign of a perturbation matters to actual decisions.** \(S\) treats a strengthened correct margin and a weakened correct margin equally. It also treats opposite-signed disturbances along one axis as recurrent. Its prediction rests on the *energy* in a reused distinction, not on coherent signed drift.
4. **Prefix replay may erase precisely the MLP effect the data reveal.** A many-shot rule can be computed while reading the demonstrations. Replacing their intermediate states by FP16 states could make two meaningfully different MLP allocations look identical. Exact \(S\) could succeed while the cheap search procedure fails.
5. **This panel can refute the proposal more convincingly than it can validate it.** The family failures and panel outcomes were known before this derivation. A win here would justify a frozen test on unseen configurations and a second model. The forecasts, especially the three-pair improvement predicted at 5.762, are too small to establish generality on this panel alone.

The workspace was read-only, so the report is delivered here. The proposed metric and GPU-hour budget are unmeasured.