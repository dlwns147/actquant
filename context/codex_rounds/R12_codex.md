## 1. Observation

**I propose scoring whether a quantized model preserves the separate effects of attention and MLP writes on final vocabulary logits.** Two models can produce the same logits on calibration prose while relying on different cancellation between those writes. The prediction is that the cancellation breaks when a task places more demand on one branch. The raw swaps make this hypothesis testable at three budgets.

I recomputed the following means from the two raw logit files. The log-probability is for the **whole teacher-forced answer**, combining the two accepted tokenizations. The last column counts items whose highest first-token logit belongs to an accepted answer prefix. [Whole-part swaps](/login2-data/leesangjun/SJ/actquant/search/save/logit/Qwen3-8B_jkswap_ada.jsonl) · [Split attention swaps](/login2-data/leesangjun/SJ/actquant/search/save/logit/Qwen3-8B_jkqk_ada.jsonl) · [Scoring code](/login2-data/leesangjun/SJ/actquant/search/tests/helmet_logit_probe2.py:82)

| 4.548 GiB diagnostic, 200 identical `json_kv` inputs | Mean gold-answer log-probability | First token correct |
|---|---:|---:|
| s0le | −6.059 | 177/200 |
| Knapsack | −2.232 | 189/200 |
| s0le with attention W replaced | **−1.743** | **192/200** |
| s0le with MLP W replaced | −8.735 | 170/200 |
| s0le with K cache replaced | −6.269 | 178/200 |
| s0le with V cache replaced | −5.917 | 176/200 |
| s0le with Q/K projections replaced | −3.248 | 186/200 |
| s0le with V/O projections replaced | **−4.302** | **178/200** |

The V/O result matters for metric design. It recovers **1.757 nats per answer** while gaining only one net correct first token. In the raw generations, s0le and knapsack score 118/200 and 156/200, with 50 knapsack-only successes and 12 s0le-only successes. Both generate 100 tokens per item. On the 82 s0le failures, 68 have a correct first token in the matched swap logit file. A metric confined to retrieval-key choice or the first decision would miss part of the observed improvement. The attention hybrid itself occupies **4.5678 GiB**, so its score tests the mechanism but cannot establish a feasible win at 4.548. [s0le generations](/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/m_helmet200_a100/helmet_0_len16384/json_kv.jsonl) · [Knapsack generations](/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/m_helmet200_a100/helmet_1_len16384/json_kv.jsonl) · [Hybrid memory](/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2612020100_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_jkswap/archs.csv)

For TREC, I joined the generations by `input_sha256` and averaged coarse and fine task deltas equally. The join retains 175 coarse and 152 fine prompts. The forward MLP swap gains **+4.63 and +8.63 points** at 5.155 and 5.762 GiB. The reverse swap changes knapsack by **−2.63 and −8.87 points**, respectively. The transfer is much stronger at 5.762. Both forward hybrids use *less* memory than s0le. Their measured J nevertheless rises from 0.04159 to 0.04993 and from 0.01677 to 0.01777. I verified both mid-budget J inversions directly. For the low-budget attention hybrid, I verified the answer logits and memory, but the worse-J ordering comes from the brief. [Paired TREC calculation](/login2-data/leesangjun/SJ/actquant/search/tests/analysis/icswap_read.py) · [Hybrid J records](/login2-data/leesangjun/SJ/actquant/search/save/tail/Qwen3-8B_icswap.jsonl) · [Parent J records](/login2-data/leesangjun/SJ/actquant/search/save/tail/Qwen3-8B_verdict.jsonl)

## 2. Research gap

The missing measurement is **whether attention and MLP still make the same causal contribution to a vocabulary distinction when both are available**. J observes the model with both branches active. Local attention-output error stops before subsequent layers convert a residual write into token evidence. Either can miss a change in how the model reaches its answer.

Internal interventions are practical, and recent work on learned ICL task vectors finds that attention OV circuits can steer predictions while later layers rotate or scale the signal affecting label logits. That argues for measuring both branches through the entire downstream network. It also cautions against interpreting the TREC swap as evidence that labels are exclusively an MLP function. Neither paper establishes the quantization-ranking hypothesis below. [Wu et al., arXiv:2403.07809](https://arxiv.org/abs/2403.07809) · [Yang et al., arXiv:2509.24169](https://arxiv.org/abs/2509.24169)

## 3. Hypothesis and metric

For each ordinary calibration document, intervene at one decoder block \(\ell\). Use two binary gates \(a,m\) on its attention and MLP residual writes. With normalization included inside the branch functions, the intervened block is

\[
u=x+aA_\ell(x),\qquad y=u+mM_\ell(u).
\]

Run the rest of the model normally. For model \(r\), let \(z^r_{am,t}\) be its final vocabulary logits at position \(t\). All four runs use the same complete text, positions and causal mask. Each model uses its own weights, upstream states, cache quantization, rotation and pruning. Define

\[
e_{am,t}=P(z^q_{am,t}-z^{FP}_{am,t}),\qquad
P=I-\mathbf1\mathbf1^\top/V,\qquad
\bar e_t=\tfrac14\sum_{a,m} e_{am,t}.
\]

**Minimize the variance of the quantization error across the four interventions**

\[
D(q)=\mathbb E_{\mathrm{doc},\ell,t}
\left[\frac{1}{4V}\sum_{a,m}\|e_{am,t}-\bar e_t\|_2^2\right].
\]

There is a reason for this particular formula. On the four Boolean states, expand the logit error exactly as \(c_0+c_A s_a+c_M s_m+c_{AM}s_as_m\), with \(s_a=2a-1\) and \(s_m=2m-1\). Orthogonality makes the inner score exactly \((\|c_A\|^2+\|c_M\|^2+\|c_{AM}\|^2)/V\). The mixed term includes the change in what the MLP does **with the attention write present**, propagated through the nonlinear suffix. The coefficients require no fitted prices, benchmark labels, local Jacobian or assumption that layer errors add. The vocabulary projection gives every token-pair logit difference a role through the identity \(\|Pv\|^2=V^{-1}\sum_{i<j}(v_i-v_j)^2\).

**Why the proposed ordering could change with budget.** On intact prose, J sees only \(c_0+c_A+c_M+c_{AM}\), through the softmax. Opposing errors can keep that sum small. At low budget, a Q/K error changes which source contributes evidence and a V/O error changes the vocabulary evidence delivered from that source. Either can change the attention intervention contrast across successive copy positions. At mid budget, an MLP error can change how an attended state is converted into a label distinction, which changes the MLP or mixed contrast. In both cases a swap can restore the relevant branch effect while making intact prose logits slightly worse. **The exact result is the cancellation identity. The empirical hypothesis is that this cancellation explains these Qwen rankings.** The swaps alone cannot identify it.

This differs from the pending spectral and trace scores because even *identical intact logits at every position* can give different \(D\). It also requires no crossed contexts, retrieved-key targets, confidence threshold, generated answers or benchmark-shaped calibration text.

## 4. Falsification and RED TEAM

Define \(\Delta D=D(\text{hybrid})-D(\text{s0le})\). My committed sign predictions are **−1, −1, −1** for attention W at 4.548, MLP W at 5.155 and MLP W at 5.762. A zero or positive difference fails the corresponding prediction. As a more discriminating test, I predict that removing the attention and mixed coefficients from the diagnostic will shrink the low-budget advantage, and removing the MLP and mixed coefficients will shrink the 5.762 advantage. These are diagnostic ablations only.

| Budget, GiB | Panel configs | J concordance from brief | Predicted \(D\) concordance |
|---|---:|---:|---:|
| 4.548 | 8 | 0.60 | **0.64** |
| 5.155 | 12 | 0.31 | **0.58** |
| 5.357 | 9 | 0.88 | **0.72** |
| 5.762 | 11 | 0.45 | **0.62** |

These are forecasts for within-budget all-pair ordering against the existing eight-family macro. I expect a regression at 5.357, where J already orders the panel well. I would reject \(D\) as a replacement if it misses any primary swap sign, fails to beat J at either target mid-budget, or fails to improve mean concordance across the four budgets. Report the whole panel and a common-pair comparison wherever a J value is missing. For uncertainty, resample documents and benchmark items jointly across configs and recompute rankings. The pairs share configs. [Panel membership](/login2-data/leesangjun/SJ/actquant/search/save/rule/panel_rows.json) · [Existing panel evaluation](/login2-data/leesangjun/SJ/actquant/search/tests/analysis/panel_trust.py)

**RED TEAM.** The strongest objection is that complete branch deletion can put downstream layers in states rarely reached during inference. A model could earn a good score by reproducing FP16’s response to deletion while making worse intact predictions. There is also an exact blind spot. A vocabulary-dependent error identical across all four gate states has \(D=0\), even if it reverses a label decision. Finally, uniformly scoring vocabulary contrasts may bury the few contrasts that govern a copied suffix. FP16 scoring zero and all three swap signs passing would still leave these objections open. The decisive control is whether \(D\) beats ordinary intact centered-logit squared error on common panel pairs, followed by a frozen test on unseen feasible configs. The known panel is suitable for rejection and weak evidence for generalization.

## 5. Minimal PoC

I ran a CPU check on a single binary logit contrast. In gate order \(00,01,10,11\), take FP16 contrasts \((0,1,2,4)\). Candidate A gives \((0,2,1,4)\), and B gives \((0,1,2,4.2)\). J strictly prefers A because its intact binary distribution matches FP16 exactly. The intervention variances are **0.5000 for A and 0.0075 for B** in contrast units. I also tested the blind spot by adding one to all four FP16 contrasts and obtained **0.0000**. This checks both the proposed distinction and a concrete way it fails.

For the model PoC, use every existing generic calibration document for every candidate. Assign each document one uniformly sampled block with a fixed shared seed before reading scores. This gives an unbiased estimate over blocks, keeps every document complete and costs four full-document forwards per model before shared-prefix reuse. Cache the four FP16 intervention outputs or their exact final-normalized hidden states when the output head is shared. Compute the intact-error control from the same runs. The smallest primary test is FP16, three s0le parents and three diagnostic hybrids, **28 calibration-set passes** before reuse. The 40-config panel then uses the identical procedure. At selection time minimize \(D\) over independently generated candidates satisfying the actual GiB cap. The knapsack configurations enter only as evaluation controls.

**Status.** I verified the raw swaps and ran the algebraic PoC. No GPU was exposed in this session, so the Qwen intervention scores, concordances and runtime remain unmeasured. The workspace was read-only, so the report is delivered here. During source discovery, one broad text search accidentally returned an excerpt from a prohibited `PROJECT` backup. I excluded that excerpt from the evidence and derivation above.