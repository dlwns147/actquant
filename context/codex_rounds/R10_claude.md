# Round 10 — Claude (independent; before reading R10_codex.md): a derived metric, not a reading

## 0. Why J is blind (a short derivation, not an anecdote)
For a token with teacher distribution p and logit error dz (student - teacher), second order:
  JSD(p, q) = (1/8) Var_{y~p}[dz_y] + O(dz^3).
At a confident token (top prob p1 = 1 - e, runner-up gap m = z1 - z2), Var_p[dz] = e(1-e)(dz1 - dz_rest)^2 + ..., and e ~ exp(-m).
So J weights a logit error at a token of margin m by about exp(-m). But the benchmark decision at that token flips when the error exceeds m. That is a large-deviation event whose probability depends on the error SCALE, not on exp(-m) times its square.
Consequence: J is dominated by high-entropy prose tokens and assigns almost zero weight to errors at confident, low-entropy decision tokens: copy tokens (json_kv suffix), retrieved entities (RAG) and label tokens (ICL). Those are the tokens benchmarks score.
Measuring flips on prose instead (closed: flip rate, E Phi(-m/s)) fails for a second reason. Prose has few confident tokens whose correctness depends on a DISTANT key, so the error channel that matters at 16K is barely exercised at 4K.

## 1. Metric EVR(c; n): retrieval-flip probability of the attention channel at the target length n, in closed form per config
Model. For head h in layer l, query t, keys i <= n: teacher scores s_i = q.k_i / sqrt(d), top key i*, gaps g_i = s_i* - s_i >= 0.
The config adds score noise e_i = q.dk_i/sqrt(d) + dq.k_i/sqrt(d) + (pruning error). It comes from three sources:
- K-cache quantization: per-channel groups of k_g tokens, b_k bits, in the Hadamard-rotated basis; uniform noise Var = Delta^2/12 with Delta = (group range)/(2^b - 1).
- W_q / W_k weight quantization: dq = dW_q x, dk = dW_k x.
- ThinK channel removal: deterministic score error sum over pruned channels of q_c k_c.
Under independent Gaussian noise of variance sigma^2_{lh}(c), the top key keeps its rank with probability prod_{i != i*} Phi(g_i / (sigma sqrt 2)). So
  EVR(c; n) = (1/|heads|) sum_{l,h} E_t[ a*_{lht} (1 - prod_{i<=n, i != i*} Phi(g_{lhti} / (sigma_{lh}(c) sqrt 2))) ],
where a* = the teacher's attention mass on the top key (a flip moves about a* of the head's output). There is no fitted constant: n is the deployment length, and sigma, g and a* are measured on the teacher.
Length law (why 4K misleads). For n keys with gap density f(0) near zero, 1 - prod ~ 1 - exp(-n E[Phi(-g/(sigma sqrt 2))]) ~ n sigma f(0) sqrt(2/pi) for small sigma. Damage grows LINEARLY in n for heads with mass near zero gap. A 4K measurement under-prices K bits / group size / pruning in exactly those heads by about 4x at 16K, and by 256x at 1M. This is a single procedure for any length.
Efficiency. sigma^2_{lh}(c) is a sum of table entries: Kq[l,h,b_k,g_k] + Wq[l,h,b_q] + Wk[l,h,b_k_proj] + Pk[l,h,p_k]. These are measured ONCE on the teacher (generic long text, gov_report TRAIN). Then f_{lh}(sigma) is precomputed on a sigma grid at length n. Scoring a config is a table lookup: microseconds, no forward pass. J costs ~11 s plus a teacher pass, so this is >10^5 x cheaper and lets the search enumerate far more configs.
Scope (stated limit). EVR sees only the attention-score channel: K, W_q, W_k, ThinK-K. It is blind to V, o_proj and MLP errors. The part swap showed MLP-W carries the knapsack's ICL gain at 5.155 / 5.762, so EVR ALONE cannot explain that. It is the attention half of a two-channel metric; the MLP half needs its own derivation (open). Kinship: the closed attention-output-error tail probe measured realized output errors inside J's 4K forward. EVR differs in three ways: score-channel retrieval flips, explicit length law, analytic per-config evaluation.

## 2. Falsification (committed now)
On the 40-config panel:
(a) EVR(16K) orders the Recall + RAG + Re-rank families (retrieval-dependent) with all-pair concordance >= 0.65 at 5.155 and 5.762, above J on the same pairs.
(b) EVR(16K) does NOT beat J on the ICL and Code families (MLP-carried; predicted blind).
(c) Length law check: EVR(4K) ranks the knapsack better relative to s0le than EVR(16K) does at fewer budgets than J at 4K vs 16K (J's lead vanishing at 16K from 5.357 up must be reproduced in sign by EVR(16K) - EVR(4K)).
If (a) fails at both budgets, the attention-retrieval theory is wrong for this space.
## 3. Minimal PoC
One A100 job (~1 h): teacher Q/K capture on 4 gov_report TRAIN documents at 16K (sampled query positions), the Kq / Wq / Wk / Pk tables, and the f_{lh}(sigma) grids at n = 4K and 16K. Then CPU scoring of the 40 panel configs plus all stage-2 archive configs (zero GPU).
## 4. Red team on myself
- Independence and Gaussianity of the score noise are assumptions. K-quant noise is correlated within a group, and pruning error is a bias, not noise. Both can mis-rank configs that differ in group size or pruning.
- Ignoring V / MLP may make EVR rank configs that starve MLP bits too high, and the search would then exploit that. EVR cannot be the whole objective without the second channel.
- a* weighting assumes a flip of the top key matters in proportion to its mass. Diffuse heads (summarization, prose) are discounted, which may be right for recall and wrong for summaries.

## 5. Addendum (after the user's 'suggest mathematical or theoretical hypotheses, solutions as in our goal'): two more hypotheses in the goal format
### H3 — MLP / output channel: the margin-erosion law for confident decisions
- Observation: the logit pass at 4.548 shows ICL label margins fall from FP16 +15.8/+15.7/+15.9/+17.3 to s0le +9.2/+11.2/+9.9/+11.5 while top-1 stays 1.0. Errors at confident tokens are large in logit units and invisible in J (section 0). On TREC (LongBench) the margin is crossed: the knapsack's MLP-W carries +4.6 / +8.6.
- Gap: no metric prices the erosion of LARGE margins. J weights it by exp(-m); flip metrics see only crossings that already happened on prose.
- Hypothesis: at a token with FP16 margin m and margin error dm ~ N(mu, s^2), the decision survives with probability Phi((m + mu)/s). For a calibration population of confident tokens (m above the median margin of the corpus, no benchmark data), the benchmark-relevant risk is the large-deviation rate R(c) = E_t[ Phi(-(m_t + mu_t)/s_t) ] estimated with an importance-tilted estimator. Even when no prose token flips, R orders configs by how close their confident decisions are to the edge. The exact signed margin error is (u_top - u_2)^T D_t, computable from Codex's D (same forward as S). Novelty vs the closed E Phi(-m/s): that one used ALL prose tokens, dominated by low-margin ones that flip under noise for every config. H3 restricts to the confident tail, where J is blind, and uses the SIGNED drift mu (the sign that S and J ignore).
- Falsification: on the panel, R's all-pair concordance at 5.155 and 5.762 must exceed J's, and its ICL-family sign agreement must exceed J's. Otherwise the margin-erosion theory does not explain the MLP-carried ICL loss.
- PoC: zero extra GPU if spec_probe stores D per document; otherwise one rerun storing D (16 x 512 x 4096 fp16 = 64 MB per config).
### H4 — search method: an analytic prior mean makes the stage-2 GP need fewer evaluations
- Observation: stage 2 spends 50 x 200 evaluations of J at ~11 s each. EVR (and the R/S tables) are microsecond functions of the config.
- Gap: GP-UCB regret scales with the RKHS norm of f - m (Srinivas et al. 0912.3995; prior-mean BO, e.g. 2006.08608 style). No compression-allocation search uses a physics-derived prior mean.
- Hypothesis: with m(c) = a least-squares map of the analytic metrics, the residual variance of J falls by >= 50 %. The same final J is reached with <= half the evaluations: an efficiency gain without changing the metric.
- Falsification: residual variance reduction < 30 % on the existing stage-2 archive (10,520 configs with J) means no gain.
- PoC: zero GPU once the EVR tables exist; fit on half the archive, measure residual variance on the other half.
