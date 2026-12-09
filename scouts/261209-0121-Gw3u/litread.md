**ZipBench gives the closest verified rank-and-cost result for LongBench.** On held-out models, 151 of 4,750 items reproduced the full LongBench ranking with Spearman ρ = 0.97 and mean absolute error of 0.011. The unit ranked was a model, and the target was its aggregate LongBench score. I found no study that reports both **per-task rank agreement among matched-memory W/KV/pruning configurations of one model** and **cost per configuration** on fresh HELMET or LongBench items. [ZipBench, Table 2](https://arxiv.org/html/2609.12475v1)

The most informative negative result came from *Retention Geometry*. A one-prefill evidence-retention probe explained held-out compressors’ accuracy by evidence position, with R² = 0.47–0.77. Reweighting those predictions by a real task’s evidence-position distribution still failed to forecast its compressor ranking. For literal copying, there is stronger causal evidence at the level of a single decision. Removing 50 induction heads from Llama-3.1-8B-Instruct reduced the probability of recalling the next item in order from 0.98 to 0.28, versus 0.90 after removing 50 random heads. These are distinct endpoints, and the distinction matters for interpreting a `json_kv` suffix error. [Retention Geometry, abstract and review record](https://acceptodds.com/papers/iclr2027-32346) · [Serial recall, §3.4 and Table A4](https://arxiv.org/html/2604.01094v1)

The requested directory contained `PROMPT.md` and `CHARTER.md` but no `literature.md`. I checked the available sibling literature maps and excluded *KVDiagnosis* because its ID already appeared there. The 12 records below had no ID match in those maps. Novelty against the missing area-specific map remains unverified. Dates use first arXiv submission where available. For two ICLR submissions, October is the earliest dated review I verified. Their primary OpenReview pages returned a browser challenge, so their numbers come from the mirrored author abstracts. Code links identify artifacts, with no execution or independent reproduction.

```searches
searches:
  - query: "KV cache compression probe retrieval heads evidence position query visibility matched budget benchmark ranking"
    where: "arXiv, NeurIPS proceedings, OpenReview-indexed abstracts"
    hits: ["arXiv:2611.02230", "OpenReview:ZVWlmI6jIq", "arXiv:2607.11942"]
    open: "A probe can predict evidence survival at a given depth while failing to predict the ranking on a natural QA task."
  - query: "benchmark subset selection LLM ranking tinyBenchmarks IRT Kendall anchor benchmark compression distribution shift"
    where: "arXiv full texts, EMNLP, ICLR proceedings, author repositories"
    hits: ["arXiv:2609.12475", "arXiv:2607.09739", "arXiv:2605.25773"]
    open: "Published rank coefficients mostly compare distinct models. The cost of resolving close configurations within one task remains unverified."
  - query: "predict compressed LLM accuracy answer margin quantization pruning allocation"
    where: "OpenReview-indexed abstracts and review record"
    hits: ["OpenReview:34VlQmtqkM"]
    open: "Direct accuracy prediction exists for fixed answer choices. Transfer to long-context free generation remains unverified."
  - query: "KV compression abstention answerable evidence removal long context; quantization failure to stop repetition termination"
    where: "ACL Anthology, arXiv, author code links"
    hits: ["arXiv:2611.37751", "arXiv:2608.29934", "arXiv:2606.02011"]
    open: "The studies distinguish missing evidence, over-abstention and failure to close a reasoning trace. None establishes the cause of a Qasper abstention or a LongBench code restart."
  - query: "induction heads copy serial recall ablation; in-context learning label mapping function-vector heads"
    where: "arXiv full texts and cited ICL papers"
    hits: ["arXiv:2606.07560", "arXiv:2604.01094"]
    open: "Causal head ablations identify separate effects on ordered recall and rule-correct labels. Their ranking of compressed configurations is unverified."

refs:
  - {id: "arXiv:2611.37751", title: "RTAQ: Reasoning Termination Aware Quantization for Mixture of Experts Architectures", url: "https://arxiv.org/abs/2611.37751", checked: "2026-12-09"}
  - {id: "arXiv:2611.02230", title: "Who Should Score the Cache? Mid-Depth Layers Are the Best Judges of KV-Cache Eviction", url: "https://arxiv.org/abs/2611.02230", checked: "2026-12-09"}
  - {id: "OpenReview:ZVWlmI6jIq", title: "Retention Geometry: Where the Evidence Sits Decides How KV-Cache Compressors Rank", url: "https://openreview.net/forum?id=ZVWlmI6jIq", checked: "2026-12-09", readable_copy: "https://acceptodds.com/papers/iclr2027-32346"}
  - {id: "OpenReview:34VlQmtqkM", title: "Compress Locally, Predict Globally: Composable Margin Statistics for Estimating Compressed LLM Accuracy", url: "https://openreview.net/forum?id=34VlQmtqkM", checked: "2026-12-09", readable_copy: "https://acceptodds.com/papers/iclr2027-36262"}
  - {id: "arXiv:2609.12475", title: "Zipbench: Low-Cost Framework for Compressing Comprehensive Benchmarks of Large Language Models", url: "https://arxiv.org/html/2609.12475v1", checked: "2026-12-09", code: "https://github.com/MilkThink-Lab/ZipBench"}
  - {id: "arXiv:2608.29934", title: "Compression-Aware Abstention: Teaching LLMs to Refuse When KV-Compression Masks Remove Answer Evidence", url: "https://arxiv.org/html/2608.29934v1", checked: "2026-12-09", venue: "https://aclanthology.org/2026.groundlm-1.42/"}
  - {id: "arXiv:2607.11942", title: "How Query Visibility Changes KV-Cache Compression Rankings: A Matched-Budget Audit", url: "https://arxiv.org/abs/2607.11942", checked: "2026-12-09"}
  - {id: "arXiv:2607.09739", title: "Coresets Before Score Sets: Evaluation-Unsupervised Prompt Subset Selection for LLM Benchmarks", url: "https://arxiv.org/html/2607.09739v1", checked: "2026-12-09"}
  - {id: "arXiv:2606.02011", title: "Extreme Low-Bit Inference in Reasoning Models: Failure Modes and Targeted Recovery", url: "https://arxiv.org/abs/2606.02011", checked: "2026-12-09", code: "https://github.com/brain-lab-research/quantized-reasoning"}
  - {id: "arXiv:2606.07560", title: "Function-Vector Heads Are Two Populations: Writers and Cancellers in In-Context Learning", url: "https://arxiv.org/html/2606.07560v5", checked: "2026-12-09"}
  - {id: "arXiv:2605.25773", title: "Efficient Benchmarking Is Just Feature Selection and Multiple Regression", url: "https://arxiv.org/html/2605.25773v3", checked: "2026-12-09", code: "https://github.com/sambowyer/mrmr_eval"}
  - {id: "arXiv:2604.01094", title: "Temporal Dependencies in In-Context Learning: The Role of Induction Heads", url: "https://arxiv.org/html/2604.01094v1", checked: "2026-12-09"}

papers:
  - id: "arXiv:2611.37751"
    title: "RTAQ: Reasoning Termination Aware Quantization for Mixture of Experts Architectures"
    date: "2026-11"
    result: "Unclosed reasoning traces account for up to 47% of GPTQ errors. Roughly 2% of routed experts are consistently selected at the end-of-thinking position. At 2.0 mean bits per routed expert, RTAQ reports retaining 94–98% of full-precision long-reasoning performance."
    assumption: "A reasoning MoE has an explicit </think> transition, and expert routing can be observed around that transition."
    endpoint: "Fraction of errors with unclosed traces and task accuracy relative to BF16. The reported roughly 2× throughput is deployment throughput. Per-configuration scoring time and rank correlation were unverified."
    open: "Closing a reasoning segment, emitting EOS and ending a code completion are different decisions. Transfer to dense Qwen3-8B code restarts is untested here."
    contradicts: "The GPTQ comparison challenges attributing every wrong final answer to lost reasoning ability. The dense-Qwen loop-rescue paper below independently finds a related failure."
    passage: "Abstract, sentences reporting error attribution, expert routing and the 2.0-bit result."

  - id: "arXiv:2611.02230"
    title: "Who Should Score the Cache? Mid-Depth Layers Are the Best Judges of KV-Cache Eviction"
    date: "2026-11"
    result: "On 18 models with per-layer caches, retrieval accuracy peaked at 40–75% of model depth. The calibrated layer improved over each layer scoring its own cache on 16/18 models, significantly on 7. At tight budgets it beat per-head SnapKV by 18–43 accuracy points on five models."
    assumption: "The question is available at prefill, calibration answers are known and the diagnostic observes whether their tokens survive a top-k cut."
    endpoint: "Retrieval accuracy and probability of answer-token survival. After calibration, eviction uses the existing prefill with zero extra forward passes."
    open: "On LongBench open-book QA, no mid-depth layer beat the own-layer default. The paper supplies a direct failed transfer from the retrieval probe."
    contradicts: "Beats SnapKV’s per-head selection on the reported retrieval settings. Its own LongBench result limits that comparison."
    passage: "Abstract, paragraphs on answer survival, SnapKV and open-book QA."

  - id: "OpenReview:ZVWlmI6jIq"
    title: "Retention Geometry: Where the Evidence Sits Decides How KV-Cache Compressors Rank"
    date: "2026-10"
    result: "Across 692,960 scored answers, 1–8 of 15 published-method pairs per harder query-aware cell reversed order with evidence depth. A one-prefill retention probe predicted held-out methods’ depth-resolved accuracy at R² 0.47–0.77, versus 0.41–0.58 for depth-averaged retention."
    assumption: "Known evidence is moved within the same item. The grid spans three models, 8K–32K contexts, six matched cache budgets and up to 21 depths."
    endpoint: "Pairwise accuracy reversals and explained variance in accuracy by depth. R² is a regression statistic. The probe costs one prefill per probed input."
    open: "Most reversals involved an endpoint depth. None was certified on the 996 original RULER QA rows with observational depths. Weighting the controlled grid by a real task’s depth distribution failed to predict that task’s ranking."
    contradicts: "Depth-averaged retention loses predictive information on the controlled grid. The query-visibility audit identifies a further source of rank reversals that fixing depth alone cannot resolve."
    passage: "Mirrored author abstract, controlled-grid and natural-document results. Supplementary code and exact submission date unverified."

  - id: "OpenReview:34VlQmtqkM"
    title: "Compress Locally, Predict Globally: Composable Margin Statistics for Estimating Compressed LLM Accuracy"
    date: "2026-10"
    result: "In exhaustive MMLU quantization and pruning spaces, predicted accuracy had MAE 0.61–3.83 percentage points. Over five K2-Horizon-7B quantization spaces, mean MAE was 1.10 points, versus 1.55 for additive and 1.42 for multiplicative composition of block accuracies. The predictor selected the best measured allocation in the complete Gemma-31B quantization space."
    assumption: "Fixed competing answers, labeled reference examples, dense-model answer scores, and separably measured block effects whose margin changes can be composed in a Gaussian model."
    endpoint: "Accuracy MAE in percentage points and best-allocation recovery. Setup requires evaluations with one block compressed at a time. Subsequent candidate scoring uses cached statistics and requires zero assembled-candidate forward passes."
    open: "No verified per-task rank coefficient for joint W/KV/pruning, exact-copy suffixes or free generation. The composition assumption also places the method outside the charter’s admissible metric designs."
    contradicts: "Outperforms both scalar accuracy-composition baselines in the five-space comparison. MAE alone does not establish ordering of neighboring candidates."
    passage: "Mirrored author abstract, exhaustive MMLU and K2-Horizon comparisons. Primary PDF, exact submission date and full cost accounting unverified."

  - id: "arXiv:2609.12475"
    title: "Zipbench: Low-Cost Framework for Compressing Comprehensive Benchmarks of Large Language Models"
    date: "2026-09"
    result: "LongBench: 885/4,750 items gave Spearman ρ 0.99 and MAE 0.005. With 151 items, ρ was 0.97 and MAE 0.011. LongBench v2: 126/503 items gave ρ 0.97 and MAE 0.021."
    assumption: "Responses from anchor models, or reusable public item-level logs, are informative about held-out models. The method augments the anchor response patterns before selecting items."
    endpoint: "Rank correlation across held-out LLMs and MAE in benchmark score units, averaged over 100 random seeds. The tiny LongBench subset removes 96.8% of items. Table 2 lists build costs of $0 with public logs for LongBench and $670.7 for LongBench v2. These are construction costs."
    open: "The LongBench row pools tasks. It does not establish ranking on Qasper, TREC or code completion individually, or on close bit allocations. Item savings also leave token and GPU-time savings unspecified."
    contradicts: "Extends the tinyBenchmarks and metabench evidence to LongBench. No direct contradiction with either IRT result was verified."
    passage: "Table 2, LongBench and LongBench v2 rows, and the evaluation protocol immediately above the table."

  - id: "arXiv:2608.29934"
    title: "Compression-Aware Abstention: Teaching LLMs to Refuse When KV-Compression Masks Remove Answer Evidence"
    date: "2026-08"
    result: "A 10.1M-parameter adapter trained on about 2,600 MuSiQue two-hop examples reduced hallucinations by 97% relative to the base model under prompt truncation. At 80% retention, the corresponding trained variants achieved honest accuracy of 0.315 with actual compressed-cache decoding and 0.658 with prompt-style inference."
    assumption: "Survival of short annotated answer spans labels when answering is warranted. Controlled deletions distinguish response to evidence content from response to input length."
    endpoint: "Correct answering when evidence survives and correct abstention when it is removed. On 400 audited labels, agreement with an LLM sufficiency judge was 80%, Cohen’s κ 0.61. No configuration-ranking cost was verified."
    open: "Answer text can survive after a necessary bridge fact is lost. A rule using only retention ratio beat both adapters on aggregate honest accuracy because the answerability mix varies with retention."
    contradicts: "Prompt-only abstention over-abstained on answerable high-retention cases. The actual-cache result also qualifies the much stronger headline from prompt truncation."
    passage: "Abstract and Limitations, especially the paragraphs on aggregate accuracy, compressed-cache decoding and answer-span labels."

  - id: "arXiv:2607.11942"
    title: "How Query Visibility Changes KV-Cache Compression Rankings: A Matched-Budget Audit"
    date: "2026-07"
    result: "With the query hidden at compression, KeyDiff beat the strongest of three trivial baselines in 31/36 cells. SnapKV scored 0.066 below keeping the start and recent window on average. The query-aware versus query-agnostic score gap was 0.198 for SnapKV and 0.011 for KeyDiff."
    assumption: "Paired inputs, cache budgets and decoding. The main ranking comparison restricts methods to a common attention backend. SnapKV can see the question in its 64-token observation window under the query-aware protocol."
    endpoint: "Paired differences in normalized task score. Cost of the audit was 144,300 RULER-8192 and 40,800 LongBench evaluations on three 7–9B models."
    open: "The audit measures actual method ordering. It does not establish a cheaper proxy for that ordering. A backend change alone shifted pooled RULER accuracy by 0.221, limiting the H2O comparison."
    contradicts: "Reverses the practical comparison with SnapKV when a document cache must be built before the question arrives. This qualifies extrapolation from SnapKV’s query-visible evaluation."
    passage: "Abstract and §§6.2–6.3 on backend and tokenizer controls."

  - id: "arXiv:2607.09739"
    title: "Coresets Before Score Sets: Evaluation-Unsupervised Prompt Subset Selection for LLM Benchmarks"
    date: "2026-07"
    result: "Across subset budgets of 70–200 prompts, facility-location selection on text embeddings achieved mean method rank 1.1, versus 1.8 for the strongest rival, covariance-kernel determinantal point selection, and 2.4 for clustering. Evaluation covered 18 frontier models, 35 benchmarks and 61,498 prompts."
    assumption: "Semantic coverage in a frozen prompt embedding space captures redundant evaluation information. Subset construction uses no candidate-model outcomes."
    endpoint: "The 1.1 figure ranks subset-selection algorithms by score-reconstruction error across budgets. It is not a Spearman or Kendall coefficient for model rankings. Target-model cost is 70–200 selected prompt evaluations plus amortized embedding and selection cost."
    open: "Benchmarks are pooled across five capability categories. Semantic similarity alone does not identify which items change under compression. The reference response matrix had 4.29% missing entries, which the authors imputed."
    contradicts: "Beats response-based clustering and embedding-based diversity baselines on this pooled reconstruction objective. A head-to-head against ZipBench on matched LongBench items was unverified."
    passage: "§3.2 on missing responses and §4.3, Figure 1 and Table 1 on subset budgets and method ranks."

  - id: "arXiv:2606.02011"
    title: "Extreme Low-Bit Inference in Reasoning Models: Failure Modes and Targeted Recovery"
    date: "2026-06"
    result: "On MATH-500, loop detection and rescue raised 2-bit Qwen3-8B accuracy from 17.2% to 74.2%. On Qwen3-32B, FP16 planning plus loop rescue raised accuracy from 65.0% to 87.2%."
    assumption: "A generated trace can contain a usable answer before reporting it. Rescue can commit to that answer or invoke FP16 fallback."
    endpoint: "Final answer accuracy after an intervention on decoding. The detector observes generated tokens, and some paths incur additional full-precision work."
    open: "This does not isolate how much of the recovery comes from recognizing a stop decision versus using FP16 fallback. No teacher-forced predictor of LongBench code restarts or configuration rank was verified."
    contradicts: "Qualifies an interpretation of low 2-bit final accuracy as loss of the ability to reach an answer. RTAQ provides related evidence for explicit thinking-token transitions in MoEs."
    passage: "Abstract, failure classes, rescue definition and MATH-500 results."

  - id: "arXiv:2606.07560"
    title: "Function-Vector Heads Are Two Populations: Writers and Cancellers in In-Context Learning"
    date: "2026-05"
    result: "Across two synthetic rule families and three Pythia sizes, ablating heads that suppress the rule-correct label increased held-out accuracy by 2.4–6.8 percentage points in all six settings. Permuting source values while keeping attention fixed removed 52–83% of the most suppressive head’s negative attribution."
    assumption: "The demonstration-defined rule and correct binary label are known. Candidate heads are selected by sensitivity to demonstration labels and tested on held-out prompts."
    endpoint: "Change in correct-label accuracy and signed logit attribution. Head identification and causal verification require intervention passes. No per-configuration screening time was verified."
    open: "Heads that suppressed the correct label on one rule task could support the correct answer on antonyms. The paper does not identify the driver of a TREC or Banking77 class error."
    contradicts: "Qualifies a magnitude-only reading of function-vector heads. Two heads with large label effects can push the decision in opposite directions."
    passage: "v5 abstract, main results on source-value permutation, and Appendix D on task transfer. The arXiv record gives 25 May as first submission."

  - id: "arXiv:2605.25773"
    title: "Efficient Benchmarking Is Just Feature Selection and Multiple Regression"
    date: "2026-05"
    result: "With 30 or 50 source models and 10% binary-score subsets, mRMR plus polynomial kernel ridge led on error and rank correlation in Figure 2. In the continuous-score comparison, regression on AnchorPoints won at 10% and 15%. On ARC-Challenge, Figure 5 reports training RMSE of 0.006 versus 0.020 for gp-IRT and 0.081 for original AnchorPoints."
    assumption: "Item-level scores from source models span the performance range of future models. Feature selection and score prediction are fitted separately."
    endpoint: "Held-out Spearman ρ, Kendall τ and score error. The quoted ARC-Challenge values are training RMSE. Figure 1 uses 5% of items with 30 source models for binary scores or 15 for pass@k. Exact held-out rank coefficients were unverified."
    open: "Very small source-model pools weaken mRMR. Predictions regress toward the middle at the floor and ceiling. The study does not establish resolution among near-tied compression variants."
    contradicts: "Original gp-IRT and weighted-mean AnchorPoints are beaten in reported settings, but AnchorPoints with a refitted predictor wins a continuous-score comparison. Item selection alone does not explain the improvement."
    passage: "Figures 1–2 and 4–5, §4 on extrapolation, Appendix D on setup."

  - id: "arXiv:2604.01094"
    title: "Temporal Dependencies in In-Context Learning: The Role of Induction Heads"
    date: "2026-04"
    result: "On Llama-3.1-8B-Instruct, ablating 50 high-induction heads reduced conditional probability of the next recalled item being the original successor from 0.98 to 0.28. Ablating 50 random heads gave 0.90. Differences became apparent from about 10 ablated heads."
    assumption: "Ordered recall is scored explicitly. A separate diagnostic uses 500 shuffled tokens followed by a repeated cue, so the correct successor and its logit are known."
    endpoint: "Conditional recall probability at lag +1 on the prompted task. The short diagnostic reads one next-token distribution per input. The published lag curves average 5,000 permutations."
    open: "Mistral and Gemma did not reliably learn the prompted serial-recall task. The endpoint does not establish exact match of a multi-token JSON value or class identity in semantic ICL."
    contradicts: "Beats matched random-head ablation for ordered recall. The cited abstractive-ICL literature finds that broader few-shot behavior can emerge with substantially reduced copying, so the findings apply to different tasks."
    passage: "§§3.2–3.4, Figure 5, Table A4 and §5."
```

Two older comparisons clarify how demanding the missing rank result is. *tinyBenchmarks* estimated MMLU performance with 100 curated examples out of roughly 14,000. *metabench* used responses from over 5,000 models to reduce six benchmarks to under 3% of their combined size. It reported 1.24% average per-benchmark RMSE and 0.58% total-score RMSE. Its much-cited ρ = 0.94 links a shared latent ability to the **total** score. None of these coefficients measures agreement on the small, sometimes opposing, per-task changes produced by compression. [tinyBenchmarks](https://arxiv.org/abs/2402.14992) · [metabench, ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4ebc26584810a189ef1e4f173aba4319-Abstract-Conference.html)

For the charter’s specific failure cases, ordered successor recall has a matched causal ablation, evidence-dependent abstention has both a controlled-deletion experiment and an actual-cache failure case, and rule-correct label selection has a signed head intervention. The retrieved work provides weaker coverage for **MS MARCO document reranking, individual KILT tasks, and code-completion termination**. I could not verify a cheap signal for any of those three with a published per-task rank coefficient across compressed configurations. [Serial recall](https://arxiv.org/html/2604.01094v1) · [Compression-aware abstention, limitations](https://arxiv.org/html/2608.29934v1) · [Function-vector interventions](https://arxiv.org/html/2606.07560v5)