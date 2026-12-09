**Eleven new papers.** The closest evidence for task-aware acquisition comes from MOSAIC. Its search proposes the next allocation using the predicted probability that it lies on the frontier of cache budget and task score. It runs separately for each task category, and the authors used the same LongBench and RULER examples to select and score the winners. TASA provides complementary evidence for weights. On Llama-3-8B, the layer ranking under 3-bit perturbations had Kendall correlations of −0.08 between perplexity and GSM8K sensitivity and −0.20 between perplexity and ARC-Challenge sensitivity. Neither paper establishes prospective selection on fresh verdict items under a joint weight-and-KV byte cap. [MOSAIC §§3.1–3.3](https://arxiv.org/html/2610.25431), [TASA Table 1 and §4.2](https://arxiv.org/html/2607.00908)

**The strongest equal-cost control narrows the explanation for structured search.** Anand gave tournament search and repaired random search the same byte ceiling, initialization, repair rule, and 500 distinct evaluations per run. Repair continued promoting matrices until no single upgrade fit. Tournament improved held-out next-token loss in all ten seeds on both corpora, while random returned uniform 4-bit in every seed. On ARC-Challenge, the selected tournament model gained 18 answers and lost 25 relative to uniform. This establishes that a search advantage can survive a shared cap-filling rule and disappear on a decision endpoint. I found no study that measured the sampling probability of winning precision profiles and separately controlled byte slack, profile frequency, and evaluation cost to explain an **MCKP** advantage. [Equal-byte study §§5, 8.2–9](https://arxiv.org/pdf/2611.28318)

The records are ordered by first arXiv posting. “Points” means absolute percentage points where the endpoint is a percentage. The code links identify public or author-reported artifacts. I did not execute code or independently reproduce the measurements.

```yaml
searches:
  - query: "LLM quantization precision allocation Pareto evolutionary November December 2026 mixed precision task evaluation random search byte knapsack slack profile rarity equal evaluations"
    where: "Web search of arXiv, proceedings, and indexed full text"
    hits: ["arXiv:2611.28318", "arXiv:2608.30564"]
    open: "The equal-byte experiment reports a selected precision profile and search trajectories. It does not estimate that profile's probability under repaired sampling."
  - query: "mixed precision weights KV cache joint allocation layer search LLM 2026 long context KVTuner GEAR github benchmark task Pareto search"
    where: "arXiv, ACL Anthology, PMLR"
    hits: ["arXiv:2611.10096", "arXiv:2610.25431", "arXiv:2512.01953"]
    open: "The papers use different resource units: packed KV bytes, retained token slots, and total peak inference memory."
  - query: "task-aware Pareto front multiple downstream task objectives acquisition mixed precision quantization LLM TPE per-task scores Pareto LLM benchmark accuracy bit allocation 2026 December"
    where: "arXiv, workshop papers, and cited comparisons"
    hits: ["arXiv:2607.00908", "arXiv:2511.06516"]
    open: "Found separate task-conditioned allocations and a weighted combination of task sensitivities. A joint frontier over held-out benchmark decisions was unverified."
  - query: "2026 LLM mixed precision quantization allocation search Pareto task-aware mixed precision knapsack layer weights Bayesian optimization"
    where: "arXiv, ACL Anthology, NeurIPS proceedings, and linked implementations"
    hits: ["arXiv:2609.25916", "arXiv:2608.30564", "arXiv:2607.23047", "arXiv:2509.12019"]
    open: "Frontiers commonly use a quality proxy and a resource objective. Several papers report downstream decisions only after search."
  - query: "EvolKV Evolutionary KV Cache Optimization arxiv EvoPress BitStack LLM quantization"
    where: "arXiv and ACL Anthology, following rival methods"
    hits: ["arXiv:2509.08315", "arXiv:2410.14649", "arXiv:2410.23918"]
    open: "The two 2024 papers are rival references outside the survey window."
  - query: '"knapsack" "random search" mixed precision quantization LLM budget slack uniform feasible allocations rarity equal evaluations'
    where: "Web search across quantization and combinatorial optimization"
    hits: []
    open: "No direct LLM MCKP experiment isolating cap proximity from precision-profile rarity at matched evaluation count was verified."

refs:
  - {id: "arXiv:2611.28318", title: &equal "Selection Policies for Equal-Byte Mixed-Precision Quantization of Small Language Models", url: "https://arxiv.org/pdf/2611.28318", checked: "2026-12-09"}
  - {id: "arXiv:2611.10096", title: &comix "Coordinated Mixed-Precision KV Cache Quantization for Efficient LLM-based Multi-agent Systems", url: "https://arxiv.org/html/2611.10096", checked: "2026-12-09"}
  - {id: "arXiv:2610.25431", title: &mosaic "MOSAIC: Multi-Objective Search for Allocating Inference Cache Across LLM Decoder Layers", url: "https://arxiv.org/html/2610.25431", checked: "2026-12-09"}
  - {id: "arXiv:2609.25916", title: &casa "Beyond Scalar Sensitivity: Activation-Aware Mixed-Precision LLM Quantization with Cross-Layer Refinement", url: "https://arxiv.org/html/2609.25916", checked: "2026-12-09"}
  - {id: "arXiv:2608.30564", title: &qstrata "Q-Strata: Hierarchical Bit Allocation for Mixed-Precision Quantization of Mixture-of-Experts LLMs", url: "https://arxiv.org/html/2608.30564", checked: "2026-12-09"}
  - {id: "arXiv:2607.23047", title: &mix "MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models", url: "https://arxiv.org/html/2607.23047", checked: "2026-12-09"}
  - {id: "arXiv:2607.00908", title: &tasa "Beyond Activation Alignment:The Alignment-Diversity Tradeoff in Task-Aware LLM Quantization", url: "https://arxiv.org/html/2607.00908", checked: "2026-12-09"}
  - {id: "arXiv:2512.01953", title: &kvp "KV Pareto: Systems-Level Optimization of KV Cache and Model Compression for Long Context Inference", url: "https://arxiv.org/html/2512.01953", checked: "2026-12-09"}
  - {id: "arXiv:2511.06516", title: &taq "You Had One Job: Per-Task Quantization Using LLMs' Hidden Representations", url: "https://arxiv.org/html/2511.06516v4", checked: "2026-12-09"}
  - {id: "arXiv:2509.12019", title: &amq "AMQ: Enabling AutoML for Mixed-precision Weight-Only Quantization of Large Language Models", url: "https://arxiv.org/html/2509.12019", checked: "2026-12-09"}
  - {id: "arXiv:2509.08315", title: &evol "EvolKV: Evolutionary KV Cache Compression for LLM Inference", url: "https://arxiv.org/html/2509.08315", checked: "2026-12-09"}

papers:
  - id: "arXiv:2611.28318"
    title: *equal
    date: "2026-11"
    result: "On Qwen3-1.7B, binary tournament reduced held-out next-token NLL relative to uniform 4-bit by 0.0616 on AG News and 0.0152 on IMDb, averaged over 10 paired seeds. The representative assigned 11 matrices to 2 bits, 170 to 4, and 15 to 8."
    assumption: "MLX affine weight quantization. Each arm received 500 distinct evaluations per seed. The repair rule randomly demoted matrices until feasible, then randomly promoted while any single upgrade fit."
    endpoint: "Held-out next-token NLL at identical parameter storage. On 400 ARC-Challenge questions, tournament scored 156/400 versus 163/400 for uniform and repaired random, paired McNemar p=0.36."
    open: "One representative per arm received the ARC test. Repair changes the distribution of reachable profiles. The study gives neither a profile frequency under that distribution nor an MCKP arm."
    contradicts: "The paper's own ARC result rules out reading its NLL win as demonstrated task-accuracy improvement. Its direct rivals were Alternis selection and repaired random. EvoPress is a cited evolutionary predecessor, with no head-to-head result established here."
    passage: "Repair procedure, §§8.2–8.5 and §9."

  - id: "arXiv:2611.10096"
    title: *comix
    date: "2026-11"
    result: "At average 3-bit KV on Gemma-4-31B-it, CoMixKV averaged 68.35% across four benchmarks versus 67.76% for TurboQuant. The per-task comparison included a tie on AIME25 at 90.00% and a loss on GPQA, 84.85% versus 85.86%."
    assumption: "Simultaneously resident agent caches. The controller pairs low- and high-precision layers of equal block size within an invocation. It charges packed codes, scales, offsets, native states, and observation storage. A chosen width applies to newly sealed blocks."
    endpoint: "Task accuracy in percent and a physical-byte reservation checked each allocation round. Separately, Qwen3-32B used 32.08% less peak KV memory and ran 1.38× faster than FullKV."
    open: "Recent-window attention error estimates future block sensitivity. The paper explicitly limits its error bound to the observed window. Agent task outcomes do not enter allocation."
    contradicts: "The mean favors CoMixKV over TurboQuant in this setting. The task-wise reversal on GPQA limits any claim of per-task dominance."
    passage: "§§4.1–4.3, especially Eqs. 14–15, and the main average-3-bit results table."

  - id: "arXiv:2610.25431"
    title: *mosaic
    date: "2026-10"
    result: "MOSAIC beat uniform allocation in 146/154 reported task–method–budget settings. Against EvolKV it scored higher in 5/6 comparisons using one quarter as many evaluations and 18% fewer GPU-hours per budget."
    assumption: "The archive is ranked by task score and mean retained tokens per layer. An MLP learns to recognize the nondominated configurations. Differential evolution proposes the configuration with the highest predicted probability of membership. The fixed-budget decoder rounds and redistributes slots to reach the requested total."
    endpoint: "RULER string-match accuracy, QA F1, summarization ROUGE-L, and code edit similarity. Each LongBench search uses a category mean. The resource unit is retained KV token slots per layer."
    open: "Stage 2 selects the winning profile on full test data. The reported RULER and LongBench comparisons reuse examples for selection and scoring. The study varies eviction budgets at fixed precision."
    contradicts: "Directly improves on EvolKV in five reported comparisons, with a particularly important qualification: the fourfold reduction in evaluation count corresponds to an 18% GPU-hour reduction."
    passage: "§§3.1–3.3, Table 1, and Appendix D on search cost."

  - id: "arXiv:2609.25916"
    title: *casa
    date: "2026-09"
    result: "At 2.25 bits/weight on Qwen3-8B, Q-Palette, activation-aware MCKP alone, and MCKP plus paired refinement scored 20.19, 14.63, and 13.63 WikiText-2 PPL. Six-task mean accuracies were 34.3%, 39.7%, and 40.8%, respectively."
    assumption: "Stage 2 starts from the Stage 1 knapsack allocation. Each move pairs one upgrade with one downgrade subject to the budget. Search evaluates up to 100 candidates per round for up to 20 rounds on C4 calibration loss. GPTQ group size is 128."
    endpoint: "Average bits per weight, WikiText-2 perplexity, and six-task mean accuracy. A packed joint W/KV byte cap was unverified."
    open: "On Llama-2-7B at 2.25 bits/weight, adding refinement worsened PPL from 11.01 to 11.19 while mean accuracy rose from 42.1% to 42.7%. The experiment does not isolate the benefit of swaps from an independent initialization at matched search cost."
    contradicts: "Outperforms the paper's GPTQ reimplementation of scalar-proxy Q-Palette in the cited Qwen row. The original Q-Palette uses condensed quantizers, so this comparison concerns its allocator under a substituted backend."
    passage: "§4.2, §5 setup, Table 2, and the appendix on unsuccessful single-stage optimization."

  - id: "arXiv:2608.30564"
    title: *qstrata
    date: "2026-08"
    result: "At 2.0 average bits on Qwen1.5-MoE, Q-Strata reached 41.6% MMLU and 6.0% GSM8K. MxMoE reached 34.4% and 4.1%, and uniform GPTQ reached 25.6% and 0.0%."
    assumption: "A cheap proxy retains a frontier of assignments inside each MoE block. The outer search chooses one cached profile per block and scores the assembled model. Any candidate discarded inside a block is unavailable to that search."
    endpoint: "WikiText-2 PPL for the principal comparison, five-shot task accuracy for downstream checks. On DeepSeek-V2-Lite at 2.00 bits, Q-Strata and GEMQ both occupied 5.5 GB and decoded at 172.0 and 173.9 tokens/s, respectively, on one H100."
    open: "On DeepSeek-V2-Lite, GSM8K was 8.1% versus 8.4% for MxMoE, within one reported standard error. The cached frontier represents a within-block proxy and budget; downstream tasks are evaluated after selection."
    contradicts: "Improves on GEMQ and MxMoE on the authors' low-bit perplexity comparison. The GSM8K and throughput rows delimit that result."
    passage: "EMNLP 2026 paper, main low-bit comparison, Tables 9 and 15."
    code: "https://github.com/snu-mllab/Q-Strata"

  - id: "arXiv:2607.23047"
    title: *mix
    date: "2026-07"
    result: "In the December 1 revision, at a 1.25 GB weight budget on Llama-3.2-3B with AWQ, MixQuant obtained 10.70 WikiText perplexity and 55.6% mean accuracy. HAWQ-v2 scoring with ILP gave 12.43 and 47.8%. Fisher scoring with the same ILP gave 12.55 and 48.5%."
    assumption: "Offline calibration measures layer distortion under sampled upstream precision assignments and calibrates quantizers on allocator-produced plans. A greedy pass serves each deployment budget."
    endpoint: "Weight memory in GB, word perplexity, and mean downstream accuracy in percent. Table 2 also gives individual task and MMLU-category scores."
    open: "The authors report that greedy allocation matches their ILP. Their headline comparison changes sensitivity estimation and calibration as well as allocation. It cannot assign the quality gain to solver choice or cap utilization."
    contradicts: "The controlled full-precision-context sensitivity tables and the published CoopQ allocation lose in the cited row. This supports an effect of calibration context, without establishing an equal-evaluation search advantage."
    passage: "Tables 1–4 and the baselines and allocator comparisons in the December revision."

  - id: "arXiv:2607.00908"
    title: *tasa
    date: "2026-07"
    result: "For Llama-3-8B, Kendall τ between per-layer W3 perplexity sensitivity and GSM8K sensitivity was −0.08. For perplexity versus ARC-Challenge it was −0.20. The corresponding Qwen2.5-7B values were 0.02 and 0.38. The authors report a GSM8K gain above 20 points on Llama-3-8B for 3.5-bit TASA over their strongest W3 baseline."
    assumption: "The allocator measures each layer at candidate precision with other layers at FP16, combines perplexity and task-specific sensitivity terms, and solves the budgeted allocation. Calibration also changes the mixture of general and task data."
    endpoint: "Layer-rank correlation, average weight precision, and downstream task accuracy. The 3.5-bit versus W3 headline uses different precision budgets."
    open: "The rank correlations apply to isolated layer perturbations. They do not establish ranking agreement for complete, mixed-precision models. Appendix D identifies differing prompting and evaluation protocols in the TaCQ comparison."
    contradicts: "Table 1 challenges using perplexity as a universal ordering of task sensitivity. TaCQ retains stronger reported task-specialized results in some settings, but the protocols prevent a numerical head-to-head conclusion."
    passage: "Table 1, §4.2 Eq. 4, §5, and Appendix D's evaluation-protocol caveat."
    code: "https://github.com/WangFei-2019/TASA (author-reported link; repository contents unverified)"

  - id: "arXiv:2512.01953"
    title: *kvp
    date: "2025-12"
    result: "At 10K context the measured systems frontiers saved 68–78% of total memory with a reported 1–3% task-score drop. With 4-bit AWQ weights, the selected cache format was K4/V4 for Qwen2.5-3B and K8/V8 for Qwen2.5-7B."
    assumption: "The sweep combines chunked prefill, weight precision, and K/V precision and granularity. The main frontier fixes chunk size and uses round-to-nearest KV quantization."
    endpoint: "Measured total inference memory and HotpotQA/Qasper scores at 10K. Additional checks included needle retrieval, GSM8K, MMLU, and contexts up to 128K."
    open: "The authors identify chunk size as consequential at 128K. They leave layer-specific adaptive quantization and latency outside the main frontier. Their proposed smoothing explanation for a Qasper improvement remains a hypothesis."
    contradicts: "The model-specific winners limit transfer of any single K/V profile. No matched-cost head-to-head with a layerwise search such as KVTuner was verified."
    passage: "Figure 2, §§6.1–6.2, Table 1, and Limitations. EACL 2026 Industry Track."

  - id: "arXiv:2511.06516"
    title: *taq
    date: "2025-11"
    result: "In v4, one mixed-task TAQ-IS allocation on Qwen2.5-7B beat three separately calibrated allocations. CodeMMLU exact match rose from 47.22% to 49.61%, MMLU-Pro from 33.35% to 34.28%, and TriviaQA from 12.55% to 17.09%."
    assumption: "512 unlabeled calibration prompts and 2,048 evaluation items in the mixed-task comparison. TAQ-IS estimates layer importance from hidden activation information and stability. TAQ-O is a separate label-informed diagnostic."
    endpoint: "Per-task exact match in percentage points, with quantized weight size in GB elsewhere in the paper. Across its wider model/task grid, the authors report that 87.5% of layer assignments stayed the same across calibration tasks."
    open: "Table 9 reports one mixed-pool comparison on one backbone. Main comparisons with SliM-LLM use different realized precision budgets. The work does not give a frequency for these profiles under random feasible sampling."
    contradicts: "The study's own three single-task runs lose to pooled calibration. That qualifies the claim that specializing the calibration distribution always improves the corresponding decision endpoint."
    passage: "§5 comparison regimes and Appendix D.2, Table 9. ICML 2026 AdaptFM workshop version."

  - id: "arXiv:2509.12019"
    title: *amq
    date: "2025-09"
    result: "At the reported 3-bit, 3,009 MB point on Mistral-7B-v0.3, AMQ scored 53.57% on MMLU and 16.00% on GSM8K, versus BitStack's 44.87% and 10.70%."
    assumption: "AMQ assembles candidates from precomputed low-bit layer weights. A radial-basis-function predictor learns from measured logit JSD and guides NSGA-II. Exact transfer of a proxy frontier requires preservation of candidate ordering."
    endpoint: "Weight memory in MB and five-shot benchmark scores. The quality label acquired during search is JSD to the reference model."
    open: "The paper tests proxy transfer on sampled frontier points. The reported benchmark wins do not establish that the predictor can order candidates by a particular task's answer, copy, or termination decisions."
    contradicts: "Beats BitStack on both tasks in the cited memory row. This is evidence for the resulting weight allocation; per-task acquisition was outside the experiment."
    passage: "§§3.3–3.5, Figure 6, and Table 2. EMNLP 2025."
    code: "https://github.com/dlwns147/amq"

  - id: "arXiv:2509.08315"
    title: *evol
    date: "2025-09"
    result: "EvolKV reports up to 7 points higher GSM8K accuracy than its strongest heuristic baseline at a target of 128 retained KV tokens per layer. On code completion, a learned allocation exceeded the full-cache score using 1.5% of the original cache budget."
    assumption: "Each evolutionary step varies a contiguous group while the other groups are fixed. Fitness multiplies downstream task score by a cache-efficiency factor. Eq. 2 assigns a finite penalty to over-budget candidates. The group-size analysis uses 30 optimization samples and 32-layer models."
    endpoint: "Average retained tokens per layer, GSM8K accuracy, and task-specific LongBench metrics including code completion. The resource objective is a soft token-budget target."
    open: "Eight-layer groups performed best in the reported group-size study. The authors flag overfitting to the small optimization sample. A strict physical-byte ceiling and joint weight/KV precision choices were untested."
    contradicts: "Its gains over heuristic eviction are compatible with the later MOSAIC result. MOSAIC surpassed EvolKV in five of six direct comparisons with a joint layer search."
    passage: "Eq. 2, Algorithm 1, main benchmark results, and Appendix C.1. Findings of EMNLP 2025."
```

The rival papers matter for interpreting which component changed. CASA substituted a GPTQ backend for Q-Palette’s condensed quantizers. Q-Strata compared against a global expert allocator that explicitly models router shifts. MixQuant compared against CoopQ’s interaction-aware layer scoring. AMQ compared against BitStack, which changes memory by adding or removing weight components. An advantage over one of these methods does not by itself identify search structure as the cause. [Q-Palette](https://proceedings.neurips.cc/paper_files/paper/2025/hash/10df8641edc837ca49360d5fb1d182f0-Abstract-Conference.html), [GEMQ](https://proceedings.mlr.press/v306/deng26t.html), [CoopQ](https://aclanthology.org/2026.findings-acl.373/), [BitStack](https://arxiv.org/abs/2410.23918)

For task-aware rivals, TaCQ directly uses task gradients to protect selected weights and reports recovering 96% of full-precision Llama-3-8B-Instruct MMLU performance at 3.1 bits. KVTuner supplies a layerwise mixed-precision KV comparator for the systems-level KV Pareto sweep. EvoPress supplies the evolutionary weight-compression precedent for the equal-byte study. Of those comparisons, the cleanest evidence about **decision accuracy at equal search allowance** remains Anand’s paired ARC result, including its 18 gains and 25 losses. [TaCQ](https://arxiv.org/abs/2504.07389), [KVTuner](https://proceedings.mlr.press/v267/li25dd.html), [EvoPress](https://arxiv.org/abs/2410.14649), [equal-byte study §8.4](https://arxiv.org/pdf/2611.28318)