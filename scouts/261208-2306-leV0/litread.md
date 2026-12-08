**The clearest evidence for T-1 is a reversal between two retrieval benchmarks.** At a 512-entry cache budget, AlignKV recovered 116 of 128 exact strings, ahead of a LookaheadKV reimplementation at 108. On RULER-Test, LookaheadKV led 85.34 to 84.89. A second study localized a related failure inside the generated answer. The compressed model copied an average of 10.84 correct prefix tokens before diverging. Fetching the next source positions raised that to 28.86, against 31.25 with the full cache. These measurements distinguish finding a record from finishing its value. [AlignKV §§4.2–4.3](https://arxiv.org/html/2612.01782v1) · [KVFetch §§4.2–4.4](https://arxiv.org/html/2610.08811v1)

**The evidence for predicting whole-configuration rankings is thinner.** AMQ reports Spearman ρ = 0.998 for a learned predictor of its search objective on Llama-3.1-8B. TASA reports Kendall τ near zero between perplexity-based and reasoning-based **layer** rankings. KVDiagnosis reports AUROC 0.684–0.871 for distinguishing individual failed runs from successful ones. Each statistic answers a different question. Across the 13 papers below, I found no verified per-benchmark rank correlations for fresh, equal-memory configurations that jointly vary weight precision, KV precision, and pruning, paired with the scoring cost per configuration. [AMQ, Appendix E and Table 11](https://aclanthology.org/2025.emnlp-main.1799.pdf#page=14) · [TASA §3.1](https://arxiv.org/html/2607.00908v1) · [KVDiagnosis](https://arxiv.org/html/2608.09412v1)

Three distinctions matter for interpreting the project’s existing outputs. SQuAD2 has direct evidence on quantization-induced **answerability decisions**, measured by scoring two supplied options. I found no corresponding measurement of free-generation Qasper abstentions. The ICL evidence distinguishes label-word preference from class accuracy, but I could not verify a compression study with paired class and label-word transitions on TREC or Banking77. For summarization, the papers measure ROUGE and recall of KV positions used during decoding. I could not verify generated-summary coverage of individually annotated source facts, or a study that partitions compressed JSON retrieval errors into suffix corruption and valid values copied from another record. [DPQ, Table 2 and evaluation protocol](https://arxiv.org/html/2608.21019v1) · [Label Collapse, Figs. 8–9](https://arxiv.org/html/2610.16839v1) · [Lookahead Q-Cache, Fig. 2](https://aclanthology.org/2025.emnlp-main.1732.pdf#page=3) · [Serving benchmark, Table 2](https://arxiv.org/html/2607.05399v1)

The map uses first-submission dates where available. Lookahead Q-Cache qualifies through its November 2025 EMNLP publication, with its earlier preprint date recorded. All numbers are author-reported. I checked paper passages and public repository documentation without running code or writing files.

```yaml
searches:
  - query: "KV cache compression failure modes retrieval exact copying summarization benchmark attention pruning evaluation"
    where: "arXiv, ACL Anthology, conference papers"
    hits: ["arXiv:2608.09412 KVDiagnosis", "arXiv:2607.11942 How Query Visibility Changes KV-Cache Compression Rankings", "arXiv:2607.05399 Benchmarking KV-Cache Optimizations"]
    open: "Paired failure diagnostics are available. Per-configuration rankings against each task and factual coverage of generated summaries remain unverified."
  - query: "KV cache quantization wrong retrieved value distractor digit needle copy errors key value swapping exact match quantization"
    where: "arXiv, ACL Anthology, cited retrieval experiments"
    hits: ["arXiv:2612.02036 SealKV", "arXiv:2612.01782 AlignKV", "arXiv:2610.11245 Read What Matters", "arXiv:2610.08811 KVFetch", "arXiv:2609.33759 Positions Are Not Facts"]
    open: "Exact-span recovery, correct-prefix length, passkey hits, and unit loss are measured. Wrong-record swap rates remain unverified."
  - query: "quantization large language models abstention unanswerable calibration selective prediction weight quantization classification label flips"
    where: "arXiv, EMNLP Findings, appendices"
    hits: ["arXiv:2608.21019 Target-Aware Calibration Data Selection"]
    open: "The strongest answerability study scores two alternatives. A literal generated abstention on Qasper is a different endpoint."
  - query: "quantization in-context learning classification label bias demonstrations TREC"
    where: "arXiv, citation follow-up on label collapse and contextual calibration"
    hits: ["arXiv:2610.16839 Label Collapse in Diffusion Language Model In-Context Learning"]
    open: "Direct label-word controls exist. The recent controlled study does not vary compression."
  - query: "quantization reasoning models premature termination EOS token generation length weight quantization overthinking"
    where: "arXiv, method comparisons and ablations"
    hits: ["arXiv:2611.37751 RTAQ", "arXiv:2606.25519 Quantization Inflates Reasoning"]
    open: "Reasoning-token inflation and failure to emit the end-of-thinking marker are separately measurable. Neither establishes the cause of a code restart."
  - query: "mixed precision quantization LLM configurations proxy rank correlation downstream accuracy Spearman Kendall quality predictor"
    where: "arXiv, EMNLP proceedings, AMQ public repository"
    hits: ["arXiv:2607.00908 Beyond Activation Alignment", "arXiv:2509.12019 AMQ"]
    open: "Layer rank, search-objective rank, and downstream accuracy are reported at different levels."
  - query: "KV cache compression summarization coverage source facts GovReport response query recall eviction"
    where: "ACL Anthology, arXiv, paper figures and tables"
    hits: ["ACL:2025.emnlp-main.1732 Lookahead Q-Cache", "arXiv:2607.05399 Benchmarking KV-Cache Optimizations"]
    open: "The verified endpoints are recall of cache positions and reference-summary overlap. Neither counts omitted source facts."

refs:
  - {id: "arXiv:2612.02036", title: &seal "SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference", url: "https://arxiv.org/html/2612.02036v1", checked: "2026-12-08"}
  - {id: "arXiv:2612.01782", title: &align "AlignKV: Exact Evidence Recovery via Future-Use Distillation and Block-Aligned KV Selection", url: "https://arxiv.org/html/2612.01782v1", checked: "2026-12-08"}
  - {id: "arXiv:2611.37751", title: &rtaq "RTAQ: Reasoning Termination Aware Quantization for Mixture of Experts Architectures", url: "https://arxiv.org/abs/2611.37751", checked: "2026-12-08"}
  - {id: "arXiv:2610.16839", title: &labels "Label Collapse in Diffusion Language Model In-Context Learning", url: "https://arxiv.org/html/2610.16839v1", checked: "2026-12-08"}
  - {id: "arXiv:2610.11245", title: &readkv "Read What Matters: Query-Adaptive Quantization for KV Caches", url: "https://arxiv.org/html/2610.11245v1", checked: "2026-12-08"}
  - {id: "arXiv:2609.33759", title: &positions "Positions Are Not Facts: The Mismatch Between KV Caches and Memory", url: "https://arxiv.org/html/2609.33759v1", checked: "2026-12-08"}
  - {id: "arXiv:2610.08811", title: &fetch "KVFetch: Temporal Prefetching for the Missing Half of KV Cache Compression", url: "https://arxiv.org/html/2610.08811v1", checked: "2026-12-08"}
  - {id: "arXiv:2608.21019", title: &dpq "Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models", url: "https://arxiv.org/html/2608.21019v1", checked: "2026-12-08"}
  - {id: "arXiv:2608.09412", title: &diagnosis "KVDiagnosis: A Diagnostic Benchmark for KV-Cache Compression in Long-Context Language Models", url: "https://arxiv.org/html/2608.09412v1", checked: "2026-12-08"}
  - {id: "arXiv:2607.11942", title: &visibility "How Query Visibility Changes KV-Cache Compression Rankings: A Matched-Budget Audit", url: "https://arxiv.org/html/2607.11942v1", checked: "2026-12-08"}
  - {id: "arXiv:2607.00908", title: &tasa "Beyond Activation Alignment:The Alignment-Diversity Tradeoff in Task-Aware LLM Quantization", url: "https://arxiv.org/html/2607.00908v1", checked: "2026-12-08"}
  - {id: "arXiv:2606.25519", title: &inflation "Quantization Inflates Reasoning: Token Inflation as a Hidden Cost of Low-Bit Reasoning Models", url: "https://arxiv.org/html/2606.25519v2", checked: "2026-12-08"}
  - {id: "arXiv:2607.05399", title: &serving "Benchmarking KV-Cache Optimizations across Task Quality and System Performance for Long-Context Serving", url: "https://arxiv.org/html/2607.05399v1", checked: "2026-12-08"}
  - {id: "ACL:2025.emnlp-main.1732", title: &laq "Lookahead Q-Cache: Achieving More Consistent KV Cache Eviction via Pseudo Query", url: "https://aclanthology.org/2025.emnlp-main.1732/", checked: "2026-12-08"}
  - {id: "arXiv:2509.12019", title: &amq "AMQ: Enabling AutoML for Mixed-precision Weight-Only Quantization of Large Language Models", url: "https://aclanthology.org/2025.emnlp-main.1799/", checked: "2026-12-08"}

papers:
  - id: "arXiv:2612.02036"
    title: *seal
    date: "2026-12"
    result: "Subtracting a per-channel offset shared by neighboring tokens improved existing quantizers by up to 32 retrieval-score points on GPT-OSS-120B. On Qwen3-8B at 64K, all three SealKV settings were within about one point of the BF16 five-task RULER mean of 86.5."
    assumption: "Quantization waits for a block to fill. The Qwen 64K evaluation extended its native 32K window using YaRN factor 4. Storage accounting includes scales and block means."
    endpoint: "GPT-OSS retrieval-score points and Qwen mean score across three needle tasks, variable tracking, and distractor QA. See §§4.1–4.5, Table 3, and Appendix B."
    open: "The centering intervention identifies a representation error that affects retrieval. The paper does not establish how much of the gain comes from avoiding record swaps versus repairing the copied payload."
    contradicts: "The transfer ablation qualifies a rotation-only explanation for low-bit retrieval quality. It does not refute TurboQuant’s distortion result."

  - id: "arXiv:2612.01782"
    title: *align
    date: "2026-12"
    result: "At B=512 on Llama-3.1-8B-Instruct, AlignKV recovered 116/128 Flag payloads, versus 19/128 with matched heuristic scoring, 26/128 with ChunkKV, 108/128 with reimplemented LookaheadKV, and 122/128 with FullKV. LookaheadKV led AlignKV on RULER-Test, 85.34 to 84.89."
    assumption: "The matched ablation holds head allocation and structured block selection fixed. AlignKV learns from full-cache future attention. The LookaheadKV reimplementation skipped training sequences longer than 8,192 tokens."
    endpoint: "Whole payloads recovered exactly, character accuracy, and benchmark score points. See Table 1 and §§4.2–4.3."
    open: "Removing five prompt-NLL features reduced Flag recovery to 55/128. Those five features alone recovered 105/128 but scored only 45.97 on a separate RULER diagnostic split. In LongBench, 280/3,750 rows overlapped the training pool. Excluding them changed 47.70 to 47.71."
    contradicts: "The observed AlignKV–LookaheadKV ordering reverses between Flag and RULER-Test. LongBench also showed no detectable aggregate difference from the three prespecified compressed comparators."

  - id: "arXiv:2611.37751"
    title: *rtaq
    date: "2026-11"
    result: "Up to 47% of GPTQ errors were attributed to traces that never closed reasoning. About 2% of routed experts were consistently selected at the end-of-thinking position. At about two bits per routed-expert weight, RTAQ improved five-benchmark mean accuracy over the strongest comparator by 1.38–2.74 points across three models."
    assumption: "Routed MoE reasoning models have an explicit </think> decision. The method protects experts associated with that decision and also changes codebooks and recalibration."
    endpoint: "Fraction of errors with unclosed reasoning, final-answer accuracy points, and bits per routed-expert weight. See abstract, Table 1, and §5.2."
    open: "Conditioning on traces that close selects a different subset of examples. The full pipeline’s accuracy gain cannot all be assigned to termination protection. Transfer to ordinary EOS, dense models, or code restarts is unverified."
    contradicts: "MC-MoE was the strongest comparator on two models and TileQ on the third. Their lower scores here bound the usefulness of conventional expert sensitivity for this particular stopping decision."

  - id: "arXiv:2610.16839"
    title: *labels
    date: "2026-10"
    result: "With balanced alternating demonstrations, contextual calibration moved Llama-3’s circle/square positive-label share from 1.00 to 0.49 at eight demonstrations. Qwen3.5 stayed at 1.00 for this pair across the tested grid. Four models still collapsed toward 'old' when the two label words had equal length."
    assumption: "Binary, balanced query sets with controlled label words and demonstration order. The study includes autoregressive and diffusion models. Compression is not an experimental variable."
    endpoint: "Fraction of queries assigned each label, label log-odds, and classification accuracy. See Figs. 8–9 and the equal-length control."
    open: "Recovering a balanced label distribution alone does not establish correct class identity. The experiment cannot attribute compressed TREC or Banking77 label changes to this mechanism."
    contradicts: "Balanced alternating prompts provide counterexamples to a majority-label explanation. Contextual calibration repairs some model–word pairs and fails on others."

  - id: "arXiv:2610.11245"
    title: *readkv
    date: "2026-10"
    result: "On Qwen at 8K, a flexible ReadKV reader storing eight bits and reading two on average recovered 200/200 passkeys. Restricted reading at the same nominal rates recovered 100–101/200. Under the main protocol, the four-bit-storage/two-bit-read version tied its matched-storage full reader at 200/200 across all four model–length cells."
    assumption: "Dense prompt prefill followed by compressed decoding. The flexible policy apportions bits to key channels using the query and to values using attention. Stored capacity and bytes fetched are separate budgets."
    endpoint: "Passkey present anywhere in the answer, 200 trials per condition, 24-token output cap. Long-context QA is scored separately in F1 points. See Appendix F.4, Table 8, and the restricted-reader ablation."
    open: "The substring endpoint accepts extra output. Several methods saturate it. Protected (8,4) averaged −0.04 QA F1 points relative to TurboQuant across 12 conditions, and all paired intervals included zero."
    contradicts: "The restricted-reader ablation shows that nominal bit rates alone do not predict retrieval. Against TurboQuant, the QA intervals leave the ordering unresolved."

  - id: "arXiv:2609.33759"
    title: *positions
    date: "2026-09"
    result: "Masking an obsolete record increased preference for the updated number in all eight models, yet six lost complete answers through unit errors or failure to stop. Masking only the old number preserved 60/60 complete current answers in every model."
    assumption: "Controlled record updates. The new record can depend on a unit supplied only in the old record. Candidate scoring and generation use the same history, question, and access condition."
    endpoint: "Candidate-value preference and exact complete generated answers including units. Full-access and source-mask controls scored 59–60/60 per model. See §3 and Appendix C."
    open: "In natural text, detector-selected masks showed no clear advantage over rate-matched random masks in 14 comparisons. This is an edited-memory intervention. Transfer to budget-driven compression and naturally occurring record swaps is unverified."
    contradicts: "Whole-record masking and value-only masking support opposite conclusions if judged by preference for the new number versus complete-answer correctness. No direct conflict with a published quantizer is established."

  - id: "arXiv:2610.08811"
    title: *fetch
    date: "2026-09"
    result: "On Qwen2.5-7B, fetching positional successors raised the RULER-16K single-needle-3 score from 0.8 to 78.4. The longest gold-matching output prefix increased from 10.84 to 28.86 tokens, against 31.25 for FullKV. The 13-task mean rose from 56.45 to 64.88 in the budget control."
    assumption: "A sequential copy can be detected from a moving read position. KVFetch has a 4-bit cold tier. Measured total storage was 20.36% of FullKV and the OBCache+SnapKV budget control received 22.9%."
    endpoint: "Correct prefix tokens before first divergence, single-task score points, and RULER macro points. See §§4.2–4.4 and Tables 1–2."
    open: "Never fetching returned the score to 0.8. Fetching at every step reached only 24.0. A correct prefix localizes the first visible error but does not identify whether the emitted suffix belongs to another real record."
    contradicts: "OBCache+SnapKV and other content-scored eviction baselines retained enough evidence to start many copies but failed to sustain them. Enlarging the host budget from 10% to 40% raised its score only from 0.8 to 3.2."

  - id: "arXiv:2608.21019"
    title: *dpq
    date: "2026-08"
    result: "On SQuAD2 across eight models, DPQ-r75 had 0.8495 agreement with full-precision answerability decisions and 0.1000 answerability-rate deviation. GPTQ-WikiText had 0.7446 agreement and 0.2271 deviation. The boundary-random control was closer at 0.8413 and 0.1135."
    assumption: "128 calibration examples in the reported DPQ recipe, drawn from a target-oriented pool. Each test prompt supplies answerable and unanswerable options whose continuations are length-normalized and scored."
    endpoint: "Decision agreement and absolute deviation in answerability rate, both on a 0–1 scale. See Table 2, evaluation protocol, and limitations on the candidate pool."
    open: "Rate deviation gives magnitude without direction. It does not reveal false abstentions on answerable items, and the protocol does not measure the frequency of generating the bare word 'unanswerable'."
    contradicts: "DPQ-r75 leads on the boundary target. Milder or single-signal recipes do better on broader multiple-choice preservation. The controlled evidence contradicts a universal calibration-recipe ordering."

  - id: "arXiv:2608.09412"
    title: *diagnosis
    date: "2026-08"
    result: "On Qwen3-8B, 12,520 of 59,800 compressed runs were full-cache-correct/compressed-wrong. Of those failures, 63.2% had low or partial measured/projected evidence coverage. Boosting attention to evidence fourfold repaired 29.2% of 96 reproducible low-evidence-attention failures, versus 6.3% under a count-matched sham."
    assumption: "Four evidence-annotated workloads, per-source full-cache controls, deterministic decoding, and method-specific applicability rules. The intervention uses known evidence positions."
    endpoint: "Paired correctness flips, repair rate among selected failures, and item-level diagnostic AUROC of 0.684–0.871. See diagnostic and intervention results and repository metric definitions."
    open: "Matched successful controls degraded 3.3% under intervention. Another 2,126 failures retained structurally addressable evidence positions but showed likelihood drift. Their representation fidelity remained unknown."
    contradicts: "The sham weakens a generic attention-boost explanation for this selected subset. Most failures in the intervention subset still persisted. No named compressor’s overall ranking follows from the AUROC."

  - id: "arXiv:2607.11942"
    title: *visibility
    date: "2026-07"
    result: "With the future query hidden at compression time, KeyDiff beat the best of three trivial baselines in 31/36 cells. SnapKV averaged 0.066 below the start-plus-recent baseline. The query-visible advantage was 0.198 for SnapKV and 0.011 for KeyDiff."
    assumption: "Three 7–9B models, matched RULER-8192 examples and budgets. SnapKV uses a 64-token observation window that can contain the question. KeyDiff’s scoring rule has no query term."
    endpoint: "Normalized task-score differences and number of winning cells. See protocol comparison, attention-backend control, and §7."
    open: "Backend choice alone moved uncompressed Qwen2.5-7B from 0.897 to 0.611 on the paired control. The paper flags H2O’s different backend as a confound."
    contradicts: "SnapKV’s query-visible performance does not carry over to document-first cache reuse under this audit. The original SnapKV experiment and the reuse experiment expose different information at eviction time."

  - id: "arXiv:2607.00908"
    title: *tasa
    date: "2026-07"
    result: "Perplexity-based and reasoning-based layer sensitivities had Kendall τ near zero. On Llama-3-8B at 3.5 average weight bits, TASA achieved GSM8K accuracy 46.2 and seven-task mean 68.9. The PPL-topK/WikiText arm scored 23.1 and 63.3 respectively. With WikiText calibration held fixed, task-aware allocation scored 33.7 and 66.8."
    assumption: "Weight-only allocations, 2,048-token calibration sequences, task-format reference data, and one profiling pass per layer and candidate bit width. The main method changes both calibration mixture and allocation."
    endpoint: "Layer-order Kendall τ, eight-shot GSM8K accuracy points, and seven-task average. See §§3.1, 4.2 and Table 2."
    open: "The controlled allocation gain is smaller than the end-to-end gain. The paper does not report per-benchmark rank agreement over held-out, equal-memory whole configurations."
    contradicts: "The same-bit PPL-topK comparison directly challenges perplexity-based layer ordering for GSM8K. AWQ W4 still led TASA 3.5 on the seven-task Llama average, 69.4 to 68.9."

  - id: "arXiv:2606.25519"
    title: *inflation
    date: "2026-06"
    result: "Qwen3-4B took 292 s at INT4 versus 285 s at BF16 on BBH. In the MBPP control, telling the INT4 model not to restate reduced mean reasoning length from 5,380 to 3,767 tokens while accuracy fell from 90% to 81%. A different instruction reduced length to 4,496 tokens and held accuracy at 90%."
    assumption: "Autoregressive reasoning models evaluated with fixed prompting/decoding conditions within each comparison. Kernel throughput and complete benchmark runtime were measured separately."
    endpoint: "Reasoning tokens per response, final-answer accuracy, and elapsed seconds. See §§4–7, Table 4, and the correctness-conditioned appendix."
    open: "Length alone cannot distinguish useful additional steps, repetition, and missed termination. The paper did not establish a corresponding EOS or restart mechanism for LongBench code."
    contradicts: "The MBPP interventions give different accuracy outcomes when both shorten reasoning. This qualifies a simple explanation that token inflation itself causes every accuracy loss."

  - id: "arXiv:2607.05399"
    title: *serving
    date: "2026-05"
    result: "On Llama-3.1-8B-Instruct, CaM led KIVI4 on HotpotQA, 59.80 to 55.99, and on Qasper, 47.32 to 45.42. Their order reversed on MultiNews, 17.56 to 26.95. Full-cache MultiNews scored 27.15 and SnapKV scored 23.04."
    assumption: "LongBench-style evaluation on Llama and Mistral. Methods were run at their specified settings and realized compression varied by workload. The arXiv submission page dates v1 to May 3 despite the July identifier."
    endpoint: "QA benchmark points and MultiNews ROUGE points. GovReport was used for system measurements. See Tables 1–2 and 4."
    open: "Table 2 does not decompose Qasper by answerability or MultiNews by source-fact coverage. TurboQuant summarization was run only once, using a third-party compatible implementation."
    contradicts: "CaM and KIVI4 reverse order across QA and summarization in the same evaluation. Different realized memory costs prevent an equal-byte interpretation."

  - id: "ACL:2025.emnlp-main.1732"
    title: *laq
    date: "2025-11"
    result: "On 30 GovReport examples, adding only one or two generated tokens to an eight-token observation window substantially raised recall of the KV positions used during generation. At a 128-entry budget on Mistral-7B, GovReport scored 22.06 with LAQ, 20.41 with PyramidKV, 19.05 with SnapKV, and 32.95 with FullKV. On TREC, the same methods scored 69.5, 66.0, 47.5, and 71.0."
    assumption: "Figure 2 uses a 1,024-entry diagnostic budget. The downstream comparison uses 128 entries. The deployable method constructs pseudo queries to approximate future decoding queries. Preprint arXiv:2505.20334 predates the window, EMNLP publication falls inside it."
    endpoint: "Recall of future-used KV positions, GovReport summary-score points, and TREC classification accuracy points. See Fig. 2 and Table 1."
    open: "The 30,720 layer–head–example observations come from 30 documents. The figure does not count source facts in generated summaries. TREC scores give no class confusion or label-name transitions."
    contradicts: "The GovReport observation-window control identifies information missed by the prompt-tail signal used by SnapKV. A substantial full-cache GovReport advantage remains."

  - id: "arXiv:2509.12019"
    title: *amq
    date: "2025-09"
    result: "On Llama-3.1-8B at search iteration 10, the radial-basis predictor reached Spearman ρ=0.998 and Kendall τ=0.984 against the measured search objective. Both rounded to 1.000 at iteration 50. On Llama-2-7B at 3.5 bits, AMQ scored 68.41 on six-task mean accuracy versus 65.43 greedy and 65.16 one-shot."
    assumption: "Weight-only search with HQQ as the quantization proxy, a pruned search space, and iterative predictor updates. The ranking experiment excludes outlier configurations removed by search-space pruning."
    endpoint: "Correlation with the in-search quality objective, six-task downstream accuracy points, and complete search cost. Table 12 reports seven hours for AMQ versus ten for greedy on one RTX 6000 Ada at 7B."
    open: "The near-perfect correlations are with the search target. Table 13 reports selected configurations' downstream scores. Per-task correlation over unseen equal-memory configurations and wall time per such benchmark-specific score remain unverified."
    contradicts: "At 2.5 bits on Llama-2-7B, AMQ led greedy on the six-task mean, 60.56 to 59.78, while greedy led on BoolQ, 66.94 to 66.39. The paper itself contains a task-level reversal."
```

**Verification detail.** The map contains **15 papers**. The public KVDiagnosis repository specifies the model revision, decoding setup, and which metrics apply to quantized versus evicted caches. AMQ’s repository identifies the search and surrogate implementations. The strongest learned rival for AlignKV is LookaheadKV, whose published method learns to estimate future KV use. The 108/128 comparison comes from AlignKV’s reimplementation, with its training-length restriction. For RTAQ, MC-MoE and TileQ are the strongest reported rivals on different models. I did not independently reproduce any result or verify a public implementation for every paper. [KVDiagnosis code and metric definitions](https://github.com/ChosenQC/KVDiagnosis) · [AMQ code](https://github.com/dlwns147/amq) · [LookaheadKV](https://arxiv.org/abs/2603.10899) · [MC-MoE](https://arxiv.org/abs/2410.06270) · [TileQ](https://proceedings.mlr.press/v306/gu26c.html)