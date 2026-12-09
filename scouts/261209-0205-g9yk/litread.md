**A 16K score can reverse the order of two allocations at 64K, even when both retain the same fraction of weights in high precision.** On Llama-3.2-3B HotpotWikiQA, TileQuant’s gradient-ranked and activation-ranked allocations scored **25.29 vs 24.22 at 16K**, then **13.61 vs 17.02 at 64K**. Both kept 1% of weight tiles at 16 bits. There is a separate KV example on Llama-3.1-8B: NovaKV led CQ **64.00 vs 12.67 at 16K**, then fell below it **1.83 vs 6.33 at 64K** on needle retrieval. These are reversals of reported means. I could not verify a paired significance test for either crossover. [TileQuant, Table 2, dataset 3](https://arxiv.org/pdf/2611.07217#page=8) · [TaSQ, Table 3](https://arxiv.org/html/2610.03027v1)

**Short calibration can produce a useful long-context compressor. The evidence for predicting benchmark rankings is weaker.** TaSQ calibrated on 2,048-token windows and reached 93.17% retrieval accuracy at 64K on Llama-3.1-8B. KVzap supplies a particularly informative counterexample: on that same model, its MLP predicted the short-context training target more accurately than its linear surrogate, yet the linear surrogate performed better on RULER. Across the 13 new records below, I found no verified per-benchmark rank correlation from a cheap 16K score to held-out 64–128K results across equal-memory joint weight, KV, and ThinK allocations. [TaSQ, §5.1 and Table 3](https://arxiv.org/html/2610.03027v1) · [KVzap, Tables 1–2 and Figure 2](https://arxiv.org/html/2601.07891v1)

**The clearest mechanism evidence concerns retrieval distance and label identity.** At matched physical KV retention, removing distance specificity from a learned head-level retention pattern cost 19.2 RULER points at 128K. In few-shot classification, patching label-position values transferred 86% of a label swap’s effect on the answer margin. The latter experiment used short prompts. For abstention, the weight-quantization literature includes a 128K missing-needle condition with four distractors. For termination, the strongest retrieved controls distinguish controller-induced early stops from generations that exhaust their token cap. I found no verified length sweep attributing Qasper false abstentions or code restarts to a particular layer allocation. [Distance-KV, Table 3](https://arxiv.org/html/2609.32663v1) · [A Circuit for In-Context Learning, Figure 7](https://arxiv.org/html/2611.05344v1) · [Mekala et al., Appendix B](https://arxiv.org/html/2505.20276v1) · [BitCal-TTS, §§6–8](https://arxiv.org/html/2605.05561v1) · [TaSQ, Figure 4c](https://arxiv.org/html/2610.03027v1)

```searches
searches:
  - query: "after:2026-11-10 before:2026-12-10 KV cache compression 128k calibration head short length retrieval rankings arxiv benchmark"
    where: "arXiv, followed through to full text"
    hits: ["arXiv:2612.11620 What Learned KV-Cache Compensation Actually Repairs", "arXiv:2612.02036 SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference"]
    open: "Sampled-position calibration reaches a 32K loss endpoint. The 64K SealKV serving endpoint measures throughput."
  - query: "long context weight quantization calibration sequence length retrieval 128K; mixed precision weight tile sensitivity long-context retrieval"
    where: "arXiv, ACL Anthology, EMNLP proceedings"
    hits: ["arXiv:2611.07217 TileQuant: Tile as the Precision-Allocation Unit for LLM Mixed-Precision Post-Training Quantization", "ACL:2025.emnlp-main.479 Does quantization affect models’ performance on long-context tasks?"]
    open: "TileQuant gives equal-retention crossovers. The EMNLP study separates lengths and methods but does not localize the loss to layers."
  - query: "KV cache channel pruning ThinK channel 128k context length; Tailoring the Quantization Space; Distance-KV retrieval heads"
    where: "arXiv tables and appendices, OSCAR project, TaSQ repository, ICLR proceedings for DuoAttention"
    hits: ["arXiv:2610.09827 Dual-QK", "arXiv:2610.03027 TaSQ", "arXiv:2609.32663 Distance-KV", "arXiv:2605.17757 OSCAR"]
    open: "Physical bytes, channels read, and logical head retention differ. Only some ablations match physical retention."
  - query: "Verify Before You Fetch; KVzap; how query visibility changes KV-cache compression rankings"
    where: "arXiv, NVIDIA/kvpress, cited KVzip paper"
    hits: ["arXiv:2611.11319 Verify Before You Fetch", "arXiv:2607.11942 How Query Visibility Changes KV-Cache Compression Rankings", "arXiv:2601.07891 KVzap"]
    open: "Query access, host-cache access, and the target used to train the surrogate each change what its score predicts."
  - query: "in context learning label mapping function vector induction heads mislabeled demonstrations 2025 2026 counterfactual labels intervention"
    where: "arXiv, causal interventions and appendices"
    hits: ["arXiv:2611.05344 A Circuit for In-Context Learning"]
    open: "Label-position interventions identify a causal readout on short prompts. Transfer to compressed many-shot TREC remains unverified."
  - query: "quantization premature termination reasoning model EOS length quantization 2026 stop tokens 4 bit; long context abstention unanswerable 128K"
    where: "arXiv, ACL Anthology, benchmark definitions and limitations"
    hits: ["arXiv:2605.05561 BitCal-TTS", "arXiv:2610.03027 TaSQ", "ACL:2025.emnlp-main.479 Does quantization affect models’ performance on long-context tasks?"]
    open: "These papers distinguish premature halting, cap exhaustion, and correct abstention on absent evidence. None resolves false refusal on an answerable long document."

refs:
  - {id: "arXiv:2612.11620", title: "What Learned KV-Cache Compensation Actually Repairs", url: "https://arxiv.org/html/2612.11620v1", checked: "2026-12-09"}
  - {id: "arXiv:2612.02036", title: "SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference", url: "https://arxiv.org/html/2612.02036v1", checked: "2026-12-09"}
  - {id: "arXiv:2611.11319", title: "Verify Before You Fetch: Reliable KV Cache Compression for LLM Inference", url: "https://arxiv.org/html/2611.11319v1", checked: "2026-12-09"}
  - {id: "arXiv:2611.07217", title: "TileQuant: Tile as the Precision-Allocation Unit for LLM Mixed-Precision Post-Training Quantization", url: "https://arxiv.org/pdf/2611.07217", checked: "2026-12-09"}
  - {id: "arXiv:2611.05344", title: "A Circuit for In-Context Learning", url: "https://arxiv.org/html/2611.05344v1", checked: "2026-12-09"}
  - {id: "arXiv:2610.09827", title: "Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches", url: "https://arxiv.org/html/2610.09827v1", checked: "2026-12-09"}
  - {id: "arXiv:2610.03027", title: "Tailoring the Quantization Space for 1-Bit KV Cache Compression", url: "https://arxiv.org/html/2610.03027v1", checked: "2026-12-09"}
  - {id: "arXiv:2609.32663", title: "Distance-KV: Exploiting Relative Distance for Efficient Long-Context Inference", url: "https://arxiv.org/html/2609.32663v1", checked: "2026-12-09"}
  - {id: "arXiv:2607.11942", title: "How Query Visibility Changes KV-Cache Compression Rankings: A Matched-Budget Audit", url: "https://arxiv.org/html/2607.11942v1", checked: "2026-12-09"}
  - {id: "arXiv:2605.17757", title: "OSCAR: Offline Spectral Covariance-Aware Rotation for 2-bit KV Cache Quantization", url: "https://arxiv.org/html/2605.17757v1", checked: "2026-12-09"}
  - {id: "arXiv:2605.05561", title: "BitCal-TTS: Bit-Calibrated Test-Time Scaling for Quantized Reasoning Models", url: "https://arxiv.org/html/2605.05561v1", checked: "2026-12-09"}
  - {id: "arXiv:2601.07891", title: "KVzap: Fast, Adaptive, and Faithful KV Cache Pruning", url: "https://arxiv.org/html/2601.07891v1", checked: "2026-12-09"}
  - {id: "ACL:2025.emnlp-main.479", title: "Does quantization affect models’ performance on long-context tasks?", url: "https://aclanthology.org/2025.emnlp-main.479/", checked: "2026-12-09"}

papers:
  - id: "arXiv:2612.11620"
    title: "What Learned KV-Cache Compensation Actually Repairs"
    date: "2026-12"
    result: "On Qwen3-8B with RazorAttention retaining 25% of the cache, compensation reduced loss on context-dependent tokens by 0.26 nats. The gain reached 0.32 nats at 32K. RULER gains were 1.2–1.8 points across RazorAttention and CAKE."
    assumption: "Each calibration step uses an 8K book and 512 positions sampled from its last 1,024. Each 8B calibration took 35–37 GPU minutes."
    endpoint: "Loss reduction in nats per selected token, and separately generated RULER task scores. See Table 3 and calibration Appendix D."
    open: "The benchmark table is at 16K. The 32K result is a loss endpoint. No 64–128K allocation ranking was verified."
    contradicts: "Giving the compensator another document’s statistics retained 82–92% of its gain. A size-matched adapter with no document statistics matched it on both tested models. This weakens a document-specific information-recovery explanation."

  - id: "arXiv:2612.02036"
    title: "SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference"
    date: "2026-12"
    result: "Subtracting the per-channel offset shared by neighboring tokens improved existing quantizers by up to 32 retrieval points on GPT-OSS-120B. At 64K on Qwen3-8B, peak decoding throughput reached 2.81× BF16 at four bits and 3.44× at two bits."
    assumption: "Blocks are quantized after all their tokens arrive. The serving comparison uses protected BF16 regions and normalizes each implementation to BF16 in its own engine."
    endpoint: "Retrieval score points for the offset intervention. Separately, peak tokens/s relative to BF16 at 64K. See the block-mean ablation and serving Appendix C."
    open: "The 64K throughput comparison cannot establish a retrieval ranking at 64K. I could not verify a per-layer rank-transfer statistic."
    contradicts: "Adding centering to existing quantizers improves them even after rotation. This qualifies a rotation-only account of the retrieval loss. The systems rivals include OSCAR, TurboQuant, and SAW-INT4."

  - id: "arXiv:2611.11319"
    title: "Verify Before You Fetch: Reliable KV Cache Compression for LLM Inference"
    date: "2026-11"
    result: "Across 32K and 128K RULER and LOFT, VerKV retained 96% of dense quality at 8× GPU compression and 86% at 32×. KVzip variants retained 2–12% at extreme compression."
    assumption: "The complete cache remains in host memory. The current query and a two-bit sketch guide additional fetches, amounting to 2–23% of the cache per generated token."
    endpoint: "Table 1 gives the mean fraction of dense task score, resident GPU memory fraction, and fetch fraction per generated token across three models."
    open: "The headline pools tasks and lengths. The certificate estimates attention error for the current query. It does not certify the answer or a permanent allocation."
    contradicts: "Against KVzip and Fast KVzip, query-conditioned recovery changes quality markedly at matched GPU residency. The full host copy precludes an equal-total-memory interpretation."

  - id: "arXiv:2611.07217"
    title: "TileQuant: Tile as the Precision-Allocation Unit for LLM Mixed-Precision Post-Training Quantization"
    date: "2026-11"
    result: "At 1% high-precision retention, gradient-informed vs input-activation-aware scores on HotpotWikiQA were 25.29 vs 24.22 at 16K, 18.43 vs 17.28 at 32K, and 13.61 vs 17.02 at 64K. CMRC reversed in the opposite direction: 23.82 vs 24.21 at 16K and 8.48 vs 8.00 at 64K."
    assumption: "Same Llama-3.2-3B checkpoint. Both methods retain 1% of 64×64 weight tiles at 16 bits and quantize the rest to INT8."
    endpoint: "LV-Eval task-score points at each input length. Table 2, rows 1 and 3. These are two allocations at equal nominal high-precision weight capacity."
    open: "Different length subsets can differ in item difficulty. The table establishes a crossover of means but does not isolate a layer, an answer mechanism, or paired uncertainty."
    contradicts: "The paper’s own activation-ranked allocation beats the gradient-ranked allocation on 64K HotpotWikiQA despite trailing at 16K and 32K. CMRC shows why the winner cannot be assigned from length alone."

  - id: "arXiv:2611.05344"
    title: "A Circuit for In-Context Learning"
    date: "2026-11"
    result: "Patching label-token values in 72 KV groups across layers 21–29 transferred 86% of a label exchange’s effect on the answer margin. Accuracy was about 20% with one demonstration per class, 60–80% with two, and 96% with six in the reported repetition experiment."
    assumption: "Controlled few-shot sentence classification with arbitrary labels. Paired prompts exchange labels or demonstration sentences. Interventions distinguish stored class keys, copied label values, and a repetition-sensitive readout."
    endpoint: "Fraction of a paired logit-margin effect transferred by patching, and generated label accuracy. See Figure 7 and the repetition-gate experiment."
    open: "A change in demonstration count also changes repetition. The study does not measure 16K-to-128K transfer, a TREC class-confusion matrix, or quantized allocations."
    contradicts: "Simple copying alone cannot account for the repetition intervention. Function-vector work supplies a rival description of ICL, but I found no direct refutation of function vectors on their original tasks."

  - id: "arXiv:2610.09827"
    title: "Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches"
    date: "2026-10"
    result: "On Ministral-3-14B, OSCAR beat Dual-QK 85.75% to 83.17% at 16K. Dual-QK led 77.83% to 73.13% at 64K and 71.13% to 65.63% at 128K. On Qwen3-8B, Dual-QK led at all three lengths: 91.88/68.38/57.00% against 73.96/43.04/10.75%."
    assumption: "Fixed per-layer/head transforms, dynamic 40% query-channel sparsity. Calibration uses 128 × 2,048 WikiText tokens, with separate 8K and 32K inputs to select whitening strength. Dual-QK and OSCAR use 2.34 and 2.28 stored bits per KV element."
    endpoint: "Table 2, mean accuracy over eight needle subtasks and three data draws. Appendix Tables 12–13 separately compare against prompt-derived ThinK masks."
    open: "The length sweep applies dynamic query-channel selection. ThinK permanently removes prompt-selected key channels. The appendix gives LongBench means within 0.53 points of KIVI-2 + ThinK, but I found no equivalent length sweep for the ThinK masks."
    contradicts: "OSCAR’s strong unpruned INT2 results do not guarantee robustness after channel pruning. On the project’s Qwen3-8B and Llama-3.1-8B models, the reported ordering persists. The actual 16K-to-128K reversal is on Ministral."

  - id: "arXiv:2610.03027"
    title: "Tailoring the Quantization Space for 1-Bit KV Cache Compression"
    date: "2026-10"
    result: "On Llama-3.1-8B, TaSQ scored 92.00% at 16K and 93.17% at 64K. NSNQuant scored 86.83% and 82.17%. NovaKV fell from 64.00% to 1.83%, crossing below CQ, which fell from 12.67% to 6.33%."
    assumption: "TaSQ, NovaKV, and CQ share 64 calibration windows of 2,048 tokens. NSNQuant uses a calibration-free global codebook. Effective K/V rates differ slightly: TaSQ 1.266/1.250, NovaKV 1.375/1.250, CQ 1.250/1.250 bits."
    endpoint: "Table 3, needle-retrieval accuracy, 200 examples and three seeds per setting. Figure 4c separately reports output length and generation-cap hits on reasoning workloads."
    open: "Short windows suffice to fit this quantizer. The study does not report a short score predicting the crossover. I could not verify that the same mechanism caused NovaKV’s retrieval loss and reasoning cap hits."
    contradicts: "NovaKV’s lead over CQ at 16K reverses at 64K despite its higher key rate. TaSQ also outperforms the strongest listed long-context rival, NSNQuant, under this protocol."

  - id: "arXiv:2609.32663"
    title: "Distance-KV: Exploiting Relative Distance for Efficient Long-Context Inference"
    date: "2026-09"
    result: "On Llama-3.1-8B at 128K, the layer/head/distance pattern averaged 63.7 on RULER. A head-only pattern lost 19.2 points and a distance-only pattern lost 51.0 at matched physical retention. Against external compressors, the eight-group mean advantage reached 5.7 points on Llama and 9.3 on Qwen2.5-7B."
    assumption: "One model-specific offline pattern, frozen across evaluations. Shared-query-head decisions are unioned into physical KV retention in GQA. External baseline configurations have different physical footprints."
    endpoint: "Table 3 averages 13 tasks for the controlled ablation. Figure 4 averages eight task groups for the external comparison. Appendix C reports individual tasks."
    open: "The ablation identifies joint dependence on head and distance. It does not identify which layers change weight-bit sensitivity. On Llama Qasper, MoA scored 44.50 and Distance-KV 44.09, with no decomposition into refusals and wrong answers."
    contradicts: "The matched-retention ablation challenges a head-only allocation of the kind motivated by DuoAttention. It preserves the earlier finding that retrieval heads matter while showing that their useful distance ranges matter too."

  - id: "arXiv:2607.11942"
    title: "How Query Visibility Changes KV-Cache Compression Rankings: A Matched-Budget Audit"
    date: "2026-07"
    result: "SnapKV’s mean gap to the strongest of three trivial baselines moved from −0.066 with the query hidden to +0.132 with it visible. AdaKV moved from −0.018 to +0.154. KeyDiff moved only from +0.171 to +0.183."
    assumption: "Same pruning budgets, 36 model/task-axis/ratio cells. Query visibility during compression is toggled. H2O used a different attention backend."
    endpoint: "Table 2, mean paired task-score gap on a 0–1 scale. SnapKV beat the comparator in 13/36 hidden-query cells and 25/36 visible-query cells."
    open: "This is a protocol-induced reordering. It supplies a competing explanation for comparisons that also change query visibility with length. H2O’s ranking was unresolved because of the backend confound."
    contradicts: "SnapKV and AdaKV’s advantage over simple retention under query-aware evaluation reverses on average under query-agnostic evaluation. KeyDiff is the strongest audited rival in the latter setting."

  - id: "arXiv:2605.17757"
    title: "OSCAR: Offline Spectral Covariance-Aware Rotation for 2-bit KV Cache Quantization"
    date: "2026-05"
    result: "Across five reasoning and coding tasks with up to 32K generated tokens, OSCAR’s average gap to BF16 was 1.42 points on Qwen3-8B and 3.78 on Qwen3-4B-Thinking. The paper also evaluates RULER needle retrieval to 128K."
    assumption: "Offline attention-aware covariance estimates determine fixed rotations and clipping. Sink and recent tokens remain in BF16. The principal quality comparison uses unpruned query channels."
    endpoint: "Average benchmark-score gap to BF16, with 32K as a generation budget. The 128K retrieval sweep varies input length. See §5."
    open: "Its covariance target measures local attention sensitivity. The paper does not establish per-benchmark rank agreement of mixed allocations. Dual-QK later tests how that rotation behaves under sparsity."
    contradicts: "Naive rotation at INT2 collapsed on tasks where OSCAR stayed close to BF16. Dual-QK qualifies the result under 40% channel pruning, a different operating condition."

  - id: "arXiv:2605.05561"
    title: "BitCal-TTS: Bit-Calibrated Test-Time Scaling for Quantized Reasoning Models"
    date: "2026-05"
    result: "At a 512-generated-token cap, premature stopping fell from 14.8% to 11.1% on Qwen2.5-7B and from 17.1% to 11.4% on 14B. Exact match rose 3.7 and 2.8 percentage points. The 14B gain was one additional correct answer."
    assumption: "Greedy four-bit inference, GSM8K-formatted final answers, an external adaptive controller, and small shards of 54 and 35 questions."
    endpoint: "Exact-match accuracy and controller-induced premature-stop rate. See §6, Table 1, and §§7–8 on failure cases and statistical power."
    open: "The reported differences are statistically unresolved. The experiment does not measure native EOS probability, a code restart, or a change with input length."
    contradicts: "On the 3B model both adaptive controllers reached only about 20–22% accuracy against 60% for fixed decoding. This within-paper control limits the claimed benefit of bit-aware stopping."

  - id: "arXiv:2601.07891"
    title: "KVzap: Fast, Adaptive, and Faithful KV Cache Pruning"
    date: "2026-01"
    result: "At 16K, Qwen3-8B went from 92.99 to 92.78 RULER points with 72% of KV entries removed. Llama-3.1-8B went from 93.42 to 93.29 with 70% removed. On Llama, the linear surrogate performed better on RULER despite lower short-validation R² than the MLP, 0.743 vs 0.772."
    assumption: "Training prompts are 750–1,250 tokens. Sampling 500 positions per prompt yields about 1.2 million training pairs per head. Threshold selection and local-window retention affect the deployed compressor."
    endpoint: "Table 1 averages squared Pearson correlation with KVzip+ importance across heads. Table 2 reports generated task scores. Figure 2 compares the surrogate variants."
    open: "The main RULER table reaches 16K. LongBench TREC disproportionately improves Expected Attention’s aggregate. The authors identify excess demonstrations as a possible explanation without isolating label mapping."
    contradicts: "On Llama, better fit to the KVzip+ teacher ranks the two surrogates in the opposite order from RULER. On Qwen3-8B LCC, keeping a 128-token local window raises the reported score from 28.37 to 62.51, exposing a position dependence the hidden-state score missed."

  - id: "ACL:2025.emnlp-main.479"
    title: "Does quantization affect models’ performance on long-context tasks?"
    date: "2025-11"
    result: "All five quantization methods performed similarly to BF16 on 8K RULER. At 64K and 128K the BNB-nf4 loss became significant. Averaged over the two long lengths on Llama-3.1-8B, GPTQ-int4 lost 21.2 accuracy points and BNB-nf4 lost 30.7."
    assumption: "Whole-model methods across five Llama/Qwen checkpoints. Qwen2.5 uses YaRN above 32K. RULER items are constructed with a Llama tokenizer, so actual Qwen token counts differ."
    endpoint: "Accuracy difference from BF16, Figure 4 and detailed RULER analysis. OneRuler separately defines a no-answer condition with no target and four distractor needles, at 8K, 64K, and 128K."
    open: "The suggested RoPE explanation was not isolated by intervention. I could not verify length-resolved false-refusal rates on answerable items. Missing-needle accuracy alone cannot give that rate."
    contradicts: "The near-tie at 8K conceals substantial method separation at longer lengths. The study extends Kurtic et al.’s aggregated quantization comparison. It does not establish disagreement on identical conditions."
```

The primary-source checks included the published weight-quantization study, its evaluation repository, and the TaSQ and KVzap implementations. The EMNLP record is dated by conference publication; its May 2025 preprint and the November paper count once. Older cited rivals were used to check the comparisons and excluded from the 13 new records. All numbers above are author-reported or transcribed from their tables. [EMNLP paper](https://aclanthology.org/2025.emnlp-main.479/) · [Weight-quantization evaluation code](https://github.com/molereddy/long-context-quantization) · [TaSQ code](https://github.com/mscheong01/TaSQ) · [KVpress code](https://github.com/NVIDIA/kvpress) · [DuoAttention](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5c1ddd2e59df46fd2aa85c833b1b36ed-Abstract-Conference.html) · [ThinK](https://arxiv.org/abs/2407.21018) · [NSNQuant](https://arxiv.org/abs/2505.18231) · [KVzip](https://arxiv.org/abs/2505.23416)