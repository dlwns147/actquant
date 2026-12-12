```first_pass
first_pass:
- question: "Should hybrid allocators choose key precision conditional on recurrent-state precision because changing which recurrent heads are protected reverses which attention layers deserve key bits, with at least a one-point consequence for long-generation accuracy at equal memory?"
  source: "A1/A3, Hybrid frontier #1 and #2. arXiv:2611.38968 §7.1 concludes that the two memories can be allocated almost independently from language-model loss. Yet arXiv:2611.01909 §3, Fig. 4 shows that transplanting the recurrent Address state redirects retrieval in 99% of pairs, and removing its contribution to queries reduces selectivity from 5.45 to 1.36, versus 4.80 for keys. This creates an unresolved question about whether the key-precision ordering survives changes to the mechanism constructing the query."
  rival: "The joint paper's allocation conclusion, combined with GGA+PW (arXiv:2610.39931 §4.2) and PN-Mix (arXiv:2610.19605 §§6.2–6.3), favors separately protecting prediction-sensitive state heads and salient key channels. Its operational prediction is that the preferred equal-byte key allocation transfers across state allocations. The rival mechanism predicts a reversal because recurrent rounding changes which competing keys a query can distinguish. The existing transplant result establishes query construction on synthetic retrieval, but does not establish this reversal under quantization or reasoning."
  test: "First establish residual damage on disjoint calibration problems with fixed awqclipstd W4, faithful GGA+PW, KIVI g128 and PM-KVQ, including PN-Mix as a key-only remedy where supported. Stop if the strongest feasible recipe leaves less than one point of recoverable accuracy loss against A0. On Qwen3.5-2B calibration traces identify recurrent blocks whose state transplant changes the downstream reader's selected source, then construct two equal-byte state allocations exchanging protection between those blocks and equally costly GGA-selected alternatives. Cross them with two equal-byte key allocations exchanging protection between the affected reader and the strongest alternative reader, keeping V and all other formats fixed. Lock the predicted direction on independent calibration data before running the four complete cells on fresh Qwen3.5-4B Suite v1 MATH items with paired seeds, 16,384-token cap and finalize87. Require a supported reversal of the key-allocation ordering with at least one percentage point of accuracy regret from transferring the preference. On matched prefixes patch only the affected reader's query from the alternate state run while preserving the receiving run's keys, values and other activations, with an unrelated-reader patch as control. The proposed route predicts that the key preference follows the transplanted query on source-selection decisions and that the corresponding continuation advantage transfers. A reversal without transfer warrants conditional search but rejects this explanation. Stable ordering favors separate allocation. If supported, compare the locked conditional choice against the best static joint cell and published recipes at identical packed peak, batch, length and calibration allowance, counting metadata, recent windows, PW queue and workspace, with no loss on Suite v1 RULER-hard at 8/16/32K. The one-point threshold is a proposed practical minimum, not an observed project deficit."
```

```searches
searches:
- query: "after:2026-12-09 hybrid attention Gated DeltaNet query construction retrieval KV precision arxiv"
  where: "Web / arXiv"
  hits: ["arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"]
  open: "No newer verified comparison established whether the preferred KV allocation transfers between state allocations."
- query: "site:arxiv.org Qwen3.5 hybrid query address state key quantization retrieval routing transplant attention precision December 2026"
  where: "arXiv"
  hits: ["arXiv:2611.01909 Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models"]
  open: "The causal intervention redirects synthetic retrieval. It does not test low-bit allocation choices on long reasoning."
- query: "site:arxiv.org joint query key perturbation correlated quantization attention routing margin KV mixed precision 2026"
  where: "arXiv"
  hits: ["arXiv:2610.19605 PN-Mix: Pair-Norm Guided Mixed-Precision Key Cache Quantization for Efficient Long-Output LLM Inference", "arXiv:2611.10096 Coordinated Mixed-Precision KV Cache Quantization for Efficient LLM-based Multi-agent Systems"]
  open: "PN-Mix provides a strong independent key-allocation alternative. Its reported reasoning experiments do not manipulate recurrent-state precision."
- query: "site:arxiv.org reasoning attention heads retrieve previous intermediate results arithmetic long CoT attention patching 2026 anchors"
  where: "arXiv"
  hits: ["arXiv:2608.22332 Mechanistic Interpretability of Chain-of-Thought Reasoning via Sequential Activation Patching", "arXiv:2609.38958 Targeted Retrieval, Compact Representations: How CoT Reasoning Improves Long-Context Counting"]
  open: "No verified joint precision intervention on hybrid reasoning emerged from these results."
- query: "site:arxiv.org 2612 hybrid LLM recurrent state attention layer key formation retrieval source GDN Qwen3.5 after:2026-12-09"
  where: "arXiv"
  hits: []
  open: "No indexed result returned."
- query: "site:arxiv.org reasoning termination attention heads Qwen3 thinking end attention patching KV 2026"
  where: "arXiv"
  hits: ["arXiv:2509.25758 Thinking Sparks!: Emergent Attention Heads in Reasoning Models During Post Training"]
  open: "No verified evidence that protecting independently identified reasoning heads resolves the joint allocation question."
- query: "\"recurrent-state\" \"KV\" quantization Qwen3.5 allocation sensitivity GGA interaction long reasoning after:2026-12-09"
  where: "Web / arXiv"
  hits: ["arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"]
  open: "No verified post-refresh study superseded the joint paper on the proposed comparison."
- query: "\"query\" \"key\" sensitivity joint quantization hybrid GDN allocation site:openreview.net Qwen3.5"
  where: "OpenReview"
  hits: ["HYBRIDKV: Exploiting Head-Dominant Reconstruction for Efficient Query-Agnostic KV Cache Compression"]
  open: "No verified equal-memory crossover experiment with recurrent-state allocation."
refs:
- {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", checked: "2026-12-13"}
- {id: "arXiv:2611.01909", title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", url: "https://arxiv.org/html/2611.01909v1", checked: "2026-12-13"}
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-13"}
- {id: "arXiv:2610.19605", title: "PN-Mix: Pair-Norm Guided Mixed-Precision Key Cache Quantization for Efficient Long-Output LLM Inference", url: "https://arxiv.org/html/2610.19605v1", checked: "2026-12-13"}
papers:
- id: "arXiv:2610.19605"
  title: "PN-Mix: Pair-Norm Guided Mixed-Precision Key Cache Quantization for Efficient Long-Output LLM Inference"
  date: "2026-10"
  result: "At 2.26 average key bits, PN-Mix stayed within one point of FP16 on the standard-task average across four models. Uniform two-bit KIVI lost 5.0–9.7 points. PN-Mix achieved the highest non-FP16 mean in five of six AIME model–benchmark settings, with the pattern also observed under two-bit values."
  assumption: "Pair-norm-based channel importance supports mixed key precision without recomputing saliency during decoding."
  endpoint: "GSM8K, MATH-Algebra, HumanEval and GPQA-Diamond with a 4096-token limit on four dense models. AIME 2024/2025 with a 32768-token limit and ten responses per question on three reasoning models."
  open: "Whether key saliency and the resulting precision ordering remain useful when the upstream recurrent state that produces the query is itself quantized. The published comparison matches approximate key-bit budgets and does not establish equal whole-runtime peak."
  contradicts: ""
```