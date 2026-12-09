# Literature map: search methods for byte-capped mixed-precision allocation (thesis T-2), for hybrid GDN + attention models (W / KV / recurrent-state jointly, Qwen3.5-2B) and for Transformers: published allocators (sensitivity / KL-lens search, HAWQ-style ILP and MCKP, evolutionary and NSGA-II search, Bayesian optimization, LLM-MQ, AMQ, SliM-LLM, mixed-precision KV allocators such as KVTuner and MixKVQ), what structure of the objective makes knapsack-type separable search exact or fail (interactions between components, per-benchmark non-additivity), and how to search when the objective is a per-benchmark score rather than one loss

3 papers (newest 2026-02); showing 3. Ids listed here need not be searched again.

- arXiv:2602.22268 (2026-02) AutoQRA: Joint Optimization of Mixed-Precision Quantization and Low-rank Adapters for Efficient LLM Fine-Tuning
  - result: Table 1. On Qwen2.5-7B, the ≤4-bit AutoQRA run reached 71.35% mean accuracy at 3.71 average weight bits and 11.95 GB. AMQ+LoRA reached 70.71% at 14.90 GB. FP16 LoRA reached 71.33% at 20.20 GB.
  - assumption: Layer weight bits and LoRA ranks are co-selected during fine-tuning. Multi-fidelity evolutionary search precedes local trust-region Bayesian optimization. The released implementation specifies a Matérn-5/2 Gaussian process and expected improvement.
  - endpoint: Post-fine-tuning task-average accuracy and reported memory footprint in GB.
  - open: These runs have different realized memory footprints. The measurements include adaptation through training, and the main comparison combines evolutionary and Bayesian stages.
  - contradicts: Outperforms the sequential AMQ+LoRA and AMQ+AdaLoRA pipelines on this backbone. It supplies no head-to-head between Bayesian and evolutionary search for inference-only KV allocation.
- arXiv:2509.12019 (2025-09) AMQ: Enabling AutoML for Mixed-precision Weight-Only Quantization of Large Language Models
  - result: Appendix G: on the same JSD score AMQ beats greedy and one-shot (Llama-2-7B 3.0 bits: average accuracy 65.59 vs 62.57 / 61.35; perplexity 6.83 vs 7.72 / 8.04); about 10,250 direct evaluations; picks within ±0.005 bits of target
  - assumption: lower proxy (JSD) through more search gives better downstream accuracy
  - endpoint: Wiki2 perplexity and average zero-shot accuracy at average bits
  - open: no exact solver baseline; no downstream curve over search iterations; Limitations concede other solvers may be better
  - contradicts: arXiv:2605.18475
- arXiv:2105.08195 (2021-05) Parallel Bayesian Optimization of Multiple Noisy Objectives with Expected Hypervolume Improvement
  - result: Derived a one-step Bayes-optimal hypervolume acquisition rule whose parallel-EHVI computational complexity grows polynomially with batch size.
  - assumption: Expected hypervolume improvement is the one-step utility.
  - endpoint: Hypervolume and optimization wall time across batched black-box evaluations.
  - open: Which allocation proposals improve downstream quality at particular deployment caps.

## Searches already made

- Batch Bayesian Optimization via Local Penalization Gonzalez arXiv 1505.08052 -> The Lipschitz-based redundancy reasoning in the draft is established in batch Bayesian optimization. The remaining question is only whether it holds on this archive, which the replay can answer with the surrogate-ranked rival added.
- site:papers.nips.cc Scalable Global Optimization via Local Bayesian Optimization Eriksson 2019 TuRBO -> Treat locality as a known optimization principle and test its added value against the cap-only control.
- site:arxiv.org combinatorial Bayesian optimization local search discrete Hamming loss BOCS COMBO 2021 bounce combinatorial Bayesian optimization -> The precedent supports testing a local model, but the papers do not resolve the cap-proximity explanation on these archived batches.
- site:arxiv.org resource constrained Bayesian optimization multiple memory budgets constrained expected improvement Bayesian optimization constraints Gelbart -> The pertinent distinction is exact feasibility versus a separately modeled constraint.
- batch selection which candidates to fully evaluate multi-fidelity multi-constraint Bayesian optimization shared evaluations across several budget thresholds boundary-proximity heuristic -> No published work found on a cap-slack shortlist or on one batch serving several deployment caps; the nearest rivals are constrained multi-fidelity BO and EHVI batch acquisition. The rule is likely unpublished because it is a memory-monotone triviality, not because it is open.
- qNEHVI parallel noisy expected hypervolume improvement improvement rounds batch Bayesian optimization Daulton -> The acquisition objective imposes no requirement that successful rounds be evenly distributed. The late picks, failed repairs, rare precision profiles and audit-failed replay do not contradict it. Historical cap overruns establish a comparator-accounting problem, while E-0023's intervals leave the corrected grid comparison unresolved.
- mixed-precision quantization search LLM evolutionary Bayesian optimization beats knapsack ILP sensitivity 2026 arXiv -> No head-to-head on long-context W+KV+pruning; scalar-proxy MCKP distortion bound not tested on KV
- 2026 LLM mixed precision quantization allocation search Pareto task-aware mixed precision knapsack layer weights Bayesian optimization -> Frontiers commonly use a quality proxy and a resource objective. Several papers report downstream decisions only after search.
- LLM mixed precision quantization task specific conflicting allocations tasks Pareto layer bit allocation search 2026 weight KV cache mixed precision Bayesian optimization -> The study validates selected memory–accuracy frontiers across benchmarks. It leaves open whether a locally discarded precision pair could improve a particular decoded answer.
- mixed-precision quantization LLM search surrogate evolutionary memory budget AMQ AutoML -> no comparison of an exact separable solve vs a surrogate search with the same score and the same number of evaluations
- Bayesian optimization knapsack constraint combinatorial acquisition -> no BO acquisition designed for knapsack / multiple-choice-knapsack feasible sets
- AMQ appendix: comparison with knapsack/ILP; evaluation counts; budget boundary -> only one-shot and greedy baselines; about 10,250 direct evaluations; picks within ±0.005 bits of target; no search-effort vs downstream curve
