# Literature map: search algorithms for mixed-precision allocation (Bayesian optimization, integer / Lagrangian programming, evolutionary, bandit, zeroth-order); rate-distortion and Hessian / Fisher sensitivity for joint weight + KV allocation; context-length dependence of per-layer KV bits and ThinK channel pruning (thesis T-3: axis couplings and length)

2 papers (newest 2024-10); showing 2. Ids listed here need not be searched again.

- arXiv:2410.14649 (2024-10) EvoPress: Accurate Dynamic Model Compression via Evolutionary Search
  - result: Budget-preserving level-switch proposals with staged fitness evaluation | evidence: Theory and model experiments
  - assumption: Discrete compression levels under a fixed constraint
  - endpoint: Dynamic language-model compression
  - open: Does not isolate profile weighting with matched bytes and equal full-document evaluations
- arXiv:1810.05045 (2018-10) Analysis of Noisy Evolutionary Optimization When Sampling Fails
  - result: Repeated scoring and population choices have different effects | evidence: Runtime analysis
  - assumption: Constructed noise models and landscapes
  - endpoint: Evolutionary optimization with noisy fitness
  - open: The results are for constructed examples

## Searches already made

- EvoPress Accurate Compression of Large Language Models via Evolutionary Search arxiv proxy quantization pruning -> EvoPress is a direct compression-search precedent.
- large language model mixed precision quantization evolutionary search offline archive replay logged search policy candidate support calibration resampling EvoPress optimization -> No retrieved result supplied an independently repeated tabular comparison for joint weight, cache and pruning allocation.
- noisy evolutionary optimization repeated sampling sampling vs population size fixed evaluation budget noise optimization Qian Yang primary research -> General theory supports separating the explanations without settling the compression case.
- Batched Gaussian Process Bandit Optimization via Determinantal Point Processes arXiv -> Diversity-aware batch selection has direct prior art in batch Bayesian optimization. The draft's cap-feasible Hamming coverage is a small variant, not a new mechanism.
- EvoPress 2410.14649 arxiv accurate dynamic model compression evolutionary search mutations budget full candidate evaluations quantization pruning -> EvoPress provides a precedent for structured feasible proposals and leaves the downstream value of changing precision-count profile weights under equal full-document evaluation cost untested.
- mixed-precision quantization KV cache and weights joint search LLM linkage-aware evolutionary dependency between layers allocation -> No work found that uses a measured causal graph to guide joint weight, KV and pruning proposals; nearest rivals are layer-clustering and depth-neighbour proposals. Titles for the three ids above are from search snippets, not fully verified (KVTuner and KVmix titles abbreviated).
- mixed precision weight quantization long context allocation search evolutionary grid knapsack LLM joint weight KV cache Pareto frontier -> A precision cliff can explain why some random pools perform poorly. Neither paper predicts the project's cap-specific macro signs, and an over-budget archived grid is an accounting observation.
