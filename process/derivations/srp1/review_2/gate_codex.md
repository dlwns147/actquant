```gate
gate:
- id: K1
  verdict: REJECT
  class: strong
  pattern: strawman-rival
  parent: ""
  missing: ""
  searched: "2026-12-17 | KV cache signed answer margin attention distortion quantization after:2026-12-10; KV cache decision flips; DEFECT query energy; KVTuner Pareto search; OptR projection. Internal search for signed margins, KVTuner, p22 and p76."
  nearest: "arXiv:2612.22714 Appendix A, Eqs. A2–A3 and Table A10; arXiv:2608.06564 KV allocation appendix; arXiv:2502.04420 Table 4 and search appendix; arXiv:2608.02691 output-aware objective. Internal p22 neutral KV layout at fixed state, p33 step 4 unvalidated KV score, E-0101 feasibility return."
  shown: "DEFECT explicitly minimizes squared pre-softmax query-score error summed over consuming query heads. On Qwen3-8B it achieves 64.15 RULER-128K at 2.13 historical bits versus Block-GTQ 64.32 at 4.35. The decision-margin study already covers KV perturbations and forecasts flip rates. KVTuner already selects asymmetric layerwise K/V widths. None establishes a signed selector's advantage on hybrid free-response retrieval. E-0101 priced a different population and margin."
  open: "Does the sign of the downstream margin displacement improve selection over query-weighted distortion, output reconstruction and direct task calibration on the same feasible plans?"
  reason: "The root question explicitly challenges query-weighted distortion, but the WIN rule excludes that selector until a native packed DEFECT port exists. Its A3 objective can already score the proposed codec's actual key residuals offline, with a common value-error term. It could choose the best plan while both registered rivals lose. Direct calibration accuracy can also select among four plans within the proposed scoring budget. At 400 independent prompts and assumed discordance 0.25, the paired standard error is 2.5 points and the two-comparison simultaneous normal half-width is approximately 5.6 points. Actual discordance and attainable separation are missing in packet."
  contribution: "A win would establish downstream signed answer preservation as a better target for allocating live KV memory on hybrid retrieval. A loss would retire its extra backward-pass cost for this codec, menu and context regime."
  repair: "Include the codec-matched query-score selector and direct free-response calibration selector in the locked contest. Keep native DEFECT as a separate codec comparison. Require an advantage over the strongest eligible selector at matched calibration expenditure."
  accept_if: ""
  design: "First test on independent generated development prompts with fixed W4 and FP32 state. Use four legal equal-peak plans including opposite-sign exchanges. From the same 128 calibration prompts compute signed tilt, query-score A3 plus a shared V term, post-W_O reconstruction, KVTuner and direct task selection. Give each the same calibration ceiling and charge search, gradients and decoding. On 128 separate development prompts replay each distinct pick once. At most 16.78M prefill tokens across the two sets, about 0.93 GPU-h at the proposed 5,000 tokens/s before backward passes and decoding, within a 12 GPU-h total ceiling subject to timing. Separately compare predicted signed displacement with live displacement and its residual on disagreement cases. Continue if a distinct signed pick improves paired accuracy over every rival with positive simultaneous lower bounds and a feasible projected verdict cost. Retire if its best plausible improvement is nonpositive or all selectors coincide. Intermediate results retain the incumbent without a superiority claim."
- id: K2
  verdict: REJECT
  class: strong
  pattern: strawman-rival
  parent: ""
  missing: ""
  searched: "2026-12-17 | KV quantization key value sensitivity attention squared water filling RateQuant 2026; DEFECT query energy; KVTuner Pareto search. Internal search for attention statistics, water filling, p76 and KVTuner."
  nearest: "arXiv:2605.06675 sensitivity derivation and Table 5; arXiv:2612.22714 Appendix A; arXiv:2502.04420 Table 4; frontier MultiAlloc arXiv:2610.18642 Table 1. Internal p22 neutral KV layout, p33 step 4 no validated matched KV-score contest."
  shown: "RateQuant already derives reverse water-filling with gradient-weighted codec distortion and reports fitted decay bases of 3.6–5.3. KVTuner already selects distinct key and value widths. DEFECT already prices key errors through the consuming queries. MultiAlloc beats PM-KVQ and KVmix on average at 423 MB, although KVmix leads on LongBench-v2."
  open: "Can a correctly derived, gradient-free softmax readout cost outperform gradient-weighted rate-distortion and query-calibrated allocation under the same feasible live-cache budget?"
  reason: "The proposed K law is incorrect under its stated independent-noise assumption. For y=sum_i p_i v_i, the derivative with respect to key logit i is p_i(v_i-y). Independent isotropic key errors therefore give sigma_K^2 ||q||^2/d times sum_i p_i^2 ||v_i-y||^2. The proposed Var_p(v) omits one p_i. With uniform attention on N tokens the omitted factor is 1/N, changing the predicted length dependence. The proposed WIN can also select a plan that loses to RateQuant or KVTuner. Neither is in the contest. The proposed 24 traces support a diagnostic, but their heads and ages are dependent observations and give no established accuracy precision."
  contribution: "A win would replace backward-pass calibration with a softmax-derived K/V allocation rule at equal live memory. A loss would retire independent local readout distortion as a sufficient allocator across the tested heads and token ages."
  repair: "Derive the squared-attention key cost, handle shared KV heads and codec error covariance, and divide marginal distortion reduction by actual incremental bytes. Compare against RateQuant, KVTuner, query-calibrated distortion and the strongest eligible published allocation. Establish that the finer width choices can be stored and executed within the measured cap."
  accept_if: ""
  design: "First test on 24 p76 development traces, with head and age observations clustered by source trace. Compare the proposed variance expression, corrected squared-attention Jacobian, finite attention-output reconstruction, query-weighted distortion and gradient RateQuant on identical measured codec residuals. Include KVTuner, KIVI, KVmix, PM-KVQ and MultiAlloc where their actions are feasible at the same peak. Use actual marginal byte costs including scales and age transitions. Charge the proposed 0.5 GPU-h statistics and 2 GPU-h JSD screen plus separately timed comparator calibration, with a 10 GPU-h development accuracy allowance across distinct picks. Continue only if the corrected score predicts distinct beneficial exchanges and its locked plan beats the strongest eligible rival on paired development accuracy. Retire if the corrected model fails to improve exchange ordering or has a nonpositive upper accuracy bound. An unresolved accuracy interval leaves the incumbent in place. Treat JSD and rank correlation as diagnostics because the charter records proxy inversion."
- id: K3
  verdict: REJECT
  class: strong
  pattern: strawman-rival
  parent: ""
  missing: ""
  searched: "2026-12-17 | hybrid joint state KV length optimal split rate distortion after:2026-12-13; state quantization replay gradient covariance GDN joint KV allocation after:2026-12-12; PM-KVQ progressive allocation; recurrent-state observability Gramian. Internal E-0108, p62, cak1, E-0139, E-0141 and G-0172."
  nearest: "arXiv:2611.38968 §§4.3–4.4 and §7; arXiv:2609.30950 Gramian derivation and decay approximation; arXiv:2505.18610 §§3.1–3.3. E-0108 static fake-quant grid, p62 one-currency tie as reported in packet, E-0139 running, E-0141 rejected under G-0172."
  shown: "The joint study already derives a memory crossover and reports weak half-life versus sensitivity correlations. The Gramian paper derives lifetime-weighted allocation under independent errors and reports readout errors from 0.17 to 2.4 times that prediction under correlated residuals. PM-KVQ changes KV precision with length. HISTORY records E-0108 winners by memory with cells stopped at their own L(M). G-0172 rejects a particular recent-write ring against equal-byte static rank, not a joint split law."
  open: "Does measured recurrent propagation predict allocation changes beyond the mechanical growth of KV storage and a length-aware KV schedule under a common prospective horizon?"
  reason: "The stated flat-share rival is false. Even with constant state gain and constant aggregate KV distortion coefficient, minimizing A*2^(-2bK)+B*2^(-2bS) subject to a*T*bK+c*bS=M gives bS-bK=0.5*log2(B*a*T/(A*c)). A shift toward relatively higher state precision therefore occurs without increasing reinjection lifetime. The absolute KV slope also depends on the budget constraint and active width bounds. A length-aware geometry-only allocator can satisfy the proposed WIN against a fixed split. E-0108 further mixes stopping feasibility with quality, and the named bins cannot be assigned prospectively from the eventual output of each plan. The 30 GPU-h estimate lacks arm-level decode and paired precision accounting."
  contribution: "A win would justify using measured recurrent persistence to change the KV–state split across deployment horizons. A loss would establish that memory geometry and conventional length-aware allocation suffice within the tested budget range."
  repair: "Derive the constrained solution including size factors, saturation and cross terms. Compare against the same solver with frozen lifetime gains, the p62 objective, optimized fixed ratios and PM-KVQ coupled to a state allocator. Define horizons before generation and separate capacity-induced stopping from accuracy."
  accept_if: ""
  design: "First test by solving the existing feasible cells at each common memory and externally supplied horizon with identical costs and four models: geometry-only frozen gains, p62, measured lifetime plus attention exposure, and PM-KVQ plus the strongest state allocator. Include the best fixed ratio. Use E-0108 only for cells with comparable stopping and exposure, otherwise use p76 replay for predicted exchanges. Charge CPU derivation and approximately 1 GPU-h replay. Measure the incremental prediction of lifetime on exchanges where geometry and the full law disagree, including a residual check for KV-to-state propagation. Advance to paired development accuracy only if the full law improves held-out exchange prediction beyond geometry and generates distinct feasible picks. Retire the lifetime term if it cancels or the geometry-only rule dominates. Inconclusive exchange evidence stops deployment claims. Before the proposed 30 GPU-h run, price all distinct picks at both budgets and three prospective horizons using measured decode throughput and prompt-clustered discordance."
- id: K4
  verdict: REJECT
  class: strong
  pattern: cannot-fail
  parent: ""
  missing: ""
  searched: "2026-12-17 | 2611.21946 thinking closure answer probability quantization; state quantization replay gradient covariance GDN joint KV allocation after:2026-12-12; GGA squared-gradient writeback calibration. Internal search for thinking closure, answer recoverability, Eq. 8 and E-0139."
  nearest: "arXiv:2611.21946 §4 and outcome-blind continuation appendix; arXiv:2610.39931 Eqs. 6–8, Appendix B.3 and Tables 7–8. Internal p27/p29 Eq. 8 advantage despite JSD inversion, E-0139 running."
  shown: "The continuation study finds a 3.6-point loss from continuing at 379 initially correct checkpoints, with 348 retaining the answer in all four continuations. It studies forced intermediate answers and continuation behavior. GGA propagates writeback sensitivity and weights candidate residuals using gradients. Neither source tests natural closure restoration as a state allocator. The local proxy reversal establishes a strong accuracy comparator."
  open: "Can restored-suffix selection improve the accuracy obtained per calibration GPU-hour over direct all-low-bit rollout selection and Eq. 8 for legal individual-head plans?"
  reason: "The proposed contribution uses head groups prohibited by D-129. More fundamentally, on the same coupled development draws let R be restored accuracy, Q deployed accuracy and d terminal discordance. Then |R-Q|<=d exactly. If R_A-R_B>d_A+d_B certifies the ordering, Q_A>Q_B already holds on those draws. Certifying the winning plan against every alternative thus also identifies the direct empirical winner using the primary branches alone. The registered rule allows a tie with that cheaper selector as a WIN. A fourth distinct held-out pick adds 6.55M decode evaluations, raising the maximum to 42.99M or about 19.9 GPU-h at the assumed throughput before additional calibration and overhead. At 400 prompts the assumed simultaneous two-rival half-width is approximately 5.6 points."
  contribution: "A win would justify spending calibration compute on conditional answer recovery from naturally reached low-bit states. A loss would retire suffix restoration as a more efficient state-selection strategy than direct rollout for this reasoning regime."
  repair: "Use individual heads. Require improvement over direct selection at equal total calibration cost or demonstrably lower cost for equivalent deployment quality. Separate the restoration-bias diagnostic from the selection samples and account for every suffix draw."
  accept_if: ""
  design: "First test on four legal individual-head plans near 9 MB. Use disjoint generated development sets for a sham-fork and restoration-bias diagnostic, selector calibration, and paired evaluation. Preserve every absorbed trajectory and PW queue. Compare restored conditional estimation, direct low-bit rollouts spending the full same GPU budget, published GGA+PW and local Eq. 8. Estimate within-checkpoint suffix variance and paired terminal discordance separately, testing whether saved variance can pay for branching. A 128-prompt four-plan primary plus one shadow per plan costs at most 16.78M decode evaluations, about 7.8 GPU-h at 600/s, before the separate direct and evaluation arms. Cap total work at 32 GPU-h and measure actual costs. Advance only for distinct picks with superior paired accuracy at matched cost or equivalent accuracy at lower cost under a prespecified equivalence margin. Retire if the certificate forces the same direct choice without savings or direct selection dominates. Intermediate results keep Eq. 8 or direct selection."
- id: K5
  verdict: REJECT
  class: strong
  pattern: strawman-rival
  parent: ""
  missing: ""
  searched: "2026-12-17 | state quantization replay gradient covariance GDN joint KV allocation after:2026-12-12; GGA squared-gradient writeback calibration; recurrent-state observability Gramian. Internal E-0139, E-0141, G-0172, replayed injection and Eq. 8."
  nearest: "arXiv:2610.39931 Eqs. 6–8, Appendix B.3 and Table 7; arXiv:2609.30950 Gramian derivation; arXiv:2610.15709 §3. E-0139 step 0 running, E-0141 rejected under G-0172, p27/p29 local Eq. 8 accuracy advantage."
  shown: "GGA already transports sensitivity through the recurrence before applying squared gradients to snapshot residuals. The Gramian result already explains why temporal correlation can invalidate independent-injection accounting. E-0139's stated low-width replay discrepancy motivates a new allocator but does not establish that it beats Eq. 8 at deployable widths. The existing recent-write-ring rejection concerns a different intervention."
  open: "Does replacing snapshot residuals with actual replayed PW writeback errors improve legal per-head allocation beyond published GGA+PW and local Eq. 8 at matched peak, and is the gain attributable to replay rather than a change of quadratic form?"
  reason: "The WIN rule requires beating only local Eq. 8. Published GGA+PW can remain the best recipe at either budget while that rule passes. The proposed covariance also changes the weighting relative to the diagonal Eq. 8 objective and removes systematic injection means. For deterministic coherent error e, centered Cov(e)=0 even when (g^T e)^2 is large. A separate lifetime multiplier risks counting propagation twice because GGA already uses the adjoint. The reported 7 MB group result is ineligible under D-129. The proposed 8 GPU-h development estimate supplies no independent prompt count, paired discordance or pricing for the distinct selections."
  contribution: "A win would replace snapshot quantization error with replayed historical-write error in gradient-based recurrent-state allocation. A loss would retire that additional calibration expense at the tested deployable widths despite the large low-width discrepancy."
  repair: "Require a matched-cost win over both published GGA+PW and local individual-head Eq. 8. Compare snapshot and replay under the same gradient functional, retaining systematic error and measuring temporal cross terms separately. Use legal reference costs and snapshot strides of 16–32."
  accept_if: ""
  design: "First test on existing development trajectories with continuous PW codec replay and sampled scoring at stride 16–32. At widths 4–8 compare published GGA+PW, local Eq. 8, replayed diagonal squared residuals using the same adjoint, snapshot full second moments, and replayed full second moments including means. Add a centered-covariance diagnostic and evaluate cross-time projected errors on the same histories. Construct individual-head plans at actual 7 and 9 MB peaks, with no 2-bit reference. Charge approximately 1 GPU-h projected replay plus timed gradients and solver work. Use the proposed 8 GPU-h development allowance across all distinct picks only after measuring throughput. For D distinct plan-budget picks and throughput r, the conservative full-cap prompt count is floor(8*3600*r/(16384*D)) before overhead. Continue if replay changes viable choices and improves paired finalize87 accuracy over both incumbents at the registered budgets. Retire if the deployable-width plans coincide or a rival dominates with a nonpositive upper gain bound. An intermediate interval supports no allocator change."
```

```searches
searches:
- query: "KV cache signed answer margin attention distortion quantization after:2026-12-10; DEFECT query energy and RULER"
  where: "Web / arXiv HTML, 2026-12-17"
  hits: ["arXiv:2612.22714 Defect: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving"]
  open: "Signed task-margin selection against query-score distortion at matched live-cache peak on hybrid models."
- query: "2611.21946 thinking closure answer probability quantization; outcome-blind continuations"
  where: "Web / arXiv HTML, 2026-12-17"
  hits: ["arXiv:2611.21946 Conserved Verdicts, Drifting Commitments: Identifying Harmful Overthinking"]
  open: "Natural closure checkpoints with quantized history and restored future writeback as a cost-effective allocation selector."
- query: "KV quantization key value sensitivity attention squared water filling RateQuant 2026"
  where: "Web / arXiv HTML, 2026-12-17"
  hits: ["arXiv:2605.06675 RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory", "arXiv:2502.04420 KVTuner: Sensitivity-Aware Layer-wise Mixed Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference"]
  open: "Gradient-free finite softmax readout pricing against fitted gradient-weighted distortion under identical codec constraints."
- query: "hybrid joint state KV length optimal split rate distortion after:2026-12-13; state quantization replay gradient covariance GDN joint KV allocation after:2026-12-12"
  where: "Web / arXiv HTML, 2026-12-17"
  hits: ["arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", "arXiv:2609.30950 Low-Bit Recurrent States in Hybrid Language Models", "arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows"]
  open: "Incremental allocation value of replayed injection and recurrent lifetime over adjoint-weighted snapshot costs and length-dependent memory geometry."
refs:
- id: "arXiv:2612.22714"
  title: "Defect: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving"
  url: "https://arxiv.org/html/2612.22714v1"
  checked: "2026-12-17"
- id: "arXiv:2611.21946"
  title: "Conserved Verdicts, Drifting Commitments: Identifying Harmful Overthinking"
  url: "https://arxiv.org/html/2611.21946v1"
  checked: "2026-12-17"
papers:
- id: "arXiv:2612.22714"
  title: "Defect: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving"
  date: "2026-12"
  result: "Table A10 reports Qwen3-8B RULER-128K 64.15 versus Block-GTQ 64.32 at 2.13 versus 4.35 historical BPE, GPQA 58.08 for both and LiveCodeBench 46.29 versus 45.14."
  assumption: "Query-energy-weighted reconstruction residuals approximate expected pre-softmax score distortion across consuming query heads."
  endpoint: "Qwen3-8B long-context retrieval, reasoning and coding with 32,768 calibration tokens, 32 sink tokens and 128 recent tokens."
  open: "Signed downstream margin cost on the same legal layerwise K/V allocation menu and measured runtime peak."
  contradicts: ""
- id: "arXiv:2611.21946"
  title: "Conserved Verdicts, Drifting Commitments: Identifying Harmful Overthinking"
  date: "2026-11"
  result: "Fresh continuation loses 3.6 accuracy points on average at 379 initially correct 1.5B checkpoints, with a 95% interval of 2.2–5.2 points. All four draws retain the answer at 348 checkpoints."
  assumption: "An immediate forced answer measures current answer availability and fresh continuations estimate subsequent changes under the chosen decoding distribution."
  endpoint: "MATH checkpoints selected independently of final outcomes, four continuations per state with a remaining 4096-token total budget."
  open: "Accuracy and calibration efficiency of restored low-bit recurrent-state suffixes after natural thinking closure."
  contradicts: ""
```