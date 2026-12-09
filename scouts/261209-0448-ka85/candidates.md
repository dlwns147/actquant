# Candidates (anonymous, random order)

## K1
```yaml
- title: Is the right per-benchmark search score a signed decision contrast rather than task-input fidelity?
  root_question: For long-context benchmarks, does a quantized allocation's accuracy follow the signed shift its error causes
    in the decision each task scores (abstain vs answer, class identity, record copy)? Published task-aware allocators measure
    unsigned divergence on task prompts.
  contribution: 'If it wins: a signed decision-contrast score on constructed task-format items ranks allocations per benchmark
    where FP16-fidelity and task-aware fidelity (TAQ, TASA) rank them backwards. This explains quantized models beating FP16
    on some tasks. Mixed-precision search (AMQ, CASA, TAQ) would optimize decision contrasts, not divergence.'
  source_type: bridge (our observation x a paper's account)
  source: '(1) Observations archive and E-0019: about 100 fidelity readings rank the knapsack below s0le, yet it wins, with
    higher final-state error. Removing these removes the inversion the question explains. (2) Observation E-0014: the knapsack
    beats FP16 on TREC coarse (0.789 vs 0.680). Observation archive 4.548: qasper 60 vs 4 bare ''unanswerable'', json_kv +19.
    Removing these removes the need for a SIGNED score: an unsigned one cannot exceed FP16. (3) arXiv:2511.06516 (TAQ, ICML
    2026): task-aware layer importance from unlabeled task prompts (TAQ-KL/IS/O). Removing it removes the strongest task-aware
    rival; the test would face only J. (4) arXiv:2509.12019 (AMQ, in the map): assumes a lower JSD proxy gives better accuracy.
    Removing it changes nothing in the test (J already plays that role), so it is context, not anchor. (5) arXiv:2607.00908
    (TASA): perplexity sensitivity vs reasoning sensitivity, Kendall τ ≈ 0. Removing it changes nothing; it is decoration
    and is dropped from the anchors.'
  first_pass: 'Stage-1 entry 2. The literature map adds AMQ''s JSD-proxy assumption, and no paper on it tests per-task signed
    decisions. The new search found TAQ, which forces a stronger rival: task-input fidelity rather than only prose J. The
    arm set changed to include it. The verdict pool changed to E-0022''s 40 band-uniform draws, which are knapsack-independent,
    fresh, and not the over-used panel.'
  thesis: T-1 (a per-benchmark search metric for Transformers).
  hypothesis: 'Per task, accuracy follows the mean signed change in a constructed decision contrast. qasper-like: log p(abstain)
    − log p(answer) on items built with the evidence present or deleted. json_kv: gold-vs-nearest-other-record copy margin
    on synthetic records. ICL classification: the logit gap between the gold class and other classes under renamed labels,
    on synthetic label maps. The sign can favour the quantized model. Prediction: per-task Kendall τ with E-0022 verdict accuracy
    ≥ 0.2 above both J and TAQ-KL on at least 3 of the 6 tasks.'
  rival: Fidelity accounts (AMQ's JSD; TAQ-KL on task prompts) predict accuracy rises as divergence falls, the same ranking
    on every task, and no allocation above FP16. On these units their τ equals or exceeds the decision score's.
  estimand: Per task, Kendall τ(score, fresh verdict accuracy) across E-0022's 40 knapsack-independent band-uniform allocations.
    Report the paired difference against J and against TAQ-KL.
  poc: 'Units: 40 E-0022 allocations (20 per cap at 5.155 / 5.762) with stored verdict outputs on 600 fresh items (6 tasks);
    no new verdict generation. Scores: J (archived), TAQ-KL on unlabeled task-format prompts, and the decision contrast on
    ~200 constructed items per task, with no verdict items used. Precision: τ over 40 units has SE ~0.11; a paired bootstrap
    over allocations and items gives the CI of the difference. ~18 GPU-h on L40S (40 configs × 6 tasks × 200 forward passes
    at 16K).'
  win_kill: 'Win: on ≥ 3 tasks, τ_decision − max(τ_J, τ_TAQ) ≥ 0.2 with lower bound > 0. Basis: a 0.2 τ gain is about 2 SE
    and has to beat the strongest published task-aware score. The score then becomes the T-1 candidate for a locked prospective
    trial against knapsack and grid. Kill: the lower bound is ≤ 0 on every task. Signed decision accounts are then dead on
    this pool, and the fidelity inversions are attributed to the over-used panel. Mixed result (wins only on abstention/copy
    tasks): the metric is adopted per task and the macro stays fidelity-driven.'
```

## K2
```yaml
- title: Does precision buy a better retrieval query or a better stored record?
  root_question: At fixed total memory, can protecting the Gated DeltaNet weights that construct a lookup query recover more
    exact answers than spending the same bytes on the attention KV cache?
  contribution: If the hypothesis wins, hybrid allocators should price the computation that identifies the requested record
    alongside the memory that stores it. A controlled query intervention would show why that allocation wins.
  source_type: bridge (our observation x a paper's account)
  source: 'E-0047, feasibility only: across 200 hybrid lookups, 2-bit KV produced wrong-record answers on 5.0% of Qwen3.5-4B
    queries and 4-bit state writeback on 3.0%. The observed errors were complete alternative records. Removing this observation
    removes the empirical reason to distinguish a misaddressed lookup from damage to the stored record and to score decoded
    record identity. arXiv:2611.01909, Encode–Address intervention: transplanting the final-position representation between
    prompts redirected retrieval in 97–99% of cases. Removing it removes the identified query pathway and the basis for intervening
    at the softmax reader. arXiv:2611.38968, §§4.1 and 6.6: on 4B at 16K, 4-bit state and 4-bit KV each retained 50/50 retrieval
    accuracy, while 2-bit KV scored 46/50. Weights stayed in bf16. Removing it removes the measured storage-first rival and
    its published hybrid baseline.'
  first_pass: 'The stage-one claim about GDN weights writing an incorrect context cache does not survive as the leading explanation.
    Its transplant held the question-side computation fixed, which would hide a precision-induced error in constructing the
    query. E-0056 reinforces that ambiguity: on a Transformer, restoring W_q and W_k together recovered 0.485 of copy divergences,
    restoring cached keys recovered 0.471, and W_k alone recovered 0.401. Those conditional rescue fractions do not establish
    a hybrid allocation advantage. The revised test retains the original cache-producer intervention as a control.'
  thesis: T-4 hybrid W/KV/state allocation, with a causal criterion for deciding which weights enter the T-2 byte-capped search.
  hypothesis: Coarse GDN address weights can cause a reader to request a valid competing record even when the target remains
    retrievable from the stored KV. The prediction is a positive paired exact-answer advantage for the address-weight allocation.
    On the same coarse prompt cache, supplying its same-prompt reader queries should recover more correct records than supplying
    only its prefilled KV to the coarse-weight reader.
  rival: The storage-limited account predicts that preserving finer KV wins or ties on the same intact queries, and that changing
    the reader query while holding coarse KV fixed gives little rescue. A separate possibility is that higher-precision GDN
    weights improve the KV written during prefill. That account can also predict a weight-allocation win, but predicts that
    the rescue follows the prefilled KV donor. Neither published paper measured this equal-byte contrast.
  estimand: Paired difference in the probability of decoding the correct record value, intact address-weight allocation minus
    intact KV-storage allocation, over all fresh eligible 16K queries.
  poc: 'On Qwen3.5-2B, use disjoint synthetic dictionaries to identify the published address-to-reader pathway by cross-key
    query redirection. Freeze that identification rule, quantizers, byte cap, scorer and allocations before the 4B verdict.
    Start from the published joint KV/state recipe with a common weight quantizer. Compare two intact spends at the same batch
    size and realized packed bytes: retain finer KV, or exchange KV bytes for higher precision in the identified GDN projections.
    Hold state format fixed and count scales, padding and feedback buffers. Verify the byte match from tensor shapes before
    scoring. Use 1,024 independent fresh 16K dictionaries on 4B, one query per dictionary, all eligible regardless of either
    arm''s answer. Greedily decode and extract the unique record value with a frozen parser; count absent or ambiguous values
    as incorrect. For the diagnostic, use the same prompts and a common coarse-weight, coarse-KV recipient. Cross two interventions:
    prefilled KV from higher-precision GDN weights encoded at the recipient''s KV precision, and same-prompt reader queries
    from a higher-precision question-side GDN pass over the recipient''s original cache. Keep terminal recurrent and convolution
    states identical at the start of the question. Include the unmodified recipient and both interventions together. Retain
    answer tokens and logits. At 10% paired discordance, 1,024 independent queries give an approximate 95% half-width of 1.9
    percentage points for the intact contrast; at 20%, 2.7 points. Planning estimate: 24–48 A100-80GB GPU-hours with shared
    prefills and short answers. Throughput and discordance are unverified.'
  win_kill: Advance address-aware allocation only if the paired 95% lower bound for the intact advantage exceeds zero and
    the paired query-only rescue exceeds the KV-donor-only rescue with a positive lower bound. Zero is the decision boundary
    because the intact arms spend equal bytes. An intact weight win with rescue following the KV donor supports the original
    prefill mechanism instead. An upper bound at or below zero for the intact contrast rejects preferential address-weight
    spending at this cap. An interval spanning zero, or rescue only when both interventions are applied, leaves the allocation
    mechanism unresolved.
```

## K3
```yaml
- title: Do static recurrent-state allocators lose early tokens because GDN state sensitivity drifts with decode position?
  root_question: In Gated-DeltaNet hybrids, is a head's sensitivity to state-quantization error stationary over decode position?
    Every published state allocator assumes it is, while our position-resolved data shows an early/late trade.
  contribution: 'If it wins: GDN state sensitivity drifts with decode position, so every static per-head allocator (GGA, STEPQuant,
    Gramian) gives up early-token quality for late-token quality. Moving bits between heads over position at the same peak
    bytes removes that trade. The state has a fixed size, so the schedule costs no memory. Anyone building hybrid KV/state
    compressors (GGA/PW, STEPQuant, the SGLang integration) would allocate per window, not per head.'
  source_type: bridge (our observation x a paper's account)
  source: '(1) Observations E-0049 (audit pass): at equal stored bytes, pivoted GGA minus uniform is +0.0070 NLL, all of it
    in the first 1,024 tokens, -0.0001 after. E-0049 (feasibility): +0.0037 in the first 256 steps, -0.021 after step 1024.
    Removing these removes the question: no paper reports anything position-resolved. (2) arXiv:2610.39931 (GGA): the cost
    is C_{u,b} = 1/(2N_u) Σ_{t∈T_u} ||G^wb_{u,t} ⊙ ΔS^{(b)}_{u,t}||², one per-head number summed over calibration positions
    (WikiText-2), solved by DP. It has 32/768 FP16 pivot heads, no analysis by decode position, no retrieval/lookup tasks,
    and no uniform baseline matched on counted bytes. Removing it removes the rival and the strongest-method arm. (3) arXiv:2610.15139:
    INT4 that keeps recall early fails ~1,000 steps later, and learned allocations collapse onto the first layers. Removing
    it removes the second rival, the one where harm grows with position, which is opposite to our sign. (4) Observation E-0049:
    no-pivot GGA beats pivoted GGA on 200/200 items at the same cap. Removing it removes the kill check that the early harm
    is only the pivots'' byte cost.'
  first_pass: 'Stage-1 entry 1. The second source (the literature map) has no hybrid papers, so it neither answers nor contradicts
    the entry. Reading GGA''s full text sharpened it: pivots are whole FP16 heads that cost bytes, and the cost function is
    summed over time, so the crossover could be pivot overhead rather than drift. That alternative is now the first kill step.
    I dropped arXiv:2609.30950 (Gramian) and arXiv:2609.38169 (STEPQuant) from source: both make the same static prediction
    as GGA. They stay only as arms.'
  thesis: 'T-4 (hybrid W/KV/state allocation). New sub-question: should the allocation unit be (head, decode window) rather
    than head?'
  hypothesis: 'Head sensitivity (window-restricted GGA cost) is non-stationary. Heads whose state is still filling dominate
    early windows, and long-lived heads dominate late ones. Prediction: the Spearman rank correlation of the 2B head-sensitivity
    vector between windows [0,256) and [1024,4096) is < 0.6. A window-scheduled allocation at equal counted peak bytes lowers
    NLL against no-pivot GGA in BOTH the early and the late window. A raised head improves only future write-backs; lost information
    is not recovered.'
  rival: GGA, STEPQuant and the Gramian rule all treat sensitivity as one constant per head. They predict a cross-window rank
    correlation ≥ 0.8, and no-pivot GGA shows no early harm. A schedule then gains nothing in any window (difference CI contains
    0), and E-0049's early harm is pivot byte overhead. Scale-state feedback (2610.15139) predicts harm that grows with position,
    i.e. no early-window loss for any allocator.
  estimand: 'Primary: Spearman rho of per-head window-restricted GGA cost between the early and late windows (Qwen3.5-2B).
    Secondary: per-window trace-NLL difference, schedule minus no-pivot GGA, at equal counted bytes.'
  poc: 'Step 0 (CPU, ~0 GPU-h): re-bin E-0049''s stored per-token NLL for no-pivot GGA vs uniform by window. If no-pivot GGA
    has no early harm (CI contains 0 in the first 1,024 tokens), the crossover was pivots: stop. Step 1: Qwen3.5-2B, 200 non-verdict
    math thinking traces of ≥4,096 tokens. Compute per-head adjoints restricted to 3 windows; bootstrap CI over traces; ~4
    GPU-h. Step 2 (only if rho < 0.6): arms are uniform, no-pivot GGA, pivoted GGA, Gramian/STEPQuant-style static allocation,
    and the window schedule, all at 4.25 b/v counted (codes + scales + pivots). Endpoints: per-window NLL on 200 2B traces,
    then greedy accuracy on 300 fresh Qwen3.5-4B MATH-500 items. E-0049''s paired NLL SE is ~0.0006, so 200 traces resolve
    0.002 differences. ~20 GPU-h. Total ≤ 25 GPU-h.'
  win_kill: 'Kill A: step 0 shows no early harm for no-pivot GGA. The ''pivots cost bytes'' account then explains the observation;
    record it against GGA''s pivot design and stop. Kill B: rho ≥ 0.8 (the threshold where a static ranking keeps more than
    80% of the per-window ranking). Static allocation is then sufficient and T-4 stays per-head. Win: rho < 0.6 AND the schedule''s
    per-window NLL upper CI is < 0 against no-pivot GGA in both windows AND 4B accuracy is not worse (lower bound > -0.02).
    The hybrid allocator''s search space then becomes (head × window), and the GGA/STEPQuant static designs are shown to be
    suboptimal at matched bytes.'
```
