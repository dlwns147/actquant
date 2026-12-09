# Candidates (anonymous, random order)

## K1
```yaml
- title: Does quantization help ICL classification by suppressing copying from the most similar demonstration?
  root_question: When a quantized configuration beats FP16 on many-shot ICL classification, is it because quantization error
    weakens induction-style copying of the most similar demonstration's label and shifts the decision to task recognition?
  contribution: 'If the hypothesis wins: departing from FP16 along the copying pathway can raise ICL accuracy, so FP16 fidelity
    is the wrong target for ICL. The ICL score should measure how a configuration shifts the balance between similar-example
    copying and task recognition, and its sign depends on the label set (coarse vs fine).'
  source_type: bridge (our observation x a paper's account); single strong observation, labelled as such
  source: 'E-0014: on TREC coarse the knapsack beats FP16 itself (0.789 vs 0.680), while TREC fine and Banking77 only match
    FP16 (R17). Without it there is no phenomenon; this is the only strong source. | Archive 12-02: under label renaming nearly
    all errors are same-class. Without it a label-token surface account could not be ruled out; this narrows the hypothesis
    to class decisions. | arXiv:2407.17011 (Zhao et al.): the correctness of similar examples'' labels matters most when the
    model does not recognise the task. Without it there is no prediction tying the gain to nearest-neighbour agreement. |
    arXiv:2604.01094: ablating 50 induction heads cuts successor recall from 0.98 to 0.28, against 0.90 for random heads.
    Without it there is no intervention set for the causal arm. | arXiv:2601.07891 (KVzap): pruning helps TREC, attributed
    to removing excess examples. Without it the rival is missing.'
  first_pass: Entry 3, unchanged in substance. The second source added the coarse-vs-fine contrast as a sign prediction and
    the same-class restriction.
  thesis: 'T-1: the ICL family'
  hypothesis: The knapsack-minus-FP16 accuracy gap is larger on queries whose embedding-nearest demonstration has a different
    gold label than on queries where it agrees. Ablating the top-k induction heads in FP16 reproduces at least half of the
    coarse-TREC gain. The sign reverses on fine-grained label sets.
  rival: KVzap's dilution account (removing competing demonstrations) and Zhao et al.'s task recognition. The gain is independent
    of whether the nearest neighbour agrees and grows with the number of conflicting demonstrations.
  estimand: 'Interaction: (knapsack − FP16 accuracy) with demonstration sets built so the nearest neighbour disagrees, minus
    the same with sets where it agrees, on fresh TREC-coarse-format queries.'
  poc: 'Qwen3-8B, 16K many-shot prompts, 500 fresh queries from the TREC train split x 2 demonstration constructions (nearest
    neighbour agreeing vs disagreeing, same demonstration count). Arms: FP16, knapsack-5.762 as comparator only, s0le, FP16
    with top-20 induction heads ablated, FP16 with random heads ablated. Label scored by log-prob. About 5,000 16K forwards,
    roughly 4-5 GPU-hours. Precision: about ±6 pp on the interaction.'
  win_kill: 'Win: interaction ≥ +8 pp with lower bound > 0 and induction ablation reproducing at least 50% of the gain. The
    ICL score then becomes a copying-vs-recognition measure, not fidelity. Kill: interaction CI includes 0, so the gain is
    dilution or recognition and the ICL score should target demonstration competition. Basis for 8 pp: the observed gain over
    FP16 is about 11 pp.'
```

## K2
```yaml
- title: Can a misleading demonstration change a class decision after the query loses access to it?
  root_question: Does mixed-precision compression sometimes improve in-context classification by preventing a misleading example
    from changing how later demonstrations are encoded?
  contribution: If supported, an example can impair classification even after its own cache entries become inaccessible. Allocation
    designers would have a reason to score the class information carried forward in later demonstrations, which a score based
    on the query’s attention to the original example would miss.
  source_type: bridge (our observation x a paper's account)
  source: 'observations.md:32,36. On TREC coarse the knapsack scored 0.789 against FP16’s 0.680. Under label renaming, nearly
    all errors retained their class identity. Removing these observations would remove the reason to study a beneficial compression
    effect and to score decoded classes after renaming.

    arXiv:2601.07891, §3.5 and Figs. 12–14. TREC drove much of Expected Attention’s apparent aggregate advantage. The authors
    suggest that excess demonstrations can hurt. Removing this passage would remove the published compression result for which
    the two causal routes imply different allocation decisions.

    2024.emnlp-main.192, intervention on in-context heads. Altering roughly 1% of heads moved classification accuracy from
    87.6% to 24.4%. The proposed mechanism reads label information by matching the query to demonstrations. Removing it would
    leave a weaker rival than direct competition for the query.

    2024.findings-acl.386, abstract and causal-mask analysis. Earlier examples can change later examples’ representations
    because their receptive fields differ. Removing it would remove the basis for preserving the later examples’ prefill while
    independently cutting the query’s access to the earlier example.

    '
  first_pass: Entry 2 survives with a different decisive test. The original label-state restoration could affect both the
    final query and every later demonstration, so either account could predict its sign reversal. KVzap’s TREC finding makes
    the distinction consequential. The revised test cuts the direct route after the later demonstrations have already been
    encoded.
  thesis: T-1, efficient per-benchmark search scores for Transformer W/KV/ThinK allocation.
  hypothesis: An early example that shares the query’s topic but has the wrong intent can bias the states of later, correctly
    labelled demonstrations. Compression can attenuate that carried-forward bias. Even with direct access to the early examples
    disabled, FP16 should therefore suffer a larger class-accuracy penalty from misleading topic overlap than the compressed
    allocation does. A 5 percentage-point difference is the prespecified effect worth pursuing, approximately half the historical
    10.9-point TREC-coarse gap. It is a decision threshold, not an estimate from those data.
  rival: Direct competition at the final query. Compression helps because a misleading example attracts less of the query’s
    attention. This account allows a substantial benefit with ordinary attention. Once all query and answer tokens lose access
    to the changed examples, it predicts zero compression-specific reduction in the conflict penalty if subsequent demonstrations
    carry no relevant trace. A general loss of sensitivity to all demonstrations could also shrink the penalty, so correct
    use of the underlying class rule is a necessary control.
  estimand: For each precision, define the conflict penalty as paired class accuracy with aligned topic overlap minus accuracy
    with misleading topic overlap. Estimate FP16 penalty minus compressed penalty, in percentage points, with direct query
    access cut in all four cells. The unit is an independently generated demonstration set and query.
  poc: 'Generate 512 independent, balanced 16K episodes for Qwen3-8B. In each pair, exchange equal-token-length topic phrases
    between two early demonstrations with different intents. Both labels remain correct. The gold query class, later demonstrations,
    class frequencies, positions and nonce label names stay fixed within the pair. Include all 512 episodes regardless of
    FP16 correctness or disagreement. Assign half in advance to one fresh, knapsack-independent allocation at 5.155 GiB and
    half to one at 5.762 GiB. The primary estimate averages these two fixed allocations equally.

    Prefill through the last demonstration separately for each content condition. Branch there, before processing any query
    or query separator. In the intervention branch, prevent every subsequent token in every layer from attending to either
    changed demonstration. The later demonstration caches remain available. In the ordinary branch, retain normal access.
    Keep the pruning mask and any scales shared across positions identical within a content pair for the causal contrast,
    so changed compression metadata cannot impersonate information carried by later tokens. Check the effect with native metadata
    in the ordinary branch. A matched early-span mask controls for removing the same number of positions.

    Score the first complete decoded class under a balanced label permutation, counting invalid outputs as wrong. On matched
    rule-reversal controls, change which intent the demonstrations assign to each label. An allocation that ignores demonstrations
    will fail to follow this reversal. No verdict items enter probe design.

    Report a paired interval clustered by episode. At n=512 its approximate 95% half-width is 1.96 times the observed SD of
    the per-episode contrast divided by √512. An SD of 0.5 gives ±4.3 points and an SD of 1 gives ±8.7. The experiment can
    be inconclusive. The main factorial uses about 34 million prefill tokens before controls. Plan 36–60 L40S GPU-hours including
    controls and smoke timing, with a hard stop at 64. Throughput and variance are unverified.

    '
  win_kill: 'Advance the carried-forward score only if the estimated effect is at least 5 points, its paired 95% lower bound
    exceeds zero, the ordinary branch shows a compression benefit on misleading examples, and the compressed model still follows
    the rule reversal. A positive contrast produced by worse performance on aligned examples alone fails this gate.

    If the ordinary effect is present and the direct-cut interval lies wholly within ±5 points, pursue direct exemplar competition
    as the cheaper score. If the ordinary benefit is absent, the rule control fails, or the interval spans both a negligible
    and a consequential effect, adopt neither score.

    For an advancing mechanism, freeze the probe and rank fresh allocations by correct class identity across the paired cases.
    Compare against an intact task-format probe given the same GPU-seconds per configuration, including prefill. Lock picks
    before fresh TREC-coarse, TREC-fine and Banking77 verdicts. Report each task separately against the unchanged knapsack
    and memory-corrected grid at both caps. Transfer the frozen procedure to Llama-3.1-8B. The two-allocation PoC alone cannot
    establish ranking quality or transfer.

    '
```

## K3
```yaml
- title: 'Excess ''unanswerable'' answers under quantization: a shift along a low-dimensional abstention direction, or lost
    evidence?'
  root_question: When a quantized long-context model over-abstains on answerable document QA, is the cause a configuration-specific
    shift along a mid-layer abstention direction (a control feature) or a loss of attention to the evidence span?
  contribution: 'If the hypothesis wins: over-abstention, a major source of QA-family losses under mixed-precision allocation,
    comes from small error components along a causal abstention direction, not from evidence loss. A per-configuration projection
    onto that direction is the QA-family score, which explains why total-fidelity readings mis-rank configurations. Allocation
    methods would protect the layers that write this direction.'
  source_type: bridge (our observation x a paper's account)
  source: 'Archive 12-02: at 4.548, qasper gives 60 vs 4 bare ''unanswerable'' on 178 prompts (knapsack vs s0le), with qasper
    -10. Without it there is no phenomenon to explain; this is the essential source. | E-0019: the knapsack has higher final-hidden-state
    error in total energy and competitor-subspace energy, yet wins. Without it there is no evidence that error magnitude is
    the wrong axis, and the rival would be plain fidelity. | arXiv:2611.20441: an abstention direction from difference of
    means over counterfactual pairs; steering it in middle layers raises or lowers abstention across perspectives. Without
    it there is no causal handle, and the test becomes an association.'
  first_pass: New in stage 2. It answers the first pass's search (no study of quantization-induced abstention) with our qasper
    observation.
  thesis: 'T-1: the QA / RAG families'
  hypothesis: For answerable items, the excess abstention rate of a configuration over FP16 is set by the mean projection
    of its mid-layer activation shift at answer onset onto the FP16 abstention direction. Removing only that component of
    the shift (at test time, in the quantized model) removes at least half of the excess bare 'unanswerable' answers, while
    restoring the FP16 KV cache over the gold evidence span removes less than a quarter.
  rival: 'Evidence loss (the retrieval/attention-recall account behind query-aware KV methods): abstention follows when attention
    to the evidence span degrades. Restoring evidence-span FP16 KV then removes most excess abstentions, and ablating the
    direction does not, or it produces wrong answers instead.'
  estimand: Fraction of excess abstentions (quantized minus FP16, answerable items) removed by ablating the direction component,
    minus the fraction removed by restoring the evidence-span KV.
  poc: 'Qwen3-8B, 16K, qasper-format prompts built from the Qasper train split (task-format inputs; verdict items held out).
    About 400 answerable items with annotated evidence. Direction: difference of means over answerable vs unanswerable train
    pairs, validated by steering FP16 (it must move abstention by at least 20 pp). Arms on 2 configurations with high abstention
    from a knapsack-independent pool at 4.548: plain, +direction ablation, +evidence-KV restore; plus FP16. Greedy decoding,
    64 tokens, abstention by exact parser. Expect about 60-100 excess abstentions per configuration, so the paired difference
    is estimated to about ±12 pp. Estimated cost: about 6-8 GPU-hours including direction fitting and smoke.'
  win_kill: 'Win: estimand ≥ +0.25 with lower bound > 0, and ablation not turning abstentions into wrong answers at more than
    half the rate it removes them. The QA score then becomes the projection onto the control direction. Kill: estimand ≤ 0
    or its CI includes 0 with evidence restore ≥ 50%. The QA score should then measure evidence-attention recall. Either outcome
    decides which score the QA family gets.'
```

## K4
```yaml
- title: Copy failures under W+KV quantization are decode-time pointer slips at ambiguous k-grams, not record-selection failures
  root_question: When a quantized long-context Transformer fails to copy a record correctly, does the error come from choosing
    the wrong record (retrieval heads) or from the content-matching copy step slipping when the last emitted k-gram also occurs
    elsewhere in the context?
  contribution: 'If the hypothesis wins: long-context copy accuracy under quantization is lost at content-matched copy steps
    whose k-gram prefix is ambiguous, not at record selection. A cheap teacher-forced score of how well the induction (copy)
    heads keep pointing to the right next token at ambiguous positions ranks configurations on retrieval/copy tasks. KV and
    weight allocation work (Block-GTQ, KVTuner, retrieval-head-protecting schemes) would protect query weights and the copy
    circuitry instead of minimising logit error on retrieval heads.'
  source_type: bridge (our observation x a paper's account)
  source: 'E-0022: 70.3% of 1,602 json_kv failures share the gold value''s first characters, then diverge. Without it there
    is no evidence that the error happens mid-copy, and the question falls back to record selection. | E-0029: 9.0% of failures
    join the target''s first 8 characters to a suffix unique to another record; knapsack 0. Without it the specific prediction
    (slips land in sibling records) loses its basis. | E-0056: retrieval-head W_q/W_k restore 0.485 vs random heads 0.215,
    but most rescues do not move the selected-head margin across zero; splices favour weights, near-misses favour cache. Without
    it the rival (selection margin) is not contradicted and the gap has no reason to exist. | E-0044: byte-matched targeted
    key restores recover 0.217, against 0.60-0.67 for FP16 W_q/W_k. Without it the emphasis on the query side (decode-time
    queries) has no basis. | arXiv:2407.10949: content-based (induction) copying assumes each token has a unique n-gram prefix,
    and models switch to content matching once the prefix match reaches 3 tokens; induction-like models degrade severely on
    repetitive data. Without it there is no mechanism-based prediction of where slips occur, so the test becomes an association.'
  first_pass: Entry 2. The second source showed the head-patching test was already run (E-0044/E-0056) and that rescues do
    not cross the selection margin. That moves the mechanism from record selection to the decode-time copy pointer.
  thesis: 'T-1 (per-benchmark search score): the retrieval/copy family'
  hypothesis: 'At decode step t, the chance of diverging grows with A_t: the number of other context positions whose preceding
    k tokens (k=1-3) match the last k emitted tokens. Quantization noise on the query-key matching that copy heads use turns
    this ambiguity into slips; FP16 resolves it. Predictions: (1) in quantized configurations, planting a shared k-gram at
    a fixed answer offset in one distractor record raises divergence at that offset by at least 2x compared with a unique
    k-gram, while FP16 stays flat; (2) splices land on the record that shares the k-gram; (3) a teacher-forced score per configuration
    (copy-head attention to the correct next-token position at ambiguous steps, on task-format synthetic items) ranks the
    pool''s json_kv accuracy better than a retrieval-head selection-margin score.'
  rival: Retrieval-head record selection (the DuoAttention retrieval-head account; Block-GTQ-style logit error). Given the
    record, divergence does not depend on local k-gram ambiguity, so planting a shared k-gram changes nothing beyond FP16,
    and rescues act through the selection margin.
  estimand: 'In quantized configurations: the ratio of divergence rate at the planted offset under a shared k-gram to the
    rate under a unique k-gram, for the same base prompt, record and offset.'
  poc: 'Qwen3-8B, 16K, fresh synthetic json_kv-format prompts, not verdict items. 1,000 base prompts x 2 variants (shared
    vs unique 3-token k-gram planted at value characters 8-12 by editing one distractor record). Arms: FP16, knapsack-5.762
    as comparator only, 4 band-uniform draws from E-0022''s pool (about 40% failure, so several hundred divergences each).
    Greedy decoding, 64 tokens, scored by a value-extracting parser (lesson from E-0035), with a paired McNemar test per arm.
    Precision: with about 100 or more planted-offset divergences per arm, a 2x ratio has a 95% lower bound near 1.5. A secondary
    check computes the teacher-forced score on 20 pool configurations x 200 items. Estimated cost: about 8 GPU-hours of generation
    plus 3 for scoring plus a smoke test, about 12 GPU-hours on L40S.'
  win_kill: 'Win: pooled ratio ≥ 2 with 95% lower bound > 1.5 in the quantized arms, FP16 ratio CI including 1, and the teacher-forced
    score beating the selection-margin score on Spearman correlation with pool json_kv accuracy (bootstrap lower bound > 0).
    The retrieval-family score then becomes copy-pointer fidelity at ambiguous steps, and allocation moves toward query weights
    and copy heads. Kill: ratio CI includes 1. Copy failures are then selection-driven, and the retrieval score should stay
    selection-based. Basis for the 2x threshold: the shared-prefix failure share (70.3%) would be implausible if ambiguity
    contributed less than a doubling.'
```
