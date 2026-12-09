# Candidates (anonymous)

## K1
```yaml
- title: Does the precision needed to retrieve a value depend on which key it belongs to?
  root_question: When early weight precision recovers a correct record in a hybrid model, can the required correction transfer
    between occurrences of the same value token, or must it preserve how that occurrence is bound to its key?
  contribution: If binding wins, an allocator calibrated on isolated token identities can miss consequential weight errors
    even when it covers every key and value in the task. Hybrid-model developers would have a reason to calibrate retrieval
    allocations on competing bindings and test the resulting picks against answer-token Fisher.
  source_type: bridge (our observation x a paper's account)
  source: 'E-0059, final observation line, feasibility only. On Qwen3.5-2B, restoring 4.7% additional bytes selected by answer-token
    Fisher recovered 0.86 of a 21-point W3-to-W8 gap on 16K multi-key retrieval. The 8K lookup gap was larger, but most errors
    there were malformed answers. Removing E-0059 removes the specific weight intervention and the reason to use wrong-needle
    retrieval as the primary task.

    arXiv:2611.01909, §4.3, Table 1. On Qwen3.5-9B, a token-wise linear replacement for the early Encode block retained 1.00
    dictionary retrieval accuracy while WikiText-2 perplexity rose from 10.6 to 44.7. Removing this result removes the experimentally
    successful token-local rival.

    arXiv:2612.01267, v1 §§2.1–2.2, Figures 2–3. After disrupting upstream context transport, restoring the historical attention
    key recovered nearly the entire clean logit margin. The paper also traced how two records sharing the immediately preceding
    word could be distinguished by an earlier word. Removing this result removes both the historical-key intervention and
    the requirement to hold the value''s immediate predecessor fixed.

    '
  first_pass: The token-identity versus binding question survives. The broad claim that GDN layers can bind context into source
    keys is already answered. E-0059 also rules out pooling the two retrieval tasks as interchangeable evidence. The revised
    test isolates the actual Fisher-selected weight correction at its point of injection and follows it through to a generated
    record.
  thesis: T-4 with T-1, early weight sensitivity and calibration for exact-record retrieval.
  hypothesis: The same early projection rows need different corrections when a value belongs to a different key, because their
    input activations carry identifying context. On fresh 16K multi-key items, a correction from the same binding should beat
    an equal-norm correction from a different binding by at least 5 percentage points in exact-record accuracy. Holding the
    historical attention keys at their W3 values should attenuate this advantage.
  rival: 'The token-wise Encode result motivates a narrower account of quantization damage: early precision restores a reusable
    representation of the value token, and later operations can bind it correctly. On the same prompts, once a correction
    is shown to work at the tested position, the two donors should rescue exact-record accuracy equivalently within 5 points.
    Both accounts allow restoring a clean attention key to help, so that intervention alone cannot decide between them.'
  estimand: Paired percentage-point difference in generated exact-record accuracy between same-binding and different-binding
    donor corrections, over all eligible host dictionaries.
  poc: 'Plan 512 independently generated 16K host dictionaries on Qwen3.5-2B, each with one prespecified query and distinct
    record values. Eligibility uses only prompt structure and tokenization. Retain W8 failures and W3 successes. Use W3 RTN
    group size 128 and BF16 KV/state as in E-0059. Freeze the Fisher row mask before generating items.

    For each host, construct two donors with the same value tokens at the same absolute positions and the same immediately
    preceding delimiter. Both donors permute unrelated records. One keeps each tested value''s identifying key and the other
    exchanges those keys. Counterbalance key identities and record order. At every record value, measure the local output
    correction from the restored rows on the donor''s W3 input, (W_restored − W3)x. Inject it at the corresponding host projection
    output. Match both donors to the host correction norm per site, with zero host corrections left at zero. This tests the
    context dependence of the weight error itself. A transplant of a whole hidden state would also transfer context computed
    by intact weights.

    Arms are W3, the intact Fisher restoration, host-own correction at value positions, and the two donor corrections. As
    a pathway check, repeat the donor contrast while clamping the attention keys written at those positions to the host''s
    unpatched W3 keys. Greedily decode under identical settings. Freeze a scorer that extracts one unambiguous value and distinguishes
    target, another listed record, malformed reply and unlisted value. Use the target indicator for the estimand.

    At 512 paired units, 20% donor-arm discordance gives an approximate 95% half-width of 3.9 points. Worst-case half-width
    is 8.7 points. Budget estimate is 24–56 A100 GPU-hours with donor projections cached, subject to a one-item timing smoke
    and a hard 64 GPU-hour limit.

    '
  win_kill: 'Five points is a decision threshold, approximately one quarter of E-0059''s 21-point multi-key deficit. First
    require a positive paired lower 95% bound for host-own correction versus W3 and for same-binding donor versus W3. Without
    both controls, donor equivalence is uninformative.

    Advance binding-aware calibration if the primary estimate is at least +5 points, its paired 95% interval excludes zero,
    the gain includes fewer wrong listed records, and key clamping measurably attenuates the donor contrast. If the controls
    pass and the entire primary interval lies inside ±5 points, advance token-local calibration for this intervention. If
    donor dependence survives key clamping, retain context dependence but drop the historical-key explanation. If full Fisher
    restoration helps while host-own correction fails, drop value-position repair as the explanation for that gain. Wider
    intervals leave the choice unresolved.

    A mechanism win earns a prospective allocation test only. Lock the indicated calibration procedure on 2B, then judge fresh
    4B items against answer-token Fisher and the published HybridQuant cache recipe with a common weight codec and matched
    total resident bytes, including scales and feedback buffers.

    '
```

