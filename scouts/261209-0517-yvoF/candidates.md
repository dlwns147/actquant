# Candidates (anonymous, random order)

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

## K2
```yaml
- title: 'Low-bit weights in GDN hybrids break retrieval through two circuit roles: malformed copies from the Encode block,
    wrong records from the Address block'
  root_question: In GDN+attention hybrids, do low-bit weights cause malformed-copy failures through the early Encode block
    and wrong-record failures through the Address block? If so, do gradient-saliency allocators, which rank single weights
    or rows, systematically starve the Address role?
  contribution: 'If it holds: a weight allocator for hybrids built from the retrieval circuit beats per-weight end-loss saliency
    (TaCQ, GuidedQuant) at the same bytes on multi-record retrieval, with no loss on single-record lookup. Hybrid PTQ papers
    and practitioners (who now keep GDN in/out projections at FP8 by habit) would then budget bits per role in the circuit
    instead of per salient weight. For us, the T-4 weight metric becomes role-structured, with one term per failure mode a
    benchmark actually shows.'
  source_type: bridge (our observation x a paper's account)
  source: '(1) E-0059 (feasibility, unaudited, 100 items/arm). Qwen3.5-2B at 3-bit RTN weights, group size 128: lookup-8K
    errors are mostly malformed and MK-NIAH-16K errors mostly wrong needles. The answer-Fisher bytes sit in layers 0-3 and
    recover 0.86 of the lookup gap but only 0.58 of the MK gap. Without this there is no split between failure modes and no
    Fisher concentration to explain, so the question disappears. (2) arXiv:2611.01909 (Zeng et al.). In the Encode–Address
    circuit, deleting G0 or only its first layer collapses retrieval (0.01 / 0.05), and Encode patching restores swapped pairs
    in 0.98 of cases. Address-block final-position output or state redirects retrieval in 0.99 of pairs. For 2B the Address
    block is G3, with readers L15/L19/L23. Without it there is no mechanism and no Address location, and the hypothesis reduces
    to ''Fisher misses something''. (3) arXiv:2504.07389 (TaCQ) and arXiv:2505.07004 (GuidedQuant) are the strongest published
    saliency allocators at matched cost. Without them the rival is a strawman (our own Fisher). (4) E-0056 (Qwen3-8B, audit
    pass): the retrieval heads'' W_q/W_k recover 0.485, about the same as their FP16 key cache. This supplies the Transformer-derived
    rival arm (reader W_q/W_k). Without it, one arm and one discriminating prediction are lost.'
  first_pass: stage-1 entry 1. Stage 2 removed the super-weight rival (E-0059 already refutes it), added the E-0056 reader-W_q/W_k
    rival, and confirmed that no paper applies Encode/Address to quantization (two searches). Stage-1 entry 2 was dropped,
    for the reasons given above.
  thesis: 'T-4 (hybrid W/KV/state quantization), metric side shared with T-1. Field-level: is the right unit of weight sensitivity
    in hybrids a role in the retrieval circuit, rather than a single weight''s end-loss saliency?'
  hypothesis: '3-bit error in the Encode block (layers 0-2: GDN out_proj, MLP down_proj) corrupts token identity at context
    positions, which gives malformed copies. 3-bit error in the Address block (2B: G3, the GDN layers that build the final-position
    query) misdirects the reader, which gives whole wrong records. The gradient is concentrated at the answer tokens and is
    largest where identity errors pass straight into the copied bytes, so Fisher and TaCQ put about all their bytes into Encode.
    Quantitative predictions: (a) On the 3-bit model, FP16 Encode outputs at context positions only fix >=70% of malformed
    failures and <30% of wrong-record failures; FP16 Address output at the final position only does the reverse. (b) At +4.7%
    bytes, splitting bytes between Encode and Address in proportion to the two patching effects raises MK-NIAH gap recovery
    by >=0.15 over both Fisher and TaCQ, and lookup recovery stays within 0.05 of Fisher. (c) The reader layers'' W_q/W_k
    at the same bytes recover <0.25 of the MK gap, because the hybrid''s query is built upstream.'
  rival: Per-weight end-loss saliency (TaCQ, and GuidedQuant's output-channel Fisher) already picks the bytes that matter
    most. It predicts the split arm is no better than TaCQ/Fisher on MK-NIAH (difference <=0) and loses on lookup. Depth error
    accumulation (arXiv:2603.08747) predicts each patch fixes both failure types in proportion, with no crossover. The Transformer
    account carried over from E-0056 predicts reader W_q/W_k recover as much as Address bytes.
  estimand: Paired difference in the MK-NIAH-16K gap recovered (W8 to W3) between the Encode+Address split arm and the better
    of TaCQ or answer-Fisher at +4.7% weight bytes. Qwen3.5-2B, 3-bit RTN, group size 128, KV and state BF16.
  poc: 'Locating the Address block on 2B uses Zeng''s final-position transplant on synthetic 8-entry dictionaries (task-format
    inputs, no verdict items). Fresh held-out items: lookup-8K n=300 (about 190 3-bit failures) and MK-NIAH-16K n=600 (about
    125 failures). Arms: W8; W3; two patching arms (Encode outputs at context positions; Address output at the final position);
    +4.7% bytes to each of answer-Fisher, TaCQ (calibrated on task-format inputs), GuidedQuant-weighted rows, Address only,
    Encode+Address split, reader W_q/W_k, and random. A frozen parser labels each output correct, malformed (shares the gold
    value''s prefix then diverges, or is not a well-formed value) or wrong-record (another record''s whole value). With about
    125 MK failures, the paired SE on the recovery difference is about 0.04, so a 0.15 effect is detectable. Cost: about 9
    x 900 greedy short-answer generations at 8-16K on L40S, about 6 GPU-h; gradient and saliency passes about 3 GPU-h; patching
    about 2 GPU-h; smoke tests and overhead about 3 GPU-h. Total about 14 GPU-h, under the 64 GPU-h cap.'
  win_kill: 'Win: the patching crossover holds (thresholds in (a)) AND the split arm beats both TaCQ and Fisher on MK recovery
    with a paired 95% lower bound >0 (target >=0.15), with no lookup loss beyond 0.05 (lower bound). The thresholds come from
    E-0059''s 0.86/0.58 recovery asymmetry and the SE above. Outcome: the role-structured allocator becomes the T-4 weight
    method and goes to a prospective equal-byte trial against published hybrid baselines (PACE/GGA for the state, held fixed).
    Kill: the Address patch fixes <30% of wrong records, or the split arm is <=0 against TaCQ. Wrong records under low-bit
    weights do not come from Address; per-weight saliency stays the hybrid weight score and the effort moves to KV/state.
    Partial: the crossover holds but the allocation gain does not. The roles are real, but weight bytes cannot buy back Address,
    which points to state or activation precision at the query position as the lever.'
```
