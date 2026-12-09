# Candidates (anonymous, random order)

## K1
```yaml
- title: Does hybrid retrieval depend on the weights that write the pre-attention spike, not on attention W_q/W_k?
  root_question: In a GDN+attention hybrid under weight rounding, is long-context retrieval accuracy set by the GDN-layer
    weights that write the pre-attention massive-activation spike (which full attention turns into a sink), rather than by
    the attention query/key weights that set retrieval in dense transformers?
  contribution: 'If it wins: in hybrid LLMs, retrieval under weight quantization depends on a handful of GDN out_proj/MLP
    tensors directly upstream of each attention layer, not on the attention projections. Byte-capped allocators (Nemotron-style
    sensitivity search, KL lens, community builds that keep GDN or attention at FP8) would protect those few tensors instead
    of whole layer types.'
  source_type: bridge (our observation x a paper's account)
  source: 'arXiv:2608.12149: pre-attention spikes sit in the linear layer just before each full-attention layer (sink alignment
    99.4-100%); deleting the 4 largest spike coordinates cuts the 10-task mean from 51.63% to 29.43%, with retrieval hit hardest;
    no quantization studied. Removing it removes the hypothesis. E-0056 / E-0044 (Qwen3-8B, audit pass): FP16 W_q/W_k of 16
    retrieval heads recover 0.485 of copy divergences vs 0.215 for random heads, and all W_q/W_k recover 0.60-0.67. This is
    the rival transferred to hybrids; removing it leaves no strong rival and no byte-matched W_q/W_k arm. arXiv:2609.04098:
    out_proj has the largest single-projection output error (12.7%), measured by layer-output error, not by layer position.
    This supplies the position-blind null arm (random-layer out_proj); without it the null would be a strawman.'
  first_pass: 'Comes from entry 1. The second source (E-0056/E-0044) supplied a measured rival: in transformers, retrieval
    rests on attention W_q/W_k. E-0047 showed hybrid retrieval failures are whole wrong records bounded by the attention side,
    which made a GDN-key-row-only mechanism unlikely to be the main pathway. Searching for a GDN-side pathway that feeds attention
    found arXiv:2608.12149.'
  thesis: 'T-4 with T-1: which layer types set accuracy per benchmark under a byte cap'
  hypothesis: 'Write-sink-cancel: the GDN-layer projection writing the spike (out_proj or MLP down_proj of the layer just
    before each attention layer) must keep the spike''s size and direction for the attention sink to form. Rounding those
    rows distorts the sink, which spreads attention mass and causes wrong-record retrieval. Prediction at matched bytes: an
    8-bit restore of the spike-writing tensors in the ~6 pre-attention layers recovers >=0.15 more of the retrieval gap than
    an equal-byte restore of attention W_q/W_k, and >=0.15 more than equal-byte out_proj restores in random non-pre-attention
    GDN layers. GSM8K recovery differs between arms by less than 2 pp. Mediator: the arm''s recovery tracks the relative error
    of the top-4 spike coordinates and the sink attention mass.'
  rival: 'Attention W_q/W_k (our E-0056/E-0044, transferred to hybrids): retrieval depends on query-key matching, so the W_q/W_k
    restore recovers the most and the spike-writer restore recovers about as much as random out_proj. Position-blind sensitivity
    (arXiv:2609.04098, KL lens arXiv:2604.13440): sensitivity follows projection type and output error, not position relative
    to attention, so pre-attention and random-layer out_proj restores recover the same.'
  estimand: Recovery fraction on RULER MK-NIAH at 16K, (acc_arm - acc_base)/(acc_ref - acc_base), for the spike-writer restore
    minus the equal-byte attention W_q/W_k restore (paired over items)
  poc: 'Qwen3.5-2B (layout assumed to be 3:1 with ~6 attention layers, unverified). Base: all linear weights 3-bit group-128
    GPTQ; ref: all 8-bit. Equal-byte 8-bit restore arms: (1) out_proj of the pre-attention GDN layers; (2) MLP down_proj of
    the same layers (to locate the writer); (3) attention q_proj/k_proj; (4) out_proj of position-matched random non-pre-attention
    GDN layers (3 draws). 400 RULER MK-NIAH items at 16K plus 300 GSM8K items, greedy, value-extracting parser (E-0035 lesson).
    Paired bootstrap SE on the recovery difference is about 0.05 when the base-to-ref gap is >=10 pp. Logs the spike top-4
    coordinate error and sink mass per arm. About 7 arms x 700 generations: about 6-10 GPU-hours on one 80 GB GPU.'
  win_kill: 'Precondition: the base-to-ref retrieval gap must be >=10 pp, or the base drops to 2.5-bit. E-0047 suggests hybrids
    lose little retrieval, so this may fail, and then T-4 retrieval allocation in hybrids is moot. Win: arm 1 or 2 beats both
    arm 3 and arm 4 by >=0.15 recovery (3 SE), the GSM8K difference is <2 pp, and recovery correlates with spike error. Allocators
    then spend retrieval bytes on the spike writers, and the published layer-type rankings are wrong for retrieval. Kill:
    arm 1 or 2 is no better than arm 4. The sink pathway then is not a weight-precision bottleneck, and if arm 3 wins, the
    transformer W_q/W_k result carries over to hybrids, so the attention-side allocation stands.'
```

## K2
```yaml
- title: When the erase and write share one rounded key, does retrieval error grow with the number of stored pairs?
  root_question: When GDN key rows are rounded, does the shared erase/write key leave residual interference that grows with
    the number of stored associations (load), or does the delta rule bound the error at a load-independent plateau?
  contribution: 'If it wins: weight-rounding error in delta-rule mixers grows with memory load, not position. The ''GDN survives
    4-bit'' account holds only at low load, and the k rows of in_proj_qkv need bits that the q and v rows do not, for multi-key
    retrieval only. This argues for the decoupled keys of GDN-2 as a quantization-robustness property.'
  source_type: lit-lit (papers disagree)
  source: 'arXiv:2609.04098: the delta rule bounds state error at a ~12.6% plateau over 32K tokens; q/k/v are pooled; RULER
    NIAH saturated at 100; no load sweep. Removing it removes the rival. arXiv:2605.22791: leaves open which operation in
    pretrained GDN fails when its shared key projection is rounded. Removing it removes the motivation for separating k from
    v and q, but the test is unchanged. E-0047 (feasibility, no audit): hybrid retrieval errors are whole wrong records, and
    4-bit state writeback causes only 0.030 / 0.005 of them. This sets the second rival, that retrieval is attention-bounded
    and GDN-side errors do not matter at any load; removing it removes the arm comparison with attention.'
  first_pass: Entry 1. The second source added the attention-bounded rival (E-0047, consistent with arXiv:2611.38968's finding
    that NIAH is bounded by the KV cache). It is now the second gap because a whole-wrong-record failure pattern favours attention-side
    causes.
  thesis: 'T-4: which layer types set accuracy on retrieval vs reasoning'
  hypothesis: 'With key-direction error epsilon, the erase misses a fraction of order epsilon^2 of each old association. For
    N stored pairs the residual interference grows like N*epsilon^2 until the gates decay it. Prediction: k-only rounding
    (3-bit) loses more MK-NIAH accuracy as pairs rise from 1 to 64 at fixed 16K, with a loss slope >=3x that of v-only and
    q-only rounding at matched bytes.'
  rival: 'Erasure plateau (arXiv:2609.04098): the k-only, q-only and v-only loss curves are flat in N and similar. Attention-bounded
    retrieval (E-0047, arXiv:2611.38968): all GDN-row arms lose <2 pp at every N.'
  estimand: Slope of MK-NIAH accuracy loss vs log2(pairs) for k-only minus v-only rounding (pp per doubling)
  poc: 'Qwen3.5-2B. Arms: k-rows only, q-rows only, v-rows only of all GDN in_proj_qkv at 3-bit (equal bytes), rest BF16,
    plus BF16 ref. RULER MK-NIAH/MV-NIAH at 16K with 1, 4, 16, 64 pairs, 200 items per cell: 3,200 generations. SE on the
    slope difference is about 1 pp per doubling. About 4-6 GPU-hours.'
  win_kill: 'Win: k-minus-v slope >=3 pp per doubling (3 SE) and the BF16 curve stays flat. GDN k rows then get retrieval
    bytes, and the ''GDN survives 4-bit'' claim is restricted to low load. Kill: all slopes within 1 pp and losses <2 pp.
    The delta-rule rounding is then harmless to retrieval at any load, and GDN in_proj bytes can be cut for retrieval benchmarks.'
```

## K3
```yaml
- title: Does preserving the reader’s query buy more retrieval accuracy per byte than preserving the stored records?
  root_question: Can the source of a wrong-record answer be identified before deployment well enough to choose a better weight
    allocation than output-Fisher sensitivity at the same stored bytes?
  contribution: If the hypothesis wins, hybrid-model quantizers could use a short synthetic lookup to identify weights that
    preserve record selection. The actionable result would be a gain in generated-answer accuracy from a locked allocation,
    alongside an intervention that explains the gain.
  source_type: bridge (our observation x a paper's account)
  source: 'E-0047, unaudited feasibility line: the observed hybrid lookup errors returned whole wrong records. Removing this
    observation removes the empirical reason to use record identity as the primary endpoint. It supplies no estimate of weight
    sensitivity. Zeng et al., arXiv:2611.01909, §§4.2 and 5.1: changing the address representation redirected 97–99% of clean
    lookups, and the authors already crossed reader queries and keys after removing an address block. Removing this paper
    removes both the causal basis for the proposed score and the evidence that query transplantation alone would repeat a
    known result. GateSight, arXiv:2610.14754v2, abstract: recurrent signals measured before a question arrives predict the
    future utility of stored KV entries. Removing it removes the specific reason to test damage to the record-side keys AND
    values, even when the weights implicated by a probe belong to GDN. Choi, WarpQuant, Qwen3.5-4B results: removing this
    report would replace a demonstrated same-family, byte-priced weight allocator with a weaker generic sensitivity baseline.'
  first_pass: The stage-one query-switch score does not survive unchanged. A quantized model can redirect its answer under
    a donor query even when both original answers are wrong. Conversely, clean downstream keys can rescue an error that originated
    in an upstream recurrent block. The surviving claim concerns which intervention removes an accuracy loss caused by ordinary
    weight rounding, and whether that distinction changes a prospective allocation. There is no grounded prediction here about
    math or long-context QA.
  thesis: 'T-4 with T-1: a retrieval-specific weight-allocation metric for GDN–attention hybrids.'
  hypothesis: On a common low-bit backbone, some packs fail because the final question produces the wrong reader query while
    the correct value remains accessible. Compare two equal-byte packs. Choose the one with the smaller signed loss in exact-match
    accuracy when its own reader query replaces the clean same-question query against the same clean record KV. The prediction
    is that this pick beats the output-Fisher pick on intact held-out retrieval. Substituting clean queries into both intact
    packs should shrink that lead more than substituting clean record KV into both.
  rival: WarpQuant allocates recovery bytes by activation energy, weight residual and diagonal output Fisher. Its operational
    prediction is that its pick matches or beats the query-based pick on the same fresh prompts. A separate causal rival is
    that rounding corrupts the representation of the records before the question arrives. GateSight makes that route plausible
    but does not establish it under weight rounding. This rival predicts that restoring record KV shrinks the between-pack
    exact-match difference more than restoring the reader query does.
  estimand: Paired percentage-point difference in intact, greedily generated record exact match on Qwen3.5-4B, query-based
    locked pick minus locked WarpQuant pick, at equal packed weight bytes.
  poc: 'Develop on 2B using generated records. Offer both selectors the same recovery format, byte cap, calibration prompts
    and candidate packs, including WarpQuant''s own allocation. Vary eligible projections across GDN, attention and MLP. Charge
    indices, scales, padding and high-precision exceptions. Hold activations and both runtime memories at the same precision.
    Freeze the reader-localization rule on 2B and apply it anew on disjoint 4B calibration data. For each pack cross clean
    versus candidate reader queries with clean versus candidate prefix KV at the localized readers. Substitute the post-normalization,
    positional query only; keep the fused output gate native. Score the generated value in every arm. Include a native-to-native
    sham and score intact calibration exact match as a cheap competing selector. Before looking at verdicts, lock all picks.
    Use 1,024 independent fresh 4K-token record lists with one randomly requested key and a distinct single-token value per
    record. All 1,024 are eligible, including clean-model failures. With 10% paired discordance, the approximate 95% half-width
    on the primary difference is 1.9 points; at 25% it is 3.1. Report measured discordance, a paired interval, and calibration
    GPU-seconds per pack. Planning estimate: 24–48 A100 GPU-hours including development and the crossed diagnosis on the locked
    picks. Timing and discordance are unmeasured.'
  win_kill: Advance the metric only if its intact accuracy gain over WarpQuant has a positive paired 95% lower bound, it improves
    on the cheaper intact calibration selector, and clean-query substitution shrinks the lead more than clean-KV substitution.
    Zero is the decision boundary because packed bytes are equal. A gain with the opposite rescue pattern rejects the proposed
    mechanism. A query rescue without a selection gain leaves WarpQuant as the allocator. Identical picks give zero selection
    benefit at this cap. An interval spanning zero is inconclusive.
```
