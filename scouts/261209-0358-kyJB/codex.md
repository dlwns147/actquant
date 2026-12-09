```gaps
gaps:
  - title: "Does preserving the reader’s query buy more retrieval accuracy per byte than preserving the stored records?"
    root_question: "Can the source of a wrong-record answer be identified before deployment well enough to choose a better weight allocation than output-Fisher sensitivity at the same stored bytes?"
    contribution: >-
      If the hypothesis wins, hybrid-model quantizers could use a short synthetic
      lookup to identify weights that preserve record selection. The actionable
      result would be a gain in generated-answer accuracy from a locked allocation,
      alongside an intervention that explains the gain.
    source_type: "bridge (our observation x a paper's account)"
    source: >-
      E-0047, unaudited feasibility line: the observed hybrid lookup errors returned
      whole wrong records. Removing this observation removes the empirical reason
      to use record identity as the primary endpoint. It supplies no estimate of
      weight sensitivity. Zeng et al., arXiv:2611.01909, §§4.2 and 5.1: changing
      the address representation redirected 97–99% of clean lookups, and the
      authors already crossed reader queries and keys after removing an address
      block. Removing this paper removes both the causal basis for the proposed
      score and the evidence that query transplantation alone would repeat a known
      result. GateSight, arXiv:2610.14754v2, abstract: recurrent signals measured
      before a question arrives predict the future utility of stored KV entries.
      Removing it removes the specific reason to test damage to the record-side
      keys AND values, even when the weights implicated by a probe belong to GDN.
      Choi, WarpQuant, Qwen3.5-4B results: removing this report would replace a
      demonstrated same-family, byte-priced weight allocator with a weaker generic
      sensitivity baseline.
    first_pass: >-
      The stage-one query-switch score does not survive unchanged. A quantized
      model can redirect its answer under a donor query even when both original
      answers are wrong. Conversely, clean downstream keys can rescue an error
      that originated in an upstream recurrent block. The surviving claim concerns
      which intervention removes an accuracy loss caused by ordinary weight
      rounding, and whether that distinction changes a prospective allocation.
      There is no grounded prediction here about math or long-context QA.
    thesis: "T-4 with T-1: a retrieval-specific weight-allocation metric for GDN–attention hybrids."
    hypothesis: >-
      On a common low-bit backbone, some packs fail because the final question
      produces the wrong reader query while the correct value remains accessible.
      Compare two equal-byte packs. Choose the one with the smaller signed loss
      in exact-match accuracy when its own reader query replaces the clean
      same-question query against the same clean record KV. The prediction is
      that this pick beats the output-Fisher pick on intact held-out retrieval.
      Substituting clean queries into both intact packs should shrink that lead
      more than substituting clean record KV into both.
    rival: >-
      WarpQuant allocates recovery bytes by activation energy, weight residual
      and diagonal output Fisher. Its operational prediction is that its pick
      matches or beats the query-based pick on the same fresh prompts. A separate
      causal rival is that rounding corrupts the representation of the records
      before the question arrives. GateSight makes that route plausible but does
      not establish it under weight rounding. This rival predicts that restoring
      record KV shrinks the between-pack exact-match difference more than
      restoring the reader query does.
    estimand: >-
      Paired percentage-point difference in intact, greedily generated record
      exact match on Qwen3.5-4B, query-based locked pick minus locked WarpQuant
      pick, at equal packed weight bytes.
    poc: >-
      Develop on 2B using generated records. Offer both selectors the same
      recovery format, byte cap, calibration prompts and candidate packs, including
      WarpQuant's own allocation. Vary eligible projections across GDN, attention
      and MLP. Charge indices, scales, padding and high-precision exceptions.
      Hold activations and both runtime memories at the same precision. Freeze
      the reader-localization rule on 2B and apply it anew on disjoint 4B
      calibration data. For each pack cross clean versus candidate reader queries
      with clean versus candidate prefix KV at the localized readers. Substitute
      the post-normalization, positional query only; keep the fused output gate
      native. Score the generated value in every arm. Include a native-to-native
      sham and score intact calibration exact match as a cheap competing selector.
      Before looking at verdicts, lock all picks. Use 1,024 independent fresh
      4K-token record lists with one randomly requested key and a distinct
      single-token value per record. All 1,024 are eligible, including clean-model
      failures. With 10% paired discordance, the approximate 95% half-width on
      the primary difference is 1.9 points; at 25% it is 3.1. Report measured
      discordance, a paired interval, and calibration GPU-seconds per pack.
      Planning estimate: 24–48 A100 GPU-hours including development and the
      crossed diagnosis on the locked picks. Timing and discordance are unmeasured.
    win_kill: >-
      Advance the metric only if its intact accuracy gain over WarpQuant has a
      positive paired 95% lower bound, it improves on the cheaper intact
      calibration selector, and clean-query substitution shrinks the lead more
      than clean-KV substitution. Zero is the decision boundary because packed
      bytes are equal. A gain with the opposite rescue pattern rejects the
      proposed mechanism. A query rescue without a selection gain leaves
      WarpQuant as the allocator. Identical picks give zero selection benefit
      at this cap. An interval spanning zero is inconclusive.
```

```searches
searches:
  - {query: "Qwen3.5 retrieval quantized weights address query patching quantization Encode Address alternative mechanism prefill keys attention old record Gated DeltaNet HybridQuant", where: "arXiv full text, especially §§4–5 and Fig. 4", hits: ["arXiv:2611.01909 Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models"], open: "The clean study already separates queries from keys after block removal. It leaves prospective selection under ordinary weight rounding open."}
  - {query: "GateSight recurrent memory anticipates attention memory salience predictor write gate KV before query address Qwen3.5 wrong record quantization", where: "arXiv, version 2 abstract and submission history", hits: ["arXiv:2610.14754 GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs"], open: "Predicting which entry can be evicted does not establish which weights preserve that entry's identity or content."}
  - {query: "Qwen3.5 quantization Gated DeltaNet key erase write quantized perturbations stale overwritten key retrieval memory editing weight quantization Gated DeltaNet-2 tied keys update equation", where: "arXiv, revised abstract", hits: ["arXiv:2605.22791 Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention"], open: "Separate learned gates help a newly trained architecture. This result gives no directional prediction for which operation fails when a pretrained shared key is rounded, so no second gap is proposed."}
refs:
  - {id: "arXiv:2611.01909", title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", url: "https://arxiv.org/html/2611.01909v1", checked: "2026-12-09"}
  - {id: "arXiv:2610.14754v2", title: "GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs", url: "https://arxiv.org/abs/2610.14754v2", checked: "2026-12-09"}
  - {id: "arXiv:2605.22791v2", title: "Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention", url: "https://arxiv.org/abs/2605.22791v2", checked: "2026-12-09"}
papers:
  - {id: "arXiv:2611.01909", title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", date: "2026-11", result: "Address transplantation redirects 97–99% of tested lookups. Section 5.1 separately intervenes on the reader query and keys.", assumption: "Controlled prompt pairs isolate the requested record.", endpoint: "Retrieval target and reader selectivity after clean-model interventions.", open: "The causal intervention has not established a weight-allocation ranking.", contradicts: ""}
  - {id: "arXiv:2610.14754v2", title: "GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs", date: "2026-12", result: "The revised abstract reports up to 98.8% of full-cache semantic accuracy at 10% cache retention on Qwen3.8 hybrids.", assumption: "Prefill write, decay and value-norm signals carry information about later KV use.", endpoint: "QA and reasoning accuracy under query-agnostic KV eviction.", open: "The dependency is predictive. Whether weight rounding damages record encoding through this route is unverified.", contradicts: ""}
  - {id: "arXiv:2605.22791v2", title: "Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention", date: "2026-11", result: "At 1.3B parameters and 100B training tokens, separate channel-wise erase and write gates gave the strongest overall result among the recurrent variants tested.", assumption: "Training can exploit independent control over the two parts of a memory edit.", endpoint: "Language modeling, commonsense and retrieval after training.", open: "No isolated erase-versus-write rounding intervention on the pretrained Qwen3.5 model was verified.", contradicts: ""}
```

E-0047 remains unaudited. WarpQuant reports a packed-equivalent payload for materialized weights. Equal realized bytes, usable mixed-precision packing on both target models, and runtime within the experiment cap remain unverified.