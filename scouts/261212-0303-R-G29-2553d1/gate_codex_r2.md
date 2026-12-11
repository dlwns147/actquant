**K1 — REJECT as submitted. Class: strong.** E-0101 resolves the earlier PARK against the original long-input test. The replacement asks a valuable question, but its primary WIN can still be satisfied by a model that never checks whether an earlier conclusion agrees with its current derivation. A larger pilot cannot resolve that ambiguity.

My earlier objection was that “a stopping cue carried by those rows could produce the same result.” The revision answers with “the same rows recomputed in BF16 with an in-distribution wrong value — one the model itself produced in another sample.” This rules out a cue that works equally well for every value. It leaves a concrete rival: **an intact answer-shaped span encourages stopping, and a splice that conflicts with the unchanged suffix delays it.** The later KV rows and hybrid recurrent state were computed on the original trace. A wrong value sampled on another trajectory can be plausible there yet surprising in this one.

For example, suppose 40% of continuations close after the matched-control restoration, 52% after the true restoration, and 44% after the wrong-value restoration. C1 is +12 points and C2 is +8, above half of C1. With sufficiently narrow intervals, verification wins by the written rule. Yet a generic stopping cue worth 12 points and an eight-point penalty for an inconsistent cache splice produce those exact rates. The decisive comparison would vary whether the restored value **agrees with the current derivation** independently of whether it **reproduces the original cached value**. A reversal when the current derivation changes would distinguish the accounts. Until then, C2 can establish value sensitivity on the selected prefixes. It cannot establish verification as a prerequisite for stopping.

| Earlier objection | Judgment on repair 2 |
|---|---|
| The long-input pool could not resolve the KVTuner margin. | Resolved by withdrawal. E-0101 found 89 eligible hybrid items and zero dense items. At 89, an observed tie clears −2 points only below roughly 0.93% discordance. Short-input MATH with 32K output asks a different question. The 89 descriptive results cannot support a G-25 long-input deployment claim. |
| Age, recoverable-cap prevalence and unequal repair energy could explain the result. | The source comparison and early-answer share are gone. C1 now compares spans within one prefix, matched on age, size, token type, removed error and attention mass. That answers the original objections at the level of those measured quantities. Total attention and squared error still allow different heads to carry the correction. C2 introduces the separate splice issue above. |
| Compare the method against full PM-KVQ at an attainable common peak. | The revision keeps official PM-KVQ and charges the BF16 rows, windows and metadata to the peak. MiKV supplies a meaningful attention-based rival. Equal peak and the online extractor’s precision remain pilot measurements. Even a precise extractor can identify an answer-shaped span containing an incorrect conclusion. [PM-KVQ §§3.1–3.4](https://arxiv.org/html/2505.18610v2#S3) · [MiKV §3.3](https://arxiv.org/html/2402.18096v1) |
| Price the actual decision and align WIN with the practical claim. | Removing KVTuner non-inferiority resolves the old pricing problem. The new pilot measures discordance only for conclusion protection versus PM-KVQ, while WIN also requires superiority over heavy hitters. The five-point cap reduction is now required, but the claimed five-point **accuracy** gain and superiority over matched-age random rows are both absent from WIN. An age-based policy could tie conclusion protection and still lose to neither of the required comparators. Dropping the random arm would leave that explanation untested. |
| An interval spanning the boundary is inconclusive. | The revision still gives conflicting instructions: it drops the content hypothesis whenever C1’s interval includes zero, then calls boundary-spanning intervals inconclusive. An interval containing both zero and a ten-point rescue settles neither prediction. |

The closest new precedent is more specific than *Thought Anchors*. Section 4.4 and Table 7 of *Does Accuracy Equal Evidence?* replace a reasoning block with “an in-domain wrong-chain block sampled from another seed” and measure answer stability and adoption of the injected error under cache compression. That establishes precedent for the donor operation. Its endpoint is the answer after a supplied reasoning trace. **Spontaneous closure after selective KV restoration remains open.** The deployment novelty is similarly specific: *Think Clearly* already uses reasoning content to select cached chunks, and ThinKV assigns compression by thought type. The open method question is whether an online conclusion extractor spends scarce BF16 bytes better on this workload. [Does Accuracy Equal Evidence?, §4.4 and Table 7](https://arxiv.org/pdf/2608.01631) · [Think Clearly, §§3–4](https://aclanthology.org/2025.findings-emnlp.1169.pdf) · [ThinKV](https://arxiv.org/html/2510.01290v1)

```gate
gate:
  - id: "K1"
    verdict: REJECT
    class: strong
    pattern: "strawman-rival"
    parent: ""
    missing: ""
    searched: >-
      2026-12-12. Reused the earlier prompt/trace precision, loop-onset, thought-anchor and conclusion-restoration searches,
      the 2026-12-10 ThinKV search, and the revision's MiKV search. Searched the new operation under
      “KV cache patching wrong intermediate answer counterfactual chain of thought reasoning conclusion content swap termination consistency”
      and checked wrong-chain span replacement under KV compression.
    nearest: >-
      arXiv:2608.01631 §4.4 Table 7, wrong-chain span replacement; arXiv:2506.19143, sentence resampling and attention suppression;
      ACL:2025.findings-emnlp.1169 §§3–4, reasoning-chunk retention; arXiv:2402.18096 §3.3, mixed-precision importance cache.
      E-0096 audited HOLD; E-0097/C-0163 audited KILL, G-0171; E-0098 running in the reviewed index;
      E-0101 exec_1 returned the long-input test for revision.
    shown: >-
      Wrong-chain donors, sentence-specific interventions and content-sensitive cache retention have published precedents.
      E-0096 located losses in unfinished thinking. E-0097 tested the calibration score inside a layer allocator.
      Its G-0171 revival condition does not establish an answer to conclusion-row protection.
      E-0101 settled the eligible-pool objection for the withdrawn long-input decision.
    open: >-
      Does spontaneous closure track agreement between the stored conclusion and the current derivation independently of splice disruption?
      At the same measured peak on short-input, long-output MATH, does online conclusion protection deliver the claimed accuracy and cap gains
      over PM-KVQ and outperform the same bytes spent on age-matched or heavy-hitter rows?
    reason: >-
      Restoring the original value simultaneously restores agreement with the cached suffix and recurrent state.
      A content-insensitive stopping cue plus a generic penalty for a conflicting splice can satisfy both C1 and C2.
      The deployment rule also admits a win when matched-age protection ties CRP and the accuracy gain is below the claimed five points.
      These are properties of the registered contrasts. Measuring more prefixes or pilot discordance does not resolve them.
    contribution: >-
      Evidence that closure follows agreement with the current derivation would identify a reason to protect particular trace content.
      A matched-peak policy win would independently justify protecting extractor-selected rows on this workload.
      A decisive policy loss would retire that allocation at this tier while leaving the verification question open.
    repair: >-
      For the mechanism, cross agreement with the current derivation against agreement with the original cache, or narrow the conclusion to value-sensitive closure.
      For a standalone method claim, require the practical accuracy and cap gains actually claimed, retain the age-matched comparison if claiming content selectivity,
      and price the heavy-hitter contrast on its own paired outcomes. Treat boundary-spanning intervals as inconclusive.
```

```searches
searches:
  - {date: "2026-12-12", query: "KV cache patching wrong intermediate answer counterfactual chain of thought reasoning conclusion content swap termination consistency", where: "web/arXiv", hits: ["arXiv:2608.01631"], open: "Wrong-chain replacement has been tested under compressed-cache replay. Spontaneous closure after fixed-position conclusion-row restoration remains open."}
refs:
  - {id: "arXiv:2608.01631", title: "Does Accuracy Equal Evidence? Reasoning Faithfulness under KV Cache Compression", url: "https://arxiv.org/pdf/2608.01631", checked: "2026-12-12"}
papers:
  - {id: "arXiv:2608.01631", title: "Does Accuracy Equal Evidence? Reasoning Faithfulness under KV Cache Compression", date: "2026-08", result: "Section 4.4 and Table 7 replace a reasoning block with an in-domain wrong-chain block from another seed and find that cache policies differ in answer stability and adoption of the injected error.", assumption: "Fixed-trace replay permits comparison of access to previously written evidence.", endpoint: "Answer fidelity and bias after span replacement", open: "Spontaneous termination under selective restoration of old conclusion KV rows at fixed positions."}
```