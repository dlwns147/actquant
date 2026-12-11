**K1 — PARK, class strong.** The revision removes my earlier reason for rejection. A source-blind age effect can explain a deployment win, but that win would still answer a serving decision: whether reserving more of the shared KV budget for generated tokens improves accuracy. The remaining gate is whether the eligible workload can resolve **both** comparisons required by the deployment WIN rule within 64 GPU-hours.

| Earlier objection | What the revision changes | Judgment |
|---|---|---|
| “A source-blind age effect can satisfy the entire WIN rule.” | “The deployment decision rests on (D)” and the causal comparison moves to a “matched control trace span” within the same prefix. | Resolved for deployment. A gain establishes the performance of the source-split policy on these lengths. The cause of that gain remains a separate question. |
| “The early-answer share of recovered caps has no adjustment for how many caps were recoverable in that stratum.” | “The early-answer-share prediction (ii) is dropped.” | Resolved. Both restoration arms now start from the same opportunity to close. The result applies to capped prefixes containing a verified earlier conclusion. |
| “Equal bytes also leave the two patches free to remove different amounts of quantization error.” | Controls now match span size, age, “removed K/V squared error within ±10%, and attention mass … within ±10%.” | This answers the scalar-error objection. A remaining rival concerns **which heads receive the correction** and how the corrected values change the stopping decision. |
| “Extending [E-0080] to the official allocator would discard part of the frontier comparator.” | The primary arms now include “official PM-KVQ at the tier” and KVTuner. | Resolved in the design. Preserve PM-KVQ’s progressive schedule, block allocation and calibration in the main comparison. E-0080 supplied a memory observation for the internal schedule. [PM-KVQ §§3.1–3.4](https://arxiv.org/html/2505.18610v2#S3) |
| “A 16K prompt with a 32K trace averages 3.33 bits.” | Only the top half of blocks use 4-bit trace rows. The others use 2 bits. | The new payload arithmetic is correct: \((16×2+32×3)/48=2.67\) bits. The proposed B16 measurement still has to establish the attainable common peak with discrete block widths, buffers, scales and state. |
| “400 items give a 95% half-width of about 4.4 points.” | The revision targets 700 eligible items and a five-point gain. | At 20% paired discordance, the new half-width is about 3.3 points. That supports the PM-KVQ superiority test. The KVTuner decision has a tighter, two-point margin and needs its own discordance estimate. |

**The decisive feasibility fact is attainable precision against KVTuner.** At 700 items and a true tie, 20% discordance gives an expected two-sided 95% lower bound near **−3.3 points**. Even 10% gives about **−2.34**. For an observed tie to clear −2, discordance must be below roughly **7.3%** under that interval convention. The reported 80% power concerns superiority over PM-KVQ alone. Count prompt-dependent items at **≥16K** first, since the proposed 14–18K bucket crosses the charter cutoff. A paired pilot at the actual B16 peak can then estimate KVTuner discordance and throughput on those items. The 700-item count, measured peak and 48 GPU-hour estimate are all still unverified.

**The secondary intervention can establish a narrower causal result.** Matching total attention mass and squared error allows a conclusion and a control to receive equal mass in different heads. Repairing the conclusion could then raise correct closure because its correction carries a generic *wrap-up cue* in a head that influences stopping. This rival predicts an increase in closure rate itself, so separating closure from correctness does not eliminate it. *Think Clearly* already uses an induced end-of-thinking query to identify informative reasoning chunks for KV retention, and *Thought Anchors* measures the causal influence of individual reasoning sentences by suppressing attention. *ThinkLess* studies attention during answer generation, downstream of the decision to close. The open result is whether restoring quantized conclusion rows rescues **spontaneous correct closure**. For the stronger claim that the model retrieves the *answer content*, a discriminating comparison would hold the wrap-up cue fixed while changing the conclusion it conveys. Compute matching statistics on a common unpatched continuation. An interval that includes zero leaves the mechanism unresolved. [Think Clearly §§3–4](https://aclanthology.org/2025.findings-emnlp.1169.pdf) · [Thought Anchors](https://arxiv.org/abs/2506.19143) · [ThinkLess](https://arxiv.org/html/2505.15684v2)

```gate
gate:
  - id: "K1"
    verdict: PARK
    class: strong
    pattern: ""
    parent: ""
    missing: >-
      Can the eligible workload resolve the joint deployment decision at the measured peak within 64 GPU-hours?
      Count prompt-dependent items meeting the ≥16K input cutoff, then run a small paired B16 pilot at the 32K decode cap.
      Measure peak and throughput and use the observed paired discordances to price both comparisons, especially the −2-point KVTuner margin.
      Advance if the attainable precision supports the joint decision. If it cannot distinguish an acceptable tie with KVTuner within budget,
      return the deployment claim for revision before the main run.
    searched: >-
      Reused the 2026-12-12 prompt-versus-generated precision and loop-onset searches, the earlier PM-KVQ and BreadthKV method reads,
      and the revision's search on attention to earlier conclusions. On 2026-12-12 searched the additions under per-layer prefill/decode
      bit widths, thought anchors, sentence-level attention suppression, conclusion KV restoration and end-of-thinking pruning.
    nearest: >-
      PM-KVQ arXiv:2505.18610v2 §§3.1–3.4; BreadthKV arXiv:2610.05685 §3; Think Clearly, 2025.findings-emnlp.1169 §§3–4;
      Thought Anchors arXiv:2506.19143, attention-suppression method; ThinkLess arXiv:2505.15684v2, attention heatmaps.
      C-0159 parked/E-0078 exploratory; E-0080 done; E-0096 audited HOLD; E-0097/C-0163 audited KILL, G-0171; E-0098 running.
    shown: >-
      PM-KVQ allocates final width by block and shrinks precision as memory fills. BreadthKV excludes prompt bytes from its decode budget.
      Published work already selects informative trace chunks and intervenes on reads of individual reasoning sentences.
      E-0097 found 0.0 points [−3.75,+3.75] for long- versus short-calibration scores inside its allocator.
      Its revival condition concerns a termination-predictive score or a tier that separates those allocations. K1 changes where bits are stored,
      so it has a distinct estimand.
    open: >-
      At a common measured peak, does the source-split policy beat full PM-KVQ and clear the KVTuner non-inferiority margin?
      Separately, does restoring earlier conclusion rows improve spontaneous correct closure over matched trace-row restoration on capped prefixes?
    reason: >-
      The revision separates a valid allocation decision from the age-confounded explanation and fixes the nominal byte calculation.
      Precision for the tighter KVTuner decision is unverified. The written deployment WIN also permits a significant gain below five points
      with no reduction in caps, so it cannot by itself establish the full prediction. A secondary restoration win would identify influential
      rows on selected prefixes; a stopping cue carried by those rows could produce the same result.
    contribution: >-
      A joint deployment win would justify reserving trace precision on this long-input, long-output workload.
      A decisive loss against PM-KVQ would rule out this split at the tested tier. Either outcome changes a concrete choice at fixed W4.
    repair: >-
      Price the joint decision from eligible paired data. Align the deployment WIN with the intended practical gain and cap claim.
      Keep the secondary conclusion at the level of row restoration unless a content-changing control distinguishes answer retrieval from a stopping cue.
      Treat intervals spanning the decision boundary as inconclusive.
```

```searches
searches:
  - {date: "2026-12-12", query: "reasoning model causal attention suppression earlier conclusion reasoning steps KV restoration thought anchors end of thinking stop termination causal patching conclusion tokens", where: "web/arXiv/ACL", hits: ["arXiv:2506.19143", "ACL:2025.findings-emnlp.1169", "arXiv:2505.15684"], open: "Sentence interventions and end-of-thinking-guided KV retention exist. Spontaneous correct closure after matched restoration of quantized conclusion rows remains open."}
refs:
  - {id: "ACL:2025.findings-emnlp.1169", title: "Think Clearly: Improving Reasoning via Redundant Token Pruning", url: "https://aclanthology.org/2025.findings-emnlp.1169.pdf", checked: "2026-12-12"}
  - {id: "arXiv:2506.19143", title: "Thought Anchors: Which LLM Reasoning Steps Matter?", url: "https://arxiv.org/abs/2506.19143", checked: "2026-12-12"}
  - {id: "arXiv:2505.15684", title: "ThinkLess: A Training-Free Inference-Efficient Method for Reducing Reasoning Redundancy", url: "https://arxiv.org/html/2505.15684v2", checked: "2026-12-12"}
papers:
  - {id: "ACL:2025.findings-emnlp.1169", title: "Think Clearly", date: "2025", result: "Uses a prompted summarization query with the end-of-thinking token to score reasoning chunks and evict redundant cached rows.", assumption: "The induced query identifies information worth retaining.", endpoint: "Reasoning performance under KV pruning", open: "Restoration of old quantized conclusions and spontaneous correct closure."}
  - {id: "arXiv:2506.19143", title: "Thought Anchors", date: "2025-06", result: "Suppresses attention to individual reasoning sentences and measures changes to later token predictions, alongside resampled final-answer comparisons.", assumption: "Sentence-specific interventions expose dependencies within a trace.", endpoint: "Downstream token distributions and final answers", open: "Which cache corrections restore correct closure under a fixed KV budget."}
  - {id: "arXiv:2505.15684", title: "ThinkLess", date: "2025-05", result: "Examines attention from generated answer tokens to the reasoning span and its boundary tokens.", assumption: "Answer-phase attention informs early termination.", endpoint: "Reasoning length and accuracy", open: "Which old KV rows affect the model's decision to emit its own terminator."}
```