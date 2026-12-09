```gaps
gaps:
- title: "Does recurrent state select which stored record is current?"
  root_question: "When a hybrid model retrieves a fact that has changed, can its recurrent state carry the identity of the current record while attention KV supplies the record’s contents?"
  contribution: "If this mechanism survives quantization, developers choosing a hybrid W/KV/state allocation would need to measure whether the model selects the current record. A model can copy a payload perfectly and still return the wrong fact."
  source_type: "bridge (our observation x a paper's account)"
  source: >-
    E-0057 (audit pass): on Qwen3.5-2B, low-bit recurrent writeback produced 96–100% malformed answers during ingestion, with wrong-record errors at the FP level. Removing this observation would remove the reason to give malformed answers their own outcome and to require a directional identity transfer before crediting state with selection.
    arXiv:2609.04434, §§4–5: a crossed cache already produced the donor’s response language and the recipient’s dictionary value. Removing this result would make an explicit instruction to switch versions look decisive. The revised test fixes the instruction and varies only a fact in the history.
    arXiv:2612.01267, §2.1 and Appendix A.2: after disrupting recurrent processing at the source, restoring the historical key recovered nearly the entire clean associative-recall logit margin. Removing this result would remove the strongest rival and the need to hold every historical KV row identical across the decisive arms.
  first_pass: "The version-selection question survives. The proposed final instruction to activate a version does not: following it could reproduce the published transfer of response behavior. E-0057 also rules out interpreting a fall in exact accuracy as evidence of stale selection. The revised test asks whether changing only the donor’s factual history moves the answer toward one specific recipient payload."
  thesis: "Hybrid W/KV/state allocation. The decision is whether retrieval calibration needs a measure of current-record selection in addition to literal copy accuracy."
  hypothesis: "The recurrent state preserves a record identifier that can guide a subsequent attention read. With recipient KV fixed and the two donor states differing only in which record was committed last, switching the donor from A to B will shift generated answers toward recipient B and away from recipient A. The predicted signed transfer is positive and reverses with the randomized record-to-payload mapping."
  rival: "The historical-key account predicts that recurrence helps construct the keys during ingestion and attention subsequently matches and copies from them. If the operative version is already encoded in those cached rows, fixed recipient KV predicts zero donor-directed transfer. A state swap can still cause malformed answers or generic loss of accuracy under this account."
  estimand: >-
    Mean signed transfer per independent history block. Score recipient payload A as −1, recipient payload B as +1, and every other generation as 0. Within a block, take half the score difference between the B-current and A-current donor states, averaged over recipients whose current record is A or B. The scale is −1 to +1. Following the donor perfectly gives +1, following recipient KV gives 0, and always returning malformed text gives 0. Report the full outcome table alongside this single estimand to reveal selective corruption.
  poc: >-
    Use 256 independently generated, eligible-by-construction 16K history blocks on Qwen3.5-2B, batch 1, non-thinking greedy decoding, with fixed calibrated W4 weights and native-precision memories. Each history contains two opaque record IDs and two random payloads. A transaction log references both IDs; reversing the order of two commits changes which record is current. The final question is identical in every arm. Randomize physical record order and ID-to-payload assignment. Within a block, donors share payloads with each other and have no payload in common with the recipients. Cross both donor recurrent states with both recipients after an identical suffix, keeping each recipient’s KV, convolution history and token positions fixed. Run intact controls for both current versions. Decode freely and extract a unique complete payload; count donor payloads, malformed and ambiguous replies separately. Keep all 256 blocks in the denominator. Estimate a paired 95% interval over blocks. The worst-case normal-approximation half-width is 0.123; the observed paired variance determines actual precision. Estimated 4–12 A100 GPU-hours with cached prefills, unmeasured.
  win_kill: >-
    Preregister 0.125 as the minimum actionable signed transfer, equivalent to one net full donor-following switch per eight blocks and approximately the design’s worst-case 95% half-width. Advance only if the lower bound exceeds 0.125, both donor directions increase production of their corresponding recipient payload, and intact controls recover both current versions above chance. An upper bound below 0.125 with competent controls kills this signal as an allocation criterion at the tested scale. An overlapping interval or failed controls leave the mechanism unresolved. A positive swap result authorizes a compression test only: lock the selector on 2B and require better current-record accuracy on fresh 4B histories against the published joint KV/state error-feedback baseline, with identical weights, batch, context length and total resident bytes including feedback. If compression produces only malformed replies or the locked pick fails to improve accuracy, retain the existing allocation criterion.
```

```searches
searches:
- query: "hybrid Qwen3.5 state swap recurrent state selects between values KV cache recipient donor rule routing retrieval task binding selector version counterfactual"
  where: "Web search of arXiv and indexed manuscripts, followed by primary-text checks"
  hits: ["arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models", "arXiv:2612.01267 How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?"]
  open: "The language/value crossover already establishes behavioral transfer. The historical-key intervention establishes a competing route for factual recall. Neither checked passage crosses factual commit order with fixed recipient KV and disjoint donor payloads."
- query: "Qwen3.5 Gated DeltaNet KV cache patching swap instruction selects factual answer recipient records state controls recall which fact hybrid language models context update active version"
  where: "Web search of arXiv and indexed manuscripts"
  hits: ["arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"]
  open: "The joint quantization study supplies the deployment comparator. I could not verify a matched-resident-byte result for current-versus-obsolete record selection."
refs:
- {id: "arXiv:2612.01267", title: "How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?", url: "https://arxiv.org/abs/2612.01267", checked: "2026-12-09"}
papers:
- id: "arXiv:2612.01267"
  title: "How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?"
  date: "2026-12"
  result: "Across the 32 layers of Qwen3.5-4B, source-position patching localized key construction to upstream Gated DeltaNet layers and query-position matching to global attention. Restoring the historical target key recovered nearly all of the clean logit margin after the source intervention."
  assumption: "Counterfactual residual patches at source and query positions distinguish key construction from later matching in the tested associative-recall prompts."
  endpoint: "Target-versus-distractor logit margin and fraction of margin recovered by restoring one projected key, value or query."
  open: "Whether a recurrent state carried across the prefill boundary can change which of two intact recipient payloads is generated after a factual update."
  contradicts: ""
```

**Verification limits.** E-0057’s audit status and counts come from the supplied observation record. Its prompts, outputs and scorer were unavailable for independent inspection. I verified the December paper’s title against its revised arXiv record and its patching details in the v1 full text. Eligibility is structural, so the proposed 256 blocks remain in the analysis even if the model struggles with the task. Intact accuracy, paired variance and GPU time remain unmeasured. [Revised paper record](https://arxiv.org/abs/2612.01267) · [Patching protocol](https://arxiv.org/html/2612.01267v1) · [Published state-swap experiment](https://arxiv.org/html/2609.04434v1) · [Joint quantization comparator](https://arxiv.org/html/2611.38968v1)