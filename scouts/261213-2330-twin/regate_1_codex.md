## Re-gate summary

| Candidate | Verdict | Value | Decisive finding |
|---|---|---|---|
| K1 | **PARK** | Moderate | The intervention repairs both causal objections. The required feasibility measurement remains outstanding. |
| K2 | **REJECT** | Moderate | The proposed interaction reverses the hypothesis, and correcting its sign still leaves a rival explanation for WIN. |

## K1 — Recurrent operand persistence after eviction

### Earlier objections

| Earlier objection | Revision | Judgment |
|---|---|---|
| “Donor KV can refresh state during replay.” | “At every attention layer during replay, read historical K/V only from that neutral run and never append donor-dependent K/V to the readable history.” | Resolved. The recurrence must carry donor information across the interval. |
| Claude questioned the “competing value” in recipient KV. | “A length-matched nonnumeric placeholder.” | Resolved. The recipient no longer supplies a competing arithmetic operand. |
| Claude identified the missing operand range, chance rate and positive control. | Integers 20–79, randomized affine transformations, donor-label permutations and an FP32 zero-lag lower bound above 20%. | Resolved. The affine transformation is injective for each disclosed operation. The blind independent guess rate is at most 1/60. |
| “Require GGA+PW with direct operand retention and the best eligible incumbent before recommending FP32 expenditure.” | “The first comparison is GGA+PW with direct operand pinning.” The deployment decision also requires superiority over eligible incumbents. | Resolved for the diagnostic. Deployment remains a separate, unproven comparison. |
| “Actual eligibility, control precision and charged replay remain unmeasured.” | “No packed peak, eligible count or replay speed has been measured.” | **Still open.** Explicit thresholds improve the decision rule but supply no measurements. |

### New evidence and value

The closest additional result is the [IRSI recurrent-state leakage experiment](https://irsi.ai/notes/recurrent-state-leak/). It removes a private span from attention while preserving recurrent processing on Qwen3.8-27B. At zero intervening distractors, exact code recovery falls from 100/100 to 0/100. A different category-ranking assay retains substantially more information.

That result makes K1's reader prerequisite particularly important. It does not settle K1 because the model, payload, writeback precision, horizon and transformed-answer endpoint differ. Even zero-lag exact recovery cannot be assumed.

[Ark §3.2](https://arxiv.org/html/2612.06276v1) trains a router to decide which entries require exact attention by estimating distortion against a softmax teacher. It establishes the importance of differentiating recurrently representable information from exact KV content. Its trained architecture cannot serve as a fixed-weight Qwen3.5-4B deployment comparator.

The earlier [Qwen3.5-4B recall intervention](https://arxiv.org/html/2609.33093v1) and [Address-block transplant](https://arxiv.org/html/2611.01909v1) remain the strongest relevant published accounts. Neither establishes what survives the revised continuously clamped replay.

**Value remains moderate.** A successful result would establish a useful boundary on a strong account of hybrid memory. It would qualify a new allocation principle for testing. Direct retention remains much cheaper for known operand locations, so the diagnostic alone cannot justify the FP32 premium.

### Feasibility

The revised arithmetic is internally consistent.

| Quantity | Required or projected |
|---|---:|
| Independent eligible prefixes | 1,024 |
| Conservative primary 95% half-width | 6.13 points |
| Control half-width at discordance 0.66 and zero mean difference | 4.98 points |
| Memory remaining after 72 MiB KV and 48 MiB state | 19.00 MB |
| Remaining with simultaneous 8.68 MiB packed state | 9.90 MB |
| Verdict cost at 200 GPU-seconds per prefix | 56.89 GPU-h |
| Available pilot and fixed-cost allowance | 7.11 GPU-h |

These are projections. The explicit-control equivalence requirement additionally needs the observed difference plus its uncertainty to fit inside five points.

**Single blocking objection — still open.** The revision specifies a valid measurement but supplies no evidence that the complete clamped replay can satisfy its reader, memory, eligibility and timing requirements. The proposed 32-prefix pilot is the cheapest decisive measurement. Passing qualifies the diagnostic for execution. Failure leaves the mechanism unresolved.

`accept_if` remains empty because no textual correction can supply the missing measurements. The PARK exception also leaves `design` empty.

---

## K2 — Within-hybrid write suppression and state-aware eviction

### Earlier objections

The revision makes a genuine change. It replaces the dense-twin optimum question with a within-checkpoint intervention and a proposed eviction method.

- **Resolved.** My earlier objection that “a model-specific low-bit read sensitivity rival with zero recurrent substitution” could satisfy WIN is answered by “b=16, so there is no quantization.” The cross-checkpoint differences identified by Claude also disappear.
- **Resolved.** The revision explicitly abandons the budget-only reading of BreadthKV. It recognizes per-model calibration as the incumbent.
- **Resolved in scope.** The old two-width KILL no longer decides whether two models share an optimum. The new question must meet its own interaction and method-selection requirements.
- **Still open.** The earlier requirement to control generic competence is answered with a count-matched suppression arm that cannot be constructed as specified and would not isolate generic impairment even if it could.
- **Still open.** The corrected uncertainty estimate acknowledges the previous precision objection but leaves the negative verdict unreachable under its own planning assumptions.

### New literature and the surviving contribution

[GateSight §§3–4](https://arxiv.org/html/2610.14754v2) already uses GDN write strength, decay and value magnitude to predict attention utility. Its slow-head write magnitude correlates positively with future KV utility. Its learned estimators are tested in online reasoning eviction on Qwen3.8-27B, including 2,048–4,096-entry budgets.

That is a consequential rival to SA. A strong recurrent write may identify a token that deserves **more** attention retention. K2 proposes discounting that token because recurrence supposedly preserves its information.

The distinction could change practice. A successful redundancy-based score against GateSight and calibrated BreadthKV would show that a useful eviction policy can exploit information already present in recurrent state. A valid loss could retire that particular scoring principle.

The [IRSI span-masking experiment](https://irsi.ai/notes/recurrent-state-leak/) also includes an attention-visible arm with direct recurrent writes disabled, while explicitly acknowledging that later positions can relay information. Together with [Ark's trained routing comparison](https://arxiv.org/html/2612.06276v1), it supplies relevant prior evidence without deciding the proposed fixed-weight, matched-cost intervention.

**I therefore rate the revised question moderate.** The objection that the earlier candidate merely selected among existing configurations no longer settles its value. E-0113 remains engineering readiness according to the supplied index. It supplies no completed hybrid calibration result or causal experiment.

### Decisive design objections

**1. Created by this revision — the interaction has the wrong sign.**

The candidate defines:

> “I = (EW − E) − (W − A0), in accuracy points.”

It also requires:

> “WIN (substitution): I ≥ +4 pt.”

Let \(L_E=E-EW\) and \(L_R=A0-W\) be the respective accuracy losses from suppressing evicted and retained writes. Then

\[
I=L_R-L_E.
\]

The proposed hypothesis is \(L_E>L_R\), which implies \(I<0\).

| Accuracy | A0 | E | W | EW | Registered interaction |
|---|---:|---:|---:|---:|---:|
| Selective dependence on evicted writes | 100 | 80 | 97 | 68 | −9 points |
| Retained writes matter more | 100 | 80 | 88 | 77 | +9 points |

The current rule advances the second case and fails to advance the first. This reverses the method-contest decision.

**2. Created by this revision — the registered control is impossible.**

The revision specifies:

> “Fraction f=17.6% of the decoded prefix KV, the same retained set S in every arm.”

> “W is matched in count to the evicted set.”

For a common token-level selection, the retained set contains \(0.176N\) positions and the evicted set \(0.824N\). Matching all evicted positions requires **4.68 times** the available retained positions.

Moreover, A0 explicitly has full KV. It cannot simultaneously have the same retained set as E. If W uses full KV, the interaction compares suppression under different attention availability. If W uses the compressed set, A0 is the wrong reference for its marginal effect.

The counterexample's proposed replacement of W by a random set changes the intervention. The registered arms cannot deliver their claimed count and attention matching.

**3. Still open — the strongest rival can satisfy a sign-corrected WIN.**

My earlier objection required an intervention “controlling generic competence.” The revision asserts that matching counts makes generic damage cancel.

Count matching cannot ensure that. Consider equal-sized token subsets where evicted tokens contain reasoning-control transitions and retained tokens contain easy-to-retrieve numerical literals. Suppose recurrent writes influence planning and termination, while all operand identities remain exclusively in KV.

With A0 = 100, E = 80, W = 98 and EW = 70, the corrected interaction is eight points. Substitution would advance despite zero recurrent storage of the missing operand identities. Suppressing the first subset damages planning more than suppressing the second.

This rival is supported by the distinction between information storage and recurrent control in [What Attention Recalls and Recurrence Controls](https://aclanthology.org/2026.findings-emnlp.2061.pdf). The published KV-dominant recall account does not predict identical consequences from suppressing arbitrary token subsets.

The [Qwen3.5 reference implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L475-L480) confirms that setting beta to zero removes a state-dependent delta update while decay continues. Subsequent states, queries and KV contents can consequently change. Holding token indices fixed does not hold those representations fixed.

**This is the single objection that would remain decisive after fixing the sign, counts, precision and comparator availability.** The proposed outcome cannot identify the claimed substitution mechanism.

**4. Still open — the planned precision excludes KILL.**

The revision says:

> “If the recomputed half-width exceeds 6 pt, the question is dropped on precision.”

The negative verdict requires a half-width of at most four points even at a zero estimated interaction. Using the candidate's projected item-level SD of 0.6 gives:

| Independent items | Projected 95% half-width |
|---:|---:|
| 450 | 5.54 points |
| 556 | 4.99 points |
| 700 | 4.44 points |
| 865 | 4.00 points |

At 450 items, the interaction SD must be below approximately **0.433**. At 556 it must be below **0.481**. The proposed revival at 700 items is insufficient under the stated SD.

E-0111 compared different policies and does not supply unit-level outcomes for the four suppression arms. These calculations are conditional projections. They establish that the proposed six-point feasibility cutoff cannot certify a reachable KILL. They do not independently establish actual four-arm variance.

**5. Created by this revision — the method contest cannot yet justify shipment.**

The proposal states:

> “State survival is β_t·‖v_t − S k_t‖ propagated through the later decay gates ∏g, read free from the GDN forward.”

For subsequent GDN updates with fixed keys and gates, perturbations propagate through factors containing the rank-one correction \(I-\beta_j k_jk_j^\top\), in addition to decay. A later aligned update with unit beta can erase an earlier contribution even when scalar decay is negligible. An orthogonal update can preserve it. The proposed survival proxy assigns those cases the same decay-based persistence.

That distinction matters because GateSight already captures a competing interpretation of strong writes. The method contest could establish practical superiority empirically, but the scalar score does not follow uniquely from the proposed mechanism.

The revision also treats GateSight as mandatory while leaving its availability unverified and prices only the four diagnostic arms. A complete contest must charge SA, SnapKV-D, calibration of the five candidate widths, and GateSight fitting or reproduction and evaluation. The supplied record contains no measured evidence that this full contest fits the cap. Missing implementation cannot establish superiority.

### Final disposition

K2 needs a redesigned diagnostic or a direct, matched-cost method contest whose verdict is independent of the unidentifiable storage claim. The repair cannot be accomplished through sign correction and wording alone on the registered arms.

`accept_if` is empty. `design` is also empty under the revision instructions because the candidate explicitly replaces the original cross-model question with a new intervention and method question.

```gate
gate:
- id: "K1"
  verdict: PARK
  class: moderate
  pattern: ""
  parent: ""
  missing: "Whether the complete continuously clamped diagnostic passes its end-to-end feasibility gate. Run the proposed 32-prefix pilot with neutral-history enforcement, zero-lag and explicit controls, donor and sham branches, packed reconstruction and charged screening fallout. Require a competent reader, 1,024 independently eligible prefixes, projected control equivalence precision, measured peak <=144.83 MB, <=200 amortized GPU-seconds per eligible prefix and <=7.11 GPU-h remaining fixed costs. Success adopts the diagnostic. Failure blocks the verdict and leaves persistence unresolved."
  searched: "2026-12-13 reused searches.jsonl 1059–1060 generated scratchpad donor swaps and arithmetic activation patching, 1075–1080 hybrid substitution, recurrent query construction and generated arithmetic operand eviction. Reused earlier gate reads of 2609.33093 §4.1, 2611.01909 §5.2, 2610.39931 §4.3 and 2026.findings-emnlp.2061. New 2026-12-13 search 'hybrid recurrent state clamp KV replay causal donor neutral convolution intervention operand GDN deletion damage page eviction Qwen3.5', 'GateSight recurrent memory eviction code github checkpoint Qwen3.5 release', 'StacKV hybrid KV compression github release state write decay'. Opened IRSI recurrent-state-leak intervention and Ark §3.2."
  nearest: "IRSI recurrent-state-leak, D=0 Qwen3.8-27B direct-code experiment arms a/b1/b2/c/d/y; arXiv:2609.33093 §4.1 Fig.6; arXiv:2611.01909 §5.2; arXiv:2610.39931 §4.3 Tables 7–8; arXiv:2612.06276 §3.2. Internal C-0145/E-0047 refuted G-0164, HISTORY 261210-1516-hyb-kvdyn-0R5m rejected donor swap, E-0111 audited kill, O-new-1–3."
  shown: "IRSI finds 0/100 exact codes after hiding the span from attention on Qwen3.8-27B at zero distractors, versus 100/100 visible. Qwen3.5-4B prompt-recall interventions recover 0.2–3.6% through recurrence versus 96–100% through KV. Address state redirects shared-dictionary retrieval. Ark uses a separately trained architecture. E-0111 retired late state switching. None establishes clamped transformed-operand retention under the proposed two writeback codecs."
  open: "Whether FP32 versus GGA+PW preserves >=10 points more exact transformed-operand accuracy after 512 updates with continuously donor-independent attention and convolution history, given successful zero-lag reading. Whether the resulting allocation beats direct retention remains a separate deployment comparison."
  reason: "Earlier competing-value, attention-refresh, missing-chance and zero-lag objections are resolved. Direct pinning is retained as the practical rival. Still open and independently blocking: the revised author explicitly reports no measured packed peak, eligible count or replay speed. At 1,024 independent prefixes the primary worst-case projected half-width is 6.13 points and control discordance 0.66 at zero mean gives 4.98 points. Memory headroom is 19.00 MB or 9.90 MB with simultaneous packed state. The revised timing threshold leaves 7.11 GPU-h for pilot and fixed costs. These projections require the registered pilot."
  contribution: "Establish whether recurrent precision preserves a usable randomized reasoning operand across 512 updates without attention-side refresh, determining whether state-aware eviction merits a matched-cost contest. A valid loss retires the FP32 premium for this specific channel and horizon."
  repair: "Supply the registered end-to-end pilot result. Keep allocation adoption conditional on the separate direct-retention and strongest-incumbent contest."
  accept_if: ""
  design: ""
- id: "K2"
  verdict: REJECT
  class: moderate
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-13 reused searches.jsonl 1066–1068 hybrid decode eviction, 1075–1078 hybrid substitution and prior BreadthKV §5.2 Appendix B, NCA Fig.6, 2609.33093 §4.1 and E-0113 index reads. New 2026-12-13 'hybrid Gated DeltaNet causal zero beta write suppression KV eviction recurrent survival score residual decay GateSight Qwen3.5 github', 'GateSight recurrent memory eviction code github checkpoint Qwen3.5 release', 'StacKV hybrid KV compression github release state write decay'. Opened GateSight §§3–4, Qwen3.5 reference recurrent update lines 475–480, IRSI span masking and Ark §3.2."
  nearest: "arXiv:2610.14754v2 GateSight §§3–4 Fig.3 and online AIME eviction protocol; IRSI recurrent-state-leak span interventions; arXiv:2612.06276 §3.2; arXiv:2609.33093 §4.1; 2026.findings-emnlp.2061; HuggingFace transformers Qwen3.5 modeling_qwen3_5.py torch_recurrent_gated_delta_rule. Internal E-0113 engineering readiness running, E-0111 audited kill, E-0097/G-0171 audited kill, prior PI-1 rejected incremental."
  shown: "GateSight already exploits GDN write magnitude, decay and value features to predict KV utility on Qwen3.8, with online eviction at 2,048–4,096 entries. IRSI separates attention visibility and recurrent writes on private spans. Ark trains a different routing architecture. Beta suppression removes the state-dependent delta correction while decay continues. These results leave the proposed Qwen3.5-4B matched-cost redundancy score comparison open."
  open: "Whether recurrent access substitutes for a particular token's lost KV content, and whether exploiting that redundancy improves held-out accuracy against GateSight and per-model calibrated BreadthKV at equal measured cost. The registered suppression interaction does not identify that mechanism."
  reason: "Cross-model and low-bit objections resolved. Created by revision: I=(EW-E)-(W-A0)=loss_retained-loss_evicted, so positive WIN selects the opposite of M-A. The 17.6% retained set cannot match the 82.4% evicted set in count, and full-KV A0 conflicts with identical S across arms. Still open and independently decisive: generic recurrent planning impairment can be concentrated in evicted positions without operand substitution. Even after sign correction A0=100,E=80,W=98,EW=70 gives +8 points under this rival. Still open: projected SD 0.6 gives 5.54 points at 450, 4.99 at 556, 4.44 at 700 and requires >=865 for a four-point half-width. Actual suppression-arm variance is missing in packet. Created by revision: scalar decay omits subsequent directional overwrites, and the mandatory GateSight and full contest costs remain unverified."
  contribution: "A valid method contest could establish whether discounting recurrently redundant tokens improves hybrid cache allocation over learned recurrent salience and per-model calibration. A loss would retire that particular redundancy-based scoring principle at the tested budget."
  repair: "Separate token identity from retention role through a realizable matched intervention that holds attention representations fixed and distinguishes recurrent content from planning damage, or make the matched-cost SA versus GateSight and calibrated BreadthKV contest decisive independently of the suppression result. Correct the interaction direction, require a null-reachable precision threshold, and charge all comparator and selection costs. The changed question cannot be repaired verbatim on the registered arms."
  accept_if: ""
  design: ""
```

```searches
searches:
- date: "2026-12-13"
  query: "hybrid recurrent state clamp KV replay causal donor neutral convolution intervention operand GDN deletion damage page eviction Qwen3.5"
  where: "Web search and direct intervention-method inspection"
  purpose: "Check whether donor-independent clamping or span removal already establishes autonomous recurrent operand persistence."
  found: ["IRSI:recurrent-state-leak", "arXiv:2612.06276"]
- date: "2026-12-13"
  query: "hybrid Gated DeltaNet causal zero beta write suppression KV eviction recurrent survival score residual decay GateSight Qwen3.5 github"
  where: "Web search, arXiv full text and Hugging Face Transformers reference implementation"
  purpose: "Check recurrent suppression semantics, state-survival scoring and competing eviction methods."
  found: ["arXiv:2610.14754v2", "github:huggingface/transformers-qwen3_5-gdn", "IRSI:recurrent-state-leak"]
- date: "2026-12-13"
  query: "GateSight recurrent memory eviction code github checkpoint Qwen3.5 release; StacKV hybrid KV compression github release state write decay"
  where: "Web search and primary method pages"
  purpose: "Verify availability of the proposed matched-cost comparators."
  found: ["arXiv:2610.14754v2", "OpenReview:b47jrUdTcU", "IRSI:recurrent-state-leak"]
refs:
- id: "IRSI:recurrent-state-leak"
  title: "Hiding a private span from attention on a hybrid model"
  url: "https://irsi.ai/notes/recurrent-state-leak/"
  verified: true
  checked_at: "2026-12-13"
- id: "arXiv:2612.06276"
  title: "Attention Routing Kernels (Ark)"
  url: "https://arxiv.org/html/2612.06276v1"
  verified: true
  checked_at: "2026-12-13"
- id: "github:huggingface/transformers-qwen3_5-gdn"
  title: "Qwen3.5 reference gated delta recurrence"
  url: "https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L475-L480"
  verified: true
  checked_at: "2026-12-13"
papers:
- id: "IRSI:recurrent-state-leak"
  title: "Hiding a private span from attention on a hybrid model"
  result: "Qwen3.8-27B at zero distractor distance recovered 0/100 exact private codes with attention access removed, versus 100/100 with the span visible. Separate category-ranking probes retained information."
  assumption: "One checkpoint, one seed, different payloads for exact and category probes."
  endpoint: "Exact code reproduction and category-label ranking."
  open: "Qwen3.5-4B generated operands, continuously clamped replay over 512 updates, and FP32 versus GGA+PW writeback."
- id: "arXiv:2612.06276"
  title: "Attention Routing Kernels (Ark)"
  result: "Section 3.2 learns per-token routing between exponential attention and linear recurrent memory using distortion against a decayed softmax teacher. Moving answer tokens to recurrent memory reduces mean recall substantially on the 400M model."
  assumption: "A trained routing architecture with both memory kernels available to each query."
  endpoint: "Retrieval accuracy and allocation under compression."
  open: "Whether a frozen Qwen3.5 hybrid can exploit recurrent redundancy through inference-time eviction at matched runtime memory."
```