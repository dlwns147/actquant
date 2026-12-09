**K1 PARK · strong.** Protecting fast-decaying heads could replace a calibrated allocator, but the proposed equal-byte comparison is impossible at the stated cap. On Qwen3.5-4B, GGA@4 occupies **4.753 bits/value** and GGA@4+PW occupies **5.784**. E-0067 independently reports 5.78. Its +15-point gain came from adding the buffer across heads. The head-level correlation of −0.89 describes where the buffer reduced **state error**. It does not tell us which heads bought the accuracy gain. E-0049 is particularly relevant because correcting a smaller byte mismatch reversed its registered result. [GGA, Appendix B, Table 3](https://arxiv.org/html/2610.39931)

There is also a closer precedent than the candidate cites. *Lost in Rounding* already selected heads by the same weights-only decay statistic and measured reasoning length and caps. Intermediate-decay heads sufficed in one Nemotron lineage, while the effect was distributed in Qwen3.5-9B. LoReS promotes heads by **measured average decay**, and PACE ranks **rounding-error energy times persistence**. Beating the candidate’s static slow-head arm would reverse that particular ordering. It would take a matched comparison with the published allocators to displace them. The new question worth preserving is whether fast-head protection can match buffered GGA on low-bit integer state. At a corrected 5.784-bit budget, a 300-item paired 95% interval has a half-width below three points near a tie only if fast-head and buffered-GGA correctness disagree on roughly 7% of items or fewer. E-0050’s interval on a different contrast cannot supply that fact. [Lost in Rounding, §§2 and 8](https://arxiv.org/html/2611.12127) · [LoReS, §4.2, Table 5](https://arxiv.org/html/2611.01864) · [PACE, §5.3](https://arxiv.org/html/2610.29545) · [Qwen3.5 gate implementation, lines 561–588](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)

**K2 PARK · strong.** Moving the matching cue while keeping both candidate successor tokens fixed gives K2 a prediction that E-0029’s splice census and E-0044’s target-token restores never tested: **which wrong token will appear**. Induction-head ablations already establish a preference for the successor of a repeated token in uncompressed models. KVFetch already shows that fetching positional successors extends a correct copy. K2 earns its contribution only through the excess directional switch under compression, beyond BF16 and the unrelated swap, and ultimately through a better allocation choice on ordinary free-running retrieval. Restoring the target rows controls their stored contents. Quantized queries can still fail to select them, so a positive result would establish cue-dependent donor selection while leaving room for impaired target access to enable the switch. [Temporal Dependencies, §§2.3 and 3.3–3.4](https://arxiv.org/html/2604.01094) · [KVFetch, Table 1 and Appendix E.6](https://arxiv.org/html/2610.08811)

The missing quantity is the yield of **informative dictionary pairs after restoration**. The 143 splices occurred among 1,586 *failed answers*. That denominator gives no estimate of how often a structurally eligible pair will generate opposite donor tokens under the two cue placements, or how often BF16 will make the same switch. Replaying the gold prefix makes this a valid conditional branch test, but supplies the correct opening even on items where the model would never generate it. A small run of the complete paired readout can decide whether the proposed 256 pairs can distinguish the accounts. A timing smoke alone cannot.

**K3 REJECT · strong question, unidentified mechanism.** A recent-window rescue can occur under the **record-loss account itself**. Later KV rows depend on earlier context and can carry an earlier conclusion forward. Restoring those rows from FP16 can repair access to the conclusion even when the stopping computation is intact. Conversely, restoring an old conclusion can change the evidence presented to an intact stopping computation. Either account can therefore produce a 15-point advantage for either location. Even a noiseless result would tell us which transplant helped on those prefixes, without establishing why. Sliding-window transmission experiments demonstrate that information can remain accessible after its original carrier leaves the cache. [Thinking Outside the Box, Experiment 3](https://arxiv.org/html/2609.34049)

BreadthKV supplies a second concrete obstacle. Its hybrids already retain the latest 128 tokens in FP16. Re-encoding those rows at FP16 adds no storage precision. Transplanting clean rows from a separate FP16 trajectory can still help, but it also replaces upstream computation. BreadthKV already measured Qwen3 cap rates against its ThinKV reimplementation, including **30% versus 61%** at budget 512. What remains unexplained is the source of that gap. A first divergent token need not follow a derived conclusion or coincide with a commit decision, so the proposed 200 divergent or capped runs do not establish 200 eligible comparisons. A better span annotator could improve eligibility, but could not resolve the ambiguity in what a rescue means. [BreadthKV, §5.5, Table 6 and Appendix A](https://arxiv.org/html/2610.05685) · [Quantized Reasoning Models, §1](https://arxiv.org/html/2606.00206)

```gate
gate:
- id: "K1"
  verdict: PARK
  class: strong
  pattern: "association-as-mechanism"
  parent: ""
  missing: "At the corrected 5.784-bit comparator budget, can the paired fast-head versus GGA+PW accuracy contrast resolve the 3-point noninferiority margin? Score those two arms on held-out development math items and count discordant correctness. If projected precision at 300 can distinguish parity from a 3-point loss, advance the matched-byte comparison; if it cannot within budget, retire this noninferiority test."
  searched: "2026-12-09 — GatedDeltaNet fast-decaying heads recent writes reasoning state quantization; decay-aware mixed precision; PW-S8; weights-only decay octiles selective rounding; A_log dt_bias."
  nearest: "arXiv:2611.12127 §§2,8; arXiv:2610.39931 Appendix B Table 3; arXiv:2611.01864 §4.2; arXiv:2610.29545 §5.3. C-0153 parked, E-0067 feasibility done, E-0071 abandoned. C-0146 refuted, E-0050 kill, G-0165. E-0049 final audited kill."
  shown: "Decay-selective rounding on reasoning is published. The effective group varies with model. Internally, PW improved accuracy and reduced fast-head state error most. E-0050 tested update-direction allocation against GGA. G-0165's condition for reviving that allocation is unmet and K1 does not require its revival."
  open: "On Qwen3.5-4B integer state at identical total bytes, does identical protection placed on fast heads beat placement on slow heads by 6 points, lower open-thinking caps, and match buffered GGA within 3 points?"
  reason: "The 4.75-bit comparison fails byte arithmetic. The corrected comparison asks a new allocation question. A fast-head win identifies a useful placement rule; identifying recent content as the cause of commitment would require a separate prediction."
  contribution: "A win would give reasoning workloads a calibration-free low-bit state allocator competitive with buffered GGA; a resolved loss would rule out replacing GGA on the strength of the fast-head error correlation."

- id: "K2"
  verdict: PARK
  class: strong
  pattern: ""
  parent: ""
  missing: "Can 256 independent dictionaries resolve a compression-specific donor switch above both BF16 and placebo? On a small development batch, run both cue placements, both allocations, BF16 and the placebo after target-row restoration; retain all zero scores and project paired uncertainty at 256. Advance if both directional contrasts are resolvable within budget; retire the greedy donor-switch score on these units if switches are too rare or shared with BF16/placebo to distinguish them."
  searched: "2026-12-09 — induction heads competing repeated-prefix successors; KVFetch positional successor correct-prefix length; quantized retrieval donor suffix, decoy cue swap, copy provenance, wrong-record splice."
  nearest: "arXiv:2604.01094 §§2.3,3.3–3.4; arXiv:2610.08811 Table 1 and Appendix E. C-0110 open, E-0029 done; C-0144 refuted, E-0044 kill, G-0167; C-0148 refuted, E-0056 hold."
  shown: "Repeated cues favor their original successor in full precision. Fetching successors raised mean correct-prefix length from 10.84 to 28.86. E-0029 counted donor suffixes. E-0044 and E-0056 measured recovery of the target token. G-0167's targeted key-subspace revival condition is unmet; donor identity is a different estimand."
  open: "With both donor successors fixed and target KV rows restored, does moving the matching cue transfer the next greedy token to the new donor more often under compression than under BF16 and an unrelated swap?"
  reason: "The sign and identity of the wrong continuation distinguish cue-directed selection from nonspecific loss of target accuracy. Structural eligibility and the historical failure census do not establish precision for this signed contrast."
  contribution: "A win would identify a compression-amplified source-switch mechanism and justify testing its score against correct-prefix length, grid and knapsack on fresh free-running picks at both caps; a precise null accompanied by target recovery would favor successor availability."

- id: "K3"
  verdict: REJECT
  class: strong
  pattern: "wording-only"
  parent: ""
  missing: ""
  searched: "2026-12-09 — BreadthKV ThinKV long-CoT cap rate recent FP16 window; intermediate conclusions, delayed reuse, reasoning-step KV retention; fixed-prefix cache transplantation; sliding-window information transmission; commit failure quantization."
  nearest: "arXiv:2610.05685 §5.5 Table 6 and Appendix A; arXiv:2606.00206 §1; arXiv:2609.34049 Experiment 3. C-0152 parked, E-0065 done; C-0156 hypothesized, E-0073 feasibility registered; PI-6 proposed."
  shown: "BreadthKV already compared positional retention policies on dense reasoning. Weight quantization can increase abandonment of correct intermediate answers. E-0065 found gold in 30/79 capped BF16 hybrid traces. C-0156 compares stopping sensitivity with whole-sequence gradients; it has no dense recent-versus-conclusion transplant result."
  open: "Does compressed KV erase an available conclusion, or perturb stopping conditional on the same conclusion remaining accessible? The proposed positional contrast cannot condition on that distinction."
  reason: "Both mechanisms predict rescue through contextualized recent rows. Clean old rows can also influence a later stop. A 0.15 contrast identifies a location, and correlation with attention error identifies neither cause. This ambiguity persists with perfect precision, so a feasibility park would not change the decision."
  contribution: "Distinguishing conclusion loss from a stopping error would determine whether to protect evidence or optimize commit fidelity. A win or loss on the submitted contrast supports only the better transplant on selected traces and cannot select either metric."
```

```searches
searches:
  - query: "reasoning KV cache compression intermediate conclusions delayed reuse step-level utility versus recent-token saliency"
    where: "web"
    purpose: "Check whether preserving earlier reasoning steps already has a published operational score."
    found:
      - {id: "arXiv:2609.22158", title: "StepKV: Step-Aware KV Cache Compression for LLM Agents", relevance: "partial", note: "Sections 5.2 and 6.5 and Appendix C.3 combine step utility, including delayed reuse, with token saliency."}
    conclusion: "Step-aware retention has been tested on tool-agent trajectories. It does not distinguish conclusion loss from a stopping error in dense mathematical reasoning."
refs:
  - {id: "arXiv:2609.22158", title: "StepKV: Step-Aware KV Cache Compression for LLM Agents", url: "https://arxiv.org/html/2609.22158", verified: true, checked_at: "2026-12-09"}
papers:
  - {id: "arXiv:2609.22158", title: "StepKV: Step-Aware KV Cache Compression for LLM Agents", date: "2026-09", result: "Combining step utility and token saliency outperformed either signal alone in the reported ablation.", assumption: "Agent steps expose progress and delayed-reuse signals.", endpoint: "Compressed tool-agent QA and web-search performance", open: "Whether preserving a derived conclusion changes commitment conditional on that conclusion remaining accessible."}
```