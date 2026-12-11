One research gap survives review. When several query heads read the same quantized cache value, their errors can reinforce or cancel, and we do not yet know whether that changes which equal-memory allocation answers more accurately. The other draft questions become checks for existing work. I also reproduced the archived first-token lookup counts and confirmed that the saved outputs leave complete-answer accuracy unknown. [FACT:arXiv:2610.03027] [FACT:doi:10.18653/v1/2026.findings-eacl.156] [OBS:review.md] [OBS:experiment/results/raw] [INFER]

```response
- id: I1
  issue: "The arithmetic-path pilot is disproportionate, and its result needs a concrete search consequence."
  decision: alternative
  reason: "The random-draw deficits do not estimate the gaps between proposed parity pairs. A top-two gap greater than twice the maximum absolute logit change certifies an unchanged greedy token on a matched prefix, but a fraction of vulnerable token steps cannot certify aggregate answer parity. Fresh packed-path logits require a timed GPU run if matched archives are unavailable."
  changed: "C-0137 replaces the draft's separate inference-path pilot with operand verification and a common-prefix divergence check inside the existing key-packing test. A path-dependent scored ordering requires the same verified backend for both sides of that comparison."
- id: I2
  issue: "Residual migration and reused-prefix comparisons overlap the cache-commit trace and should be supporting work."
  decision: accept
  reason: "Value migration is a plausible explanation for some copy failures, but the archived outputs do not identify the decisive value's cache state. Published cross-method query-visibility changes leave a narrower allocation question, and the current verdict trace determines whether the proposed reuse comparison bears on this project."
  changed: "C-0138 records the value-migration trace under C-0106 and C-0091. C-0091 now records the conditional reuse check and leaves the transferred-mask result in C-0124 intact."
- id: I3
  issue: "A separate inference-path thread would duplicate the key-packing test's parity requirement."
  decision: accept
  reason: "Moving a key-range outlier changes the encoded state, while an arithmetic-path comparison holds that state fixed. The second comparison is a control for interpreting the first and can share its fixtures."
  changed: "C-0137 is a supporting task parented to C-0113. The separate inference-path research entry and split are removed."
- id: I4
  issue: "The shared-value question needs an alignment control and should justify its relatively expensive scored pilot."
  decision: alternative
  reason: "The papers already establish the local projection and shared-head geometry. An equal-magnitude alignment control is essential, but it can run on the first diagnostic fixture before committing to intact scoring. The unrelated parity and cache traces cannot resolve the shared-value question."
  changed: "C-0136 retains value 3 and makes the alignment control part of the first smoke test, with fresh complete-answer scoring conditional on a usable controlled contrast."
- id: I5
  issue: "The draft should address whether any feasible configuration can beat the baselines and whether a larger stratified sample could decide it."
  decision: alternative
  reason: "E-0022 already scored 20 band-uniform allocations per cap, and E-0030 measured profile rarity rather than quality. A best-of-sample interval concerns the frozen pool, and the proposed 40 GPU-hour estimate lacks a throughput measurement supporting the larger sample."
  changed: "C-0004 is annotated as a historical observation superseded by E-0022. C-0094 records a timing-sized equal-cost proposal-coverage comparison, with a fresh confirmation for any claimed winner. The proposed ceiling thread and pivot are omitted."
```

## Analysis

### Convergent

The archived lookup comparison needs complete answers. Both the draft and review identify a re-decode under a fixed response boundary and parser as the direct check. They also agree that a zero-GPU review of the locked shuffle question can reconcile the audit records. These agreements do not change either claim’s evidentiary status. [OBS:draft.md] [OBS:review.md] [OBS:experiment/audit.json]

**Comparator state.** E-0023 (audited comparison of corrected grid and intact knapsack) evaluated Qwen3-8B at 16,384 tokens, with 100 paired clusters per task and one greedy run per configuration at seed 0. Both arms fit each cap. Grid minus knapsack on the equal-weight six-task score was **−0.33 percentage points** at 5.155 GiB, with a paired 97.5% interval of **[−2.67, +2.00]**, and **+0.50 points** at 5.762 GiB, with an interval of **[−1.17, +2.33]**. The ordering remains unresolved at both caps. [OBS:E-0023] [Execution report](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/exec_report.md)

| Task | Grid minus knapsack at 5.155 GiB | Grid minus knapsack at 5.762 GiB |
|---|---:|---:|
| JSON key-value lookup | +1 pp | 0 pp |
| Natural Questions | 0 pp | 0 pp |
| TriviaQA | −2 pp | +3 pp |
| HotpotQA | +1 pp | −1 pp |
| Banking77 | −2 pp | +2 pp |
| CLINC150 | 0 pp | −1 pp |

### Divergent

**A — C-0136 (shared value errors and allocation ranking), research, value 3/5.** Can an independent-head sensitivity screen discard the better of two intact, equally feasible joint weight, key-value (KV) cache, and channel-pruning allocations because several query heads read the same quantized value? *Tailoring the Quantization Space for 1-Bit KV Cache Compression* derives projected value error per head. *FLAT-LLM: Fine-grained Low-rank Activation Space Transformation for Large Language Model Compression* treats shared values and distinct output projections in grouped-query attention. *Spend Bits Where Queries Look: KV Cache Vector Quantization with Attention-Preserving Transforms* pools statistics across heads for cache quantization. The remaining question is whether the shared value’s joint effect on a scored answer reverses an independent-head screen’s ordering of intact allocations. Search designers would use the result to decide whether individual-head measurements are sufficient to eliminate value-precision placements. [FACT:arXiv:2610.03027] [FACT:doi:10.18653/v1/2026.findings-eacl.156] [FACT:arXiv:2608.04074] [INFER] [Per-head value error](https://arxiv.org/html/2610.03027#A3), [Shared value projections](https://aclanthology.org/2026.findings-eacl.156.pdf#page=11), [Grouped-query calibration](https://arxiv.org/html/2608.04074)

For one stored-value error \(\delta v\) with queries and keys fixed, the local residual-stream displacement is \((\sum_h a_h W_{O,h})\delta v\), where \(a_h\) is head \(h\)’s attention weight on the value and \(W_{O,h}\) is its output projection. Individual-head magnitudes omit whether the projected errors point in the same direction. The closest closed project attempts used value-side fidelity or propagated attention-output error. The proposed contrast tests the effect of alignment on an answer decision while preserving the magnitude of each head’s perturbation. A change in local error can still leave complete answers unchanged. [OBS:knowledge/graveyard.jsonl] [INFER]

**Cheapest discriminating check.** Freeze two independent allocation pairs under a common hard cap using benchmark-free inputs. Start with one known-answer fixture. Verify that the same stored value reaches multiple query heads, then replay the measured error jointly and with a diagnostic alignment change that preserves each head’s perturbation magnitude. Hold the answer prefix, queries and keys fixed, and measure the gold-versus-rival logit change. If the control exposes a usable contrast and the parser passes, use separate intact decodes on fresh items. **Win:** both frozen pairs show a complete-answer ordering opposite to the frozen independent-head ordering, with simultaneous 95% intervals excluding zero for the intact accuracy gaps and an alignment-sensitive logit change in the predicted direction. **Kill:** after verified exposure and working controls, the joint 95% confidence region excludes the predicted disagreement in both pairs. Failed controls or wide intervals leave the question open. The draft’s **8–12 graphics processing unit (GPU) hours** is a planning estimate for the scored pilot, subject to timing the fixture with the alignment control. [OBS:draft.md] [INFER]

### Conflicts

- **Whether arithmetic alone changes a search decision.** The review expects effects smaller than the random-draw deficits. The draft identifies a mechanism by which even small logit changes can redirect greedy decoding. Use the existing key-packing hypothesis, C-0113, to resolve the practical question on its own frozen pair. Verify identical cache codes, scales, masks, boundaries and reconstructed operands within each allocation. Then inspect the first divergence on a common prefix. An archive and format check costs **0 GPU-hours**. If matched logits are missing, use one timed item before estimating a larger run. Any escalation to scored comparisons should depend on whether observed answer-level discordance can change the pair’s ordering. [FACT:arXiv:2506.09501] [FACT:arXiv:2405.04532] [OBS:review.md] [OBS:knowledge/claims.jsonl] [INFER] [Greedy decoding sensitivity](https://arxiv.org/abs/2506.09501), [Reduced precision in fused attention](https://arxiv.org/html/2405.04532)
- **Whether a larger sample decides the feasible ceiling.** E-0022 (audited band-uniform allocation trial) found **0 of 20** draws per cap matching knapsack on a frozen 600-item panel, with one greedy run per allocation. E-0030 (audited precision-profile census) found **0 of 4,096** placements per cap with profiles at least as rare as either structured reference under its sampling law. C-0003 (historical five-arm oracle deficit) likewise applies to its particular pool. The reviewer’s sample would measure a new pool’s maximum. At E-0022’s measured cost of about **26 GPU-hours**, ten times the number of scored allocations is roughly **260 GPU-hours** at similar throughput, subject to fixed costs and batching. Within C-0094 (what limits fixed-cost joint compression search), the cheaper decision is whether a benchmark-free proposal law reaches different feasible profiles and improves fresh scores at equal evaluation count. Start with a **0-GPU** profile and byte-count comparison. Time one scoring item before sizing a frozen comparison. [OBS:E-0022] [OBS:E-0030] [OBS:knowledge/claims.jsonl] [OBS:process/directives.md] [INFER]

### Dropped

- **Separate simulation-to-packed thread.** The arithmetic control now serves the active key-packing test. The reviewer’s *ISQuant: apply squant to the real deployment* reference establishes a general simulation-to-deployment concern in an 8-bit setting. It leaves mixed-precision cache ranking unresolved. [OBS:review.md] [FACT:arXiv:2407.11037] [INFER] [ISQuant](https://arxiv.org/abs/2407.11037)
- **Separate residual-migration and reused-prefix threads.** KIVI documents the residual buffer and streaming quantization. The project’s near-miss copies establish an output pattern, with the decisive value’s cache state still unknown. The cache-commit trace can establish whether migration occurs during the scored suffix. A matched reuse comparison is relevant to the current verdict only if the trace shows commitment before the full question is visible. Published query-visibility comparisons already establish the broader cross-method effect. [OBS:review.md] [OBS:E-0022] [FACT:arXiv:2402.02750] [FACT:arXiv:2607.11942] [FACT:arXiv:2505.23416] [INFER] [KIVI](https://arxiv.org/html/2402.02750), [Matched-budget query visibility audit](https://arxiv.org/abs/2607.11942), [KVzip](https://arxiv.org/abs/2505.23416)
- **Separate ceiling thread and pivot.** The empirical coverage question belongs to the active fixed-cost search thread. A fresh-panel winner can establish existence at a tested cap. A null sample limits what was found under that proposal law and scoring design. [OBS:review.md] [OBS:process/directives.md] [OBS:knowledge/claims.jsonl] [INFER]

## Open questions

- **C-0074 (complete-answer accuracy in the archived lookup comparison).** I matched 99 synthetic lookup prompts across three generator seeds and four distinct orders in E-0012 (fixed-allocation shuffle comparison). Across 396 prompt-orders per cap, with one greedy first-token prediction per order and configuration, knapsack-only versus `s0le`-only successes were **68 versus 5** at 5.155 GiB and **51 versus 1** at 5.762 GiB. The benchmark-free search pick `s0le` emitted ` The` in **67 of 68** and **48 of 51** knapsack-only cases, respectively. This makes preamble recovery plausible. The records stop at the first generated token. A complete-answer re-decode needs a frozen parser and response boundary, with cost estimated from one item. [OBS:experiment/results/raw] [OBS:experiment/code/e0012_shuffle.py] [INFER]
- **C-0093 (authoritative status of the shuffle audit).** The execution narrative passes the fixed-allocation comparison. The decisive review asked about E-0017 (ranking independently sampled allocations by shuffle agreement), and the machine record for E-0012 still has both pass fields false. Check the locked question and authoritative audit event without a GPU rerun. Until that check, the first-token recount is a descriptive archive result. [OBS:experiment/prereg.md] [OBS:experiment/audit_codex.md] [OBS:experiment/audit.json] [INFER] [Decisive review](/login2-data/leesangjun/SJ/actquant/rloop/iterations/0041-T11-A/audit_decisive_E-0012.md)

## Ranked shortlist

1. **C-0136 (shared value errors and allocation ranking), research, 3/5.** A replicated ordering reversal would change which sensitivity comparisons can safely screen feasible allocations. [INFER]
2. **C-0137 (simulated and packed operand parity), task, 1/5.** The existing key-packing test can use this control to distinguish changes in encoded cache contents from changes in execution arithmetic. [INFER]
3. **C-0138 (trace decisive value-cache migration), task, 1/5.** One trace can establish whether migration was present when a lookup suffix failed. [INFER]

Only the shared-value question clears the research floor. The two tasks have cheaper first checks, but their immediate decisions concern the validity and interpretation of existing tests. [INFER]

## Knowledge updates

The review cites draft IDs that were assigned to unrelated observations before this gate finalized. The additions below start at the current next free ID. The reviewer endorsed no status changes. [OBS:draft.md] [OBS:knowledge/claims.jsonl] [OBS:review.md]

```claims-jsonl
{"op":"add","id":"C-0136","kind":"problem","role":"research","value":3,"title":"Shared value errors and allocation ranking","statement":"It is open whether a quantization error in a value shared by several query heads makes independent-head sensitivity assessments discard the better complete-answer configuration among equally feasible joint weight, cache and channel-pruning allocations.","status":"open","closest_work":"arXiv:2610.03027 derives projected value error per head, doi:10.18653/v1/2026.findings-eacl.156 describes shared value representations with separate output projections, and arXiv:2608.04074 pools calibration statistics across heads for cache quantization.","open_difference":"The located studies leave open whether alignment of the response to one shared value error reverses an independent-head ordering of intact equal-memory allocations on scored complete answers.","who_acts":"Compression search designers would decide whether independent-head sensitivity can safely screen value-precision placements in a joint allocation search.","evidence":[{"type":"citation","ref":"arXiv:2610.03027"},{"type":"citation","ref":"doi:10.18653/v1/2026.findings-eacl.156"},{"type":"citation","ref":"arXiv:2608.04074"},{"type":"log","ref":"knowledge/graveyard.jsonl"}],"parents":["C-0085","C-0106"],"predictions":["Both frozen allocation pairs have complete-answer accuracy gaps opposite to their independent-head orderings, with simultaneous 95% intervals excluding zero and a gold-versus-rival logit contrast that changes in the predicted direction under an equal-magnitude alignment control."],"falsified_by":"With shared exposure verified and the alignment and parser controls passing, the joint 95% confidence region excludes the predicted ordering disagreement in both frozen pairs.","source":"A"}
{"op":"add","id":"C-0137","kind":"problem","role":"task","value":1,"title":"Verify simulated and packed operand parity","statement":"The byte-matched two-bit versus four-bit key-layout comparison needs an operand parity check before a scored ordering can be attributed to the shared key quantization range.","status":"open","evidence":[{"type":"log","ref":"draft.md"},{"type":"log","ref":"review.md"}],"parents":["C-0113"],"predictions":["The matched-path trace records equal cache codes, scales, masks and reconstructed operands within each allocation and identifies any first divergent greedy token on the common prefix."],"falsified_by":"A verified mismatch in the encoded or reconstructed operands makes an arithmetic-only comparison invalid for the tested backend pair.","source":"both"}
{"op":"add","id":"C-0138","kind":"problem","role":"task","value":1,"title":"Trace decisive value-cache migration","statement":"A cache trace is needed to determine whether the value behind an archived near-miss lookup copy enters low-bit storage during the scored answer suffix.","status":"open","evidence":[{"type":"experiment","ref":"E-0022"},{"type":"citation","ref":"arXiv:2402.02750"}],"parents":["C-0106","C-0091"],"predictions":["One diagnostic replay identifies the storage precision and migration step of the target value and the packing state of its key through the scored suffix."],"falsified_by":"A valid replay showing no target-value transition during the scored suffix rules out within-answer migration for that fixture.","source":"both"}
{"op":"update","id":"C-0091","notes":"Record which request tokens are visible when the verdict backend first commits the compressed cache. Consider a matched reused-prefix comparison for the existing verdict only if the trace establishes commitment before the complete question is visible, with cache policy, token positions and attention backend held fixed."}
{"op":"update","id":"C-0004","notes":"The statement describes the original archive. E-0022 subsequently scored 20 band-uniform feasible configurations per cap at 5.155 and 5.762 GiB. None matched the intact knapsack on the frozen 600-item panel."}
{"op":"update","id":"C-0094","notes":"E-0022 measured scores in a band-uniform pool, and E-0030 measured precision-profile rarity under a registered placement law. Neither measured the feasible-space maximum. For the proposal-coverage branch, compare benchmark-free proposal laws at equal full-evaluation cost, check profile reach and exact bytes before scoring, and independently confirm any reported winner if it was identified by verdict scores."}
```

```refs-jsonl
{"id":"arXiv:2610.03027","title":"Tailoring the Quantization Space for 1-Bit KV Cache Compression"}
{"id":"doi:10.18653/v1/2026.findings-eacl.156","title":"FLAT-LLM: Fine-grained Low-rank Activation Space Transformation for Large Language Model Compression"}
{"id":"arXiv:2608.04074","title":"Spend Bits Where Queries Look: KV Cache Vector Quantization with Attention-Preserving Transforms"}
{"id":"arXiv:2506.09501","title":"Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference"}
{"id":"arXiv:2405.04532","title":"QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving"}
{"id":"arXiv:2407.11037","title":"ISQuant: apply squant to the real deployment"}
{"id":"arXiv:2402.02750","title":"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache"}
{"id":"arXiv:2607.11942","title":"How Query Visibility Changes KV-Cache Compression Rankings: A Matched-Budget Audit"}
{"id":"arXiv:2505.23416","title":"KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction"}
```

```searches-jsonl
{"query":"grouped query attention shared value quantization error sibling query heads joint output projection alignment downstream allocation ranking mixed precision value cache","where":"web","purpose":"Check whether a published grouped-query analysis already establishes shared-value alignment effects on intact allocation ordering.","found":[{"id":"doi:10.18653/v1/2026.findings-eacl.156","title":"FLAT-LLM: Fine-grained Low-rank Activation Space Transformation for Large Language Model Compression","relevance":"high","note":"Appendix A establishes the shared value projection and individual output projections for low-rank compression."}],"conclusion":"The projection geometry is established. The located sources do not establish a complete-answer ranking reversal from shared value error."}
{"query":"\"Spend Bits Where Queries Look\" attention-preserving transforms shared value arxiv value projection","where":"web","purpose":"Check the primary source for the closest transform-coding alternative to the shared-value question.","found":[{"id":"arXiv:2608.04074","title":"Spend Bits Where Queries Look: KV Cache Vector Quantization with Attention-Preserving Transforms","relevance":"high","note":"Appendix F.5 pools query statistics for shared keys, and the value transform preserves attention outputs."}],"conclusion":"The study accounts for head sharing in quantizer calibration. Its grouped-query derivation does not test shared value error alignment at scored answer decisions."}
{"query":"Primary-source checks for arXiv:2610.03027, doi:10.18653/v1/2026.findings-eacl.156, arXiv:2506.09501, arXiv:2405.04532, arXiv:2407.11037, arXiv:2402.02750, arXiv:2607.11942, and arXiv:2505.23416.","where":"web","purpose":"Verify the exact titles and the scope of the precedents retained after review.","found":[{"id":"arXiv:2610.03027","title":"Tailoring the Quantization Space for 1-Bit KV Cache Compression","relevance":"high","note":"Appendix C derives a per-head projected value error."},{"id":"arXiv:2407.11037","title":"ISQuant: apply squant to the real deployment","relevance":"partial","note":"The simulation-to-deployment discussion is generic and concerns an 8-bit setting."},{"id":"arXiv:2607.11942","title":"How Query Visibility Changes KV-Cache Compression Rankings: A Matched-Budget Audit","relevance":"high","note":"The comparison establishes cross-method ranking changes under query visibility."}],"conclusion":"The retained citations support the mechanisms and controls described in the synthesis. The draft contains the earlier discovery queries, and the review records its independent simulation-versus-deployment query."}
```

~~~brief
**What changed.** The draft’s four questions narrowed to one research gap about shared cache values, plus checks that belong to existing work.

**Question.** Can measuring attention heads individually cause a search to discard the better compression allocation at the same memory cap?

**Result.** Several attention heads can read the same quantized cache value. Their errors can reinforce or cancel after projection. We don’t know yet whether that changes which allocation gives more correct complete answers. The archived lookup comparison also remains unresolved because it saved only the first generated token.

**Why we think so.** Verified papers establish the shared-value geometry. The effect on allocation ranking is reasoning only. An audited random-allocation trial found zero of 20 draws per cap matching the knapsack at 5.155 and 5.762 gibibytes on its fixed panel. The best score achievable by structured search remains unknown.

**What would prove it wrong.** After verifying that multiple heads read the same perturbed value, obtain paired complete-answer results precise enough to rule out the predicted ranking disagreement in both frozen pairs.

**Disagreements.** The reviewer favored a larger sample to judge the achievable ceiling. We retain the coverage question in the ongoing search thread, where the comparison can hold evaluation cost fixed.

**Next.** Design the shared-value test in its own thread. Time one controlled item before committing to the scored pilot, provisionally estimated at 8–12 graphics processing unit hours. Review the locked shuffle audit using existing records at zero graphics processing unit hours.
~~~

The main thread has results in its inbox and can advance the audit reconciliation at zero GPU cost. The shared-value question needs an independent design. The supporting checks attach to existing claims. [OBS:STATE.yaml] [OBS:experiment/audit.json] [OBS:knowledge/claims.jsonl] [INFER]

```vote
next: A
focus: [C-0074, C-0093]
reason: "Document the limit of the archived lookup comparison (C-0074) and reconcile the shuffle audit with its locked question (C-0093), while the shared-value allocation-ranking question (C-0136) moves to independent design."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: [C-0136]
priority: normal
escalate: false
escalate_reason: ""
```