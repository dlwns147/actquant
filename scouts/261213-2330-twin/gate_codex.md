**K1 — PARK, moderate.** The revised transplant can establish a genuine information-transfer result. Its value for allocation remains conditional on whether retaining the operand directly is cheaper.

**K2 — REJECT, moderate.** The dense twin repairs the previous configuration-only question, but the proposed interaction cannot identify recurrent substitution. More importantly, the paper supplying the rival explicitly rejects the budget-only interpretation.

## K1 — Can recurrent state carry a reasoning operand after its KV is gone?

**Strongest case against.** The underlying allocation deficit has not been established. O-new-1–3 show that switching among five existing recipes buys essentially nothing and that PK loses predominantly through capped generations. They do not establish that forgotten operands cause those failures. E-0111's audited kill retires late state switching against PK. E-0106 concerns whole-component accuracy costs by length. Neither establishes a reason to spend another 39.3 MiB preserving recurrent values.

There is a substantial published prior against success. [How Linear Attention Remembers, §4.1](https://arxiv.org/html/2609.33093v1) replaces recurrent/local memory, attention KV, or both immediately before querying. Qwen3.5-4B's recurrent intervention recovers 0.2–3.6% of the donor effect across retrieval, latest-value and integration conditions. KV recovers 96–100%. [What Attention Recalls and Recurrence Controls](https://aclanthology.org/2026.findings-emnlp.2061.pdf) likewise separates exact content from recurrent control through memory-channel swaps.

The important distinction is the recipient. [Who Asks, Who Answers, §5.2](https://arxiv.org/html/2611.01909v1) reports 99% retrieval redirection after transplanting the Address block's recurrent states in Qwen3.5-9B. Both prompts contain the same dictionary. K1 removes that explanation by keeping every recipient KV row and convolution history independent of the randomized donor operand.

Consequently, exact donor-specific transformation after the operation is disclosed supplies information that the pure addressing account lacks. This is a substantive repair of the rejected donor-swap question in HISTORY batch 261210-1516-hyb-kvdyn-0R5m. C-0145/G-0164 remains refuted on wrong-record retrieval. Its revival condition has not been established, and K1 tests a different prediction.

**What the intervention identifies.** A positive result establishes usable operand information in the transplanted state at the probe boundary. During the intervening 512 tokens, donor attention can repeatedly retrieve the operand and rewrite it into recurrence. Thus the result does not establish autonomous retention for 512 tokens after eviction. The distinction determines when an allocator could discard the block.

A negative result likewise retires the FP32 advantage for this transplant and reader at this horizon. A conflicting third-value recipient can suppress a recoverable donor signal, so failure does not establish that recurrence contains no operand information.

**Feasibility.** The primary difference is bounded between −1 and +1 per independent prefix, including when the two donor directions are averaged within prefix. The conservative projected half-width is \(1.96/\sqrt{1024}=6.13\) points. That is compatible with the proposed ten-point diagnostic, although the simultaneous control contrasts need their own observed paired uncertainty.

The payload arithmetic checks out. The 80 MiB KV reservation and 48 MiB state leave approximately 10.61 decimal MB under the cap. The [GGA+PW paper, §4.3 and Tables 7–8](https://arxiv.org/html/2610.39931v1) makes the recent-write window part of the representation. The pilot must demonstrate its faithful reconstruction and actual live allocations.

Under D-013, 64 GPU-hours allow **225 GPU-seconds per eligible prefix** at 1,024 prefixes, including the amortized cost of rejected prefixes, all donor constructions, recipient reconstruction, probes and controls. The proposed 24–48 GPU-hours imply approximately 84–169 GPU-seconds per prefix. Neither throughput nor the eligible pool is measured in the packet.

The single decisive prerequisite is a successful end-to-end pilot of the registered diagnostic. Its outcome determines whether a controlled ten-point comparison is available within the cap.

**Contribution if successful.** A hybrid can expose a randomized arithmetic operand through recurrent memory alone at the point of eviction, and recurrent write precision determines whether that operand remains usable.

**Contribution if unsuccessful.** Retire preserving FP32 specifically for this form of operand transfer at the tested horizon. The proposed direct-retention comparison remains necessary before changing deployment practice.

## K2 — Does the hybrid move the precision–count optimum?

**The published rival is misidentified.** [BreadthKV §5.2, Tables 3–4 and Appendix B](https://arxiv.org/html/2610.05685v1) explicitly observes model dependence. At 1,024 FP16-token-equivalent bytes, calibration selects four bits on R1-Qwen-7B and two on both R1-Llama-8B and Qwen3-8B. The budget-indexed table transferred from R1-Qwen loses to two bits on Qwen3-8B in all six evaluated AIME and MATH500 settings, by 2.0–18.8 points. The authors specifically identify trace length and other model differences as unresolved explanations.

That is already a dense-only demonstration of the qualitative WIN pattern being attributed to recurrence. The nearest published practice is model-specific calibration, with mean held-out regret of 0.83 points across 18 settings. There is no established fraction-only rule whose failure here would overturn current practice.

[Native Compressed Attention, §4 and Appendix D](https://arxiv.org/html/2612.00550v1) supplies additional evidence that hybrids can be more sensitive to existing compression methods. Its prompt-compression results do not establish a sign for the proposed decode-time bit-width interaction.

**The proposed WIN admits a concrete rival.** Consider the following hypothetical accuracies, in percentage points, generated solely by different sensitivities to low-bit attention reads.

| Model | b2 | b3 | b4 | b8 | b16 |
|---|---:|---:|---:|---:|---:|
| Hybrid | 61 | 68 | 72 | 76 | 65 |
| Dense | 72 | 76 | 73 | 70 | 60 |

The interaction is \(8-(-6)=14\) points. The optima are eight and three bits. With sufficiently concentrated item-level differences, both WIN conditions hold. These curves require no recurrent representation of evicted tokens. Different attention-layer concentration, quantization sensitivity, trace lengths or termination behavior suffice. The existing E-0097 and O-new-3 results make the termination rival particularly relevant.

The converse decision also fails. Both models can have identical b8-minus-b3 differences while their optima differ at b2 or b4. Even a perfectly measured zero interaction would therefore permit the stated KILL alongside a meaningful failure of optimum transfer.

**Internal ownership.** The previous PI-1 re-gate rejected a single-model recipe contest as incremental. K2 adds a genuine interaction absent from that contest. E-0113 is still engineering readiness, with no verdict. E-0097/G-0171 killed long-trace dNLL allocation against short-KL knapsack at the decision tier. Its termination-related revival condition remains unmet. None owns the proposed twin contrast, so MERGE is unwarranted.

**Feasibility and precision.** The primary grid costs 132 million projected tokens. The secondary fraction adds 66 million and the two-seed hybrid PK anchor adds 13.2 million. At the proposed 3,000 tokens/s, those arms alone cost approximately 19.6 GPU-hours. Adding the proposed four-hour screen yields 23.6 GPU-hours before engineering overhead. Compute is plausibly available.

The existing screen contains 556 hybrid items with A0 length at least 8K. Its intersection with the dense eligibility condition cannot supply 600 items. A larger held-out pool may exist, but its joint yield is missing in packet.

The precision projection also requires covariance assumptions. Let \(H_i,D_i\) be the two-seed-averaged within-model differences for item \(i\). The interaction half-width is

\[
1.96\sqrt{\frac{\operatorname{Var}(H_i)+\operatorname{Var}(D_i)
-2\operatorname{Cov}(H_i,D_i)}{600}}.
\]

For a four-point half-width, the item-level interaction SD must be below approximately 0.500. If each individual seed's difference has SD 0.6 and all seed and cross-model covariances vanish, the projected half-width is **4.80 points**. Positive cross-model covariance could improve that result. The relevant paired rows do not exist in the packet, so the precision objection is unresolved. It is not the basis of rejection.

**Required repair.** Establish whether changing access to recurrently carried information *within the hybrid* changes the marginal cost of eviction relative to quantization, with a control for generic changes in generation and baseline competence. The dense twin can remain a reference. Alternatively, derive an allocation rule from an independently established mechanism and contest it against per-model BreadthKV calibration and the strongest eligible hybrid recipe at matched peak cost. A win must improve the allocation decision beyond recalibrating each checkpoint independently.

**Contribution if successful.** Demonstrating that recurrent information changes the marginal value of retained attention tokens could justify a hybrid-specific allocation principle.

**Contribution if unsuccessful.** A valid negative would retire recurrent substitution as the reason to depart from independently calibrated decode-cache allocation on these units. The present interaction cannot deliver that negative.

```gate
gate:
- id: "K1"
  verdict: PARK
  class: moderate
  pattern: ""
  parent: ""
  missing: "Whether the registered donor-independent operand diagnostic is executable with a competent reader and resolvable controls within 144.83 MB and 64 GPU-h. Run the proposed 32-prefix end-to-end pilot, charging eligibility screening, all donor directions, codec reconstruction, recipient construction, sham and explicit-operand probes. Require a projected 1,024 independent eligible prefixes at <=225 amortized GPU-seconds each, measured peak within cap, and paired control precision sufficient to exclude a comparable generic effect. If feasible, adopt the boundary-transfer diagnostic. If infeasible, do not launch the verdict or interpret a null."
  searched: "2026-12-13 reused searches.jsonl 1059 'LLM hybrid linear attention generated scratchpad counterfactual swap recurrent state same query identify answer identity reasoning KV cache content', 1060 'arxiv causal state swap chain of thought counterfactual intermediate values patches hidden state reasoning scratchpad activation patching arithmetic token operands', 1075 'hybrid Qwen3.5 recurrent state substitutes attention KV cache eviction reasoning generated tokens GateSight StacKV', 1079 'arxiv recurrent query Qwen3.5 hybrid attention causal mediation recall query construction swap; How Linear Attention Remembers', 1080 'Qwen3.5 recurrent state generated arithmetic operand eviction after:2026-12-09 before:2026-12-14'. Live 2026-12-13 'Qwen3.5 recurrent state donor arithmetic scratchpad memory transplantation after:2026-12-12'. Checked primary methods and results."
  nearest: "arXiv:2609.33093 §4.1 Fig.6, arXiv:2611.01909 §5.2 Fig.4b, 2026.findings-emnlp.2061 state-swap experiment, arXiv:2610.39931 §4.3 Tables 7–8, frontier Hybrid #1 arXiv:2611.38968. Internal C-0145/E-0047 refuted G-0164, HISTORY 261210-1516-hyb-kvdyn-0R5m rejected donor swap, E-0106 running, E-0111 audited kill, O-new-1–3."
  shown: "Prompt-based Qwen3.5-4B recurrent interventions recover 0.2–3.6% versus KV 96–100% of donor effect. Address-state transplant redirects shared-dictionary retrieval in 99% of Qwen3.5-9B cases. GGA@4+PW-S8 provides 69.83% seven-task macro at 5.784 effective state bits. G-0164 found 6/200 wrong records and requires >=10% excess wrong records to revive that address claim. E-0111 retired late switching against PK. The five-codec switching oracle finds no headroom."
  open: "Whether FP32 versus GGA+PW donor writeback raises exact post-swap transformed-operand accuracy by >=10 points after 512 replay tokens with donor-independent recipient KV and convolution, and whether the donor signal survives under the common reader. Subsequent eviction benefit against direct retention remains open."
  reason: "A randomized donor value absent from every recipient cache cannot be obtained reliably by merely selecting a donor-specific KV entry. The revised contrast can overturn the prompt-only storage prior on these generated-prefix units. It identifies information at the transplant boundary. Donor KV can refresh state during replay, and the diagnostic does not price the alternative of retaining the operand directly. Projected independent-prefix half-width 6.13 points at n=1024. Payload leaves 10.61 decimal MB. Actual eligibility, control precision and charged replay remain unmeasured."
  contribution: "Establish or retire a precision-dependent recurrent channel for using randomized reasoning operands at eviction, determining whether that channel merits a matched-cost allocation contest."
  repair: "Restrict the diagnostic conclusion to usable information at the transplant boundary. Autonomous survival after eviction requires removal of donor-dependent KV throughout the retention interval. Require GGA+PW with direct operand retention and the best eligible incumbent before recommending FP32 expenditure."
  accept_if: ""
- id: "K2"
  verdict: REJECT
  class: moderate
  pattern: "association-as-mechanism"
  parent: ""
  missing: ""
  searched: "2026-12-13 reused searches.jsonl 1067 'KV cache eviction hybrid linear attention model recurrent state compensates evicted tokens reasoning decode 2026', 1068 'arXiv 2610.14754 abstract (GateSight)', 1075 'hybrid Qwen3.5 recurrent state substitutes attention KV cache eviction reasoning generated tokens GateSight StacKV', and prior 261213-2215-breadth searches 'BreadthKV hybrid precision count eviction progressive decode Qwen3.5 after:2026-12-12' and 'SnapKV-D Qwen3.5 quantization decode token retention matched bytes 8-bit hybrid reasoning'. Live 2026-12-13 'BreadthKV Qwen3.5 hybrid optimum decode bit width after:2026-12-12'. Checked BreadthKV main results and Appendix B and NCA hybrid comparison."
  nearest: "arXiv:2610.05685v1 §5.2 Tables 3–4, §5.6 and Appendix B Dev/Test results, arXiv:2612.00550v1 Fig.6 and Appendix D, arXiv:2609.33093 §4.1. Internal prior 261213-2215-breadth PI-1 rejected incremental, E-0113 running engineering only, E-0097/C-0163 audited kill G-0171, E-0111 audited kill, O-new-1–3."
  shown: "BreadthKV explicitly reports that width depends on model and budget. At B=1024 dense calibration selects 4/2/2 bits on R1-Qwen/R1-Llama/Qwen3. Its budget table trails 2 bits by 2.0–18.8 points across six Qwen3-8B settings. Per-model calibration has 0.83-point mean held-out regret across 18 settings. NCA finds greater hybrid sensitivity on prompt compression. E-0097 found 71.8% versus 71.8% for long versus short score selection, with unfinished thinking dominating losses. G-0171's revival condition is unmet."
  open: "The two specified checkpoints' five-width optima at f=17.6% and 2f remain unmeasured. Whether recurrent information changes eviction's marginal cost relative to quantization also remains open. The latter is not identified by the proposed cross-checkpoint interaction."
  reason: "A model-specific low-bit read sensitivity rival with zero recurrent substitution gives hybrid accuracies [61,68,72,76,65] and dense [72,76,73,70,60] for b=[2,3,4,8,16], satisfying D=+14 points and ordered optima with sufficiently concentrated errors. Conversely D=0 permits different optima at other widths. Both decision rules fail. The published dense account already allows model-specific optima. All projected arms plus screening cost about 23.6 GPU-h. Existing hybrid eligible n<=556 before dense intersection. A four-point half-width at 600 requires item interaction SD<0.500. Independent 0.6-SD seed differences project to 4.80 points, with actual covariance missing. Rejection follows from identification even at unlimited precision."
  contribution: "A causal recurrent-substitution result could change whether hybrid serving uses a distinct precision–retention allocation principle. A valid loss would retire recurrence as the reason to depart from per-model calibration on this scope."
  repair: "Use a within-hybrid intervention that changes access to recurrently carried information and tests its interaction with eviction versus low-bit reads while controlling generic competence. Retain dense as reference. Alternatively derive a mechanism-based allocation method and require matched-cost improvement against per-model BreadthKV calibration and the strongest eligible hybrid incumbent. Replace the two-width KILL with a decision on actual transfer regret over the full grid."
  accept_if: ""
```