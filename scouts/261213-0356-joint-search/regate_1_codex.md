| Candidate | Verdict | Class | Decisive objection |
|---|---|---|---|
| K1 | REJECT | strong | The shipping rules can select a demonstrably inferior schedule. |
| K2 | REJECT | strong | WIN does not establish that decay editing changes the winning allocation. |

Both revisions resolve substantial objections from the first review. K1 now has a valuable method comparison. K2 retains a valuable allocation question, but its revised decision rule does not answer it.

## Evidence recovered for both candidates

I located the PI’s [E-0108 MATH results](../../../experiments/E-0108/results/gs15/analysis/joint108_math7.md), [ZebraLogic results](../../../experiments/E-0108/results/gs15/analysis/joint108_zebra.md), [RULER results](../../../experiments/E-0108/results/gs15/analysis/joint108_ruler7.md) and [frontier](../../../process/frontier.md) in the parent workspace.

The available MATH table contains 400 items from short200 and e90. It does not include the proposed new200 extension.

| A0 output length | Paired items | KV4+FP32 | KV3+FP32 | KV2+FP32 | KV3+GGA+PW |
|---|---:|---:|---:|---:|---:|
| <4K | 102 | .931 | .912 | .941 | .961 |
| 4–8K | 100 | .890 | .960 | .850 | .940 |
| 8–16K | 73 | .849 | .753 | .534 | .658 |
| Capped | 125 | .216 | .192 | .088 | .168 |

Three findings materially affect the re-gate.

- **The directly observed state deficit at KV3 is 9.6 points**, with paired 95% interval [−1.4, +20.5]. The other 9.6 points of the cited 19-point gap come from KV4 versus KV3 at FP32 state, with interval [+4.1, +16.4]. The pooled KV comparison cited by both candidates obscures this long-output difference.
- **K3S5 already leads KV2+FP32 by 12.4 points** in this bin. That makes an unchanged winner under κ=2 a concrete alternative for K2.
- There are 73 verified primary MATH clusters, 202 short-output guardrail clusters and 54 long-output ZebraLogic clusters. The existing RULER evaluation has 200 instances per length. Two continuations per item do not double the independent item count.

The paired interval for the observed KV3 state contrast has a half-width of approximately 11 points. This does not establish the proposed schedule’s precision, since its paired disagreements could be quite different. I make **no rejection on projected precision**.

For cost accounting, K1's verified long-output MATH subset alone implies 1,022 generations across five primary and two secondary arms at two continuations per item. Five-arm short-output evaluation adds 2,020 generations. ZebraLogic and RULER, the unverified extension and packed measurements remain additional charges. The stated 18M-token calculation covers only part of the proposed work. The records do not establish that the 64 GPU-hour cap is exceeded.

## K1 — Reservation-derived late state switching

### Earlier objections

| Earlier objection | Revision and judgment |
|---|---|
| “Constant hazard satisfies WIN.” | **Resolved.** “Hazard and the time-shape of damage are not in WIN.” A benefit from fewer rounded tokens is a legitimate method benefit. |
| “The proposed 6000-token intervention also differs from the derived roughly 10189-total-token binding point.” | **Resolved in principle.** “Use measured bytes from engine98 to set L before launch.” The binding point must include prompt occupancy. |
| “Outcomes (a) and (b) both select ‘fp32 until the reservation binds, then compress’.” | **Resolved.** The revised comparison allows a competing KV allocation to defeat the proposed schedule. |
| “The generated text, which no state upgrade undoes, would produce the same (a)-WIN.” | **Resolved for adoption.** The carrier interpretation is secondary. The proposed survival residual still cannot identify the carrier, so it cannot support a causal attribution. |
| “Static KV2+fp32” and “fp32 state + KV progressive” were absent. | **Substantially resolved.** Both appear in the primary contest. The progressive arm needs the published method’s eligible allocation components. |
| Conversion and queue costs were missing. | **Resolved in specification.** Both are explicitly charged. The PI’s 4.8 ms measurement is for 512 rows, so it does not by itself establish the stated per-sequence throughput. |
| Eligible records were missing. | **Partially resolved.** The available table verifies 73 primary MATH items. The new200 contribution remains unverified. |

### Value and novelty

The earlier incremental assessment does not survive the new question.

[PM-KVQ, §§3–4](https://arxiv.org/pdf/2505.18610v2) progressively reduces KV precision and allocates precision across blocks under a memory constraint. The [official implementation](https://github.com/thu-nics/PM-KVQ) also describes positional interpolation for calibration. The frontier records 64.79% versus KIVI’s 51.88% on DeepSeek-R1-Distill-Llama-70B AIME-2024 at a two-bit target. That population has no competing GDN running-state allocation.

[E-0078](../../../experiments/E-0078/results/tables.md), C-0159 parked, is closer. It compared progressive KV4→KV2 against static KV2 on 120 hard MATH items with W4 and **PACE48**, obtaining .433 versus .325 at 97.8 MiB peak KV. It did not exchange recurrent-state precision for KV occupancy.

The other gate’s cited E-0073 result concerns the predictive failure of a stop-position score on 78 closing traces. E-0082 concerns a KV-removable perturbation tail. LeapQuant, ReplaySSM and [StateTier, Table 1](https://arxiv.org/pdf/2612.07603) establish alternatives to repeated low-precision recurrence. None decides the proposed matched-reservation contest.

The new contribution is a policy derived from two constraints, namely the sensitivity of the running state to repeated rounding and the growth of KV occupancy. A win would establish a new use of otherwise idle reservation capacity. A valid loss would retire this particular FP32-to-GGA+PW exchange against the eligible alternatives.

### Deciding objections

**1. Created by this revision — the shipping rules contradict the primary contest. This is the single blocking objection.**

The revision says:

> “if arm 5 beats both arm 4 and arm 3 by ≥ +0.03, the two schedules are additive and the joint schedule ships.”

Consider these population accuracies, with all guardrails satisfied and arbitrarily precise estimates.

| Arm | Accuracy |
|---|---:|
| 1. Static K3S5 | .84 |
| 2. Static KV2+FP32 | .70 |
| 3. Progressive KV+FP32 | .74 |
| 4. Late state switch | .75 |
| 5. Combined schedule | .79 |

Arm 5 satisfies its shipping clause. Arm 1 is five points better. The KILL clause simultaneously retires state schedules and selects arm 1.

This reverses the actual deployment decision. It survives perfect measurement and unlimited precision. Beating two component recipes also does not establish additivity.

The cheaper-recipe clause creates a second contradiction. A late switch one point below an incumbent can satisfy KILL and simultaneously ship on throughput. A throughput tie does not resolve that conflict without a mutually exclusive decision order.

**2. Still open — the eligible comparator must implement the actual progressive method.**

The earlier objection named “PM-KVQ / E-0078 style.” The revised arm says “4->3->2 bits sized to the cap.”

The published method uses progressive precision reduction, sensitivity-based block allocation and positional calibration. Its [experimental setup](https://arxiv.org/pdf/2505.18610v2) distinguishes budgets where block allocation can exploit slack from budgets where the final precision is effectively uniform. A fixed global staircase is sufficient only when the other eligible components cannot change the allocation or are included in the implementation.

This matters if the late state switch beats a global staircase while an eligible block-allocated progressive KV policy beats the switch. That reverses which memory component the server should protect. The existing arm can implement the appropriate comparator without adding another arm.

**3. Created by this revision — the common reservation needs an explicit definition.**

The revision requires “one measured reserved peak (within 2% of bytes).”

Using the [official model configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json), the packet's effective KV rates and 5.784-bit state representation gives approximately:

| Recipe | Ideal 16,384-token payload |
|---|---:|
| K3S5 | 118.2 MB |
| KV2+FP32 | 125.8 MB |
| KV3+FP32 | 159.4 MB |

The first two differ by approximately 6.5% relative to K3S5. Packed overhead may change this. The difference cannot be assumed away by the original 133–135 MB estimates.

Choose one actual reservation that admits all primary recipes, charge unused capacity to that reservation, and derive both schedules from it. Explicitly separate the 32K long-input guardrail’s length-specific reservation. A 16K total-cache reservation cannot hold the same KV3 representation at 32K.

These are correctable within the existing contest. The `accept_if` below supplies a single replacement decision rule.

## K2 — Does decay editing move the allocation optimum?

### Earlier objections

| Earlier objection | Revision and judgment |
|---|---|
| “The identical −0.1 correct-logit perturbation … yields excess NLL .0167 and .0084.” | **Resolved for shipping.** “The cause (KL ratio) never enters WIN.” The secondary KL observation still does not identify propagation. |
| “Generic shortening can simultaneously recover capped responses.” | **Still open for the revised field decision.** An arm-neutral improvement can satisfy the revised WIN without changing the allocation. |
| “The proposed arms omit KV4+GGA+PW+κ2.” | **Partially resolved.** The arm is named, but the POC does not actually include its KV3+FP32 rival at both κ values or establish that they fit the stipulated common cap. |
| KV2+FP32 and progressive KV at κ2 were absent. | **Resolved in specification.** Both now receive the edit. |
| Relative-scale codecs can invalidate the proposed half-life interpretation. | **Resolved for adoption.** The revision withdraws the claim that a null disproves the bound. A KL null also cannot independently establish an unchanged propagation horizon. |
| The teacher-forced screen conflicts with E-0107’s shelving. | **Resolved as a decision dependency.** Generation determines adoption. There is no reason to restore the screen as a mandatory gate. |
| Unit records were missing. | **Partially resolved.** The same verified counts and limitations apply as for K1. |

The earlier reference-distribution counterexample also generalizes to KL. For a small fixed binary logit perturbation \(\delta\),

\[
D_{\mathrm{KL}}(p\Vert q)
\approx \tfrac12p(1-p)\delta^2.
\]

Moving \(p\) from .84 to .92 gives a ratio of approximately .548 with identical perturbation magnitude. Teacher-forcing the same tokens does not fix the internal recurrent inputs across κ values. This limits the causal label only.

### Value and novelty

[Forget Faster, §§3–4 and Appendix B](https://arxiv.org/pdf/2611.40077) establishes the checkpoint edit and generic shortening across finite generation budgets. [HybridQuant, Proposition 1 and §§7.1–7.2](https://arxiv.org/pdf/2611.38968) establishes a state-error bound and the failure of its straightforward layer-ranking prediction. DAMP assigns precision according to decay-related sensitivity. E-0074, E-0075 and E-0082 investigate allocation and sensitivity mechanisms without crossing the decay edit with the competing serving recipes.

The remaining question is potentially strong because it asks whether a free change to recurrence dynamics reverses the preferred allocation of scarce runtime memory. If the only surviving result is which existing recipe performs best at κ2, its value falls to incremental.

### Deciding objections

**1. Created by this revision — the revised WIN admits the unchanged-optimum rival. This is the single blocking objection.**

The new question asks:

> “does the winning allocation at a fixed reserved per-sequence peak move toward a compressed state … or stay with KV bits?”

The decision rule instead requires:

> “K3S5+κ2 (or KV4+GGA+PW+κ2) beats the best equal-byte κ2 arm by ≥ +0.04.”

Consider the following population results, with every guardrail satisfied.

| Recipe | κ1 | κ2 | Change |
|---|---:|---:|---:|
| K3S5 | .66 | .76 | +.10 |
| KV2+FP32 | .53 | .63 | +.10 |
| Progressive KV+FP32 | .60 | .70 | +.10 |
| Late state switch | .61 | .71 | +.10 |

The compressed state wins by five points at κ2. Every arm gains exactly ten points. K3S5 was already optimal at κ1. This is precisely the revision's generic-shortening rival.

The scenario is consistent with the observed ordering between K3S5 and KV2+FP32 in E-0108. The revised WIN would falsely attribute an existing allocation preference to decay editing.

The third-recipe rule has the same defect. A late switch improving from .50 to .54 while a static recipe improves from .70 to .72 qualifies for the stated differential-gain rule and would ship despite being 18 points worse.

**2. Still open — the advertised KV upgrade does not have its matched counterfactual.**

The repair claims:

> “KV4+GGA+PW+κ2 vs KV3+fp32 -> both are arms at matched measured bytes.”

The actual POC specifies K1 arms 1–4 at both κ values, plus KV4+GGA+PW at κ2. K1 arms 1–4 contain no static KV3+FP32 arm. The KV4+GGA+PW recipe lacks its κ1 counterpart.

Moreover, the ideal KV4+GGA+PW and KV3+FP32 payloads are approximately 151.7 and 159.4 MB, already about 5% apart. Both exceed the analogous K3S5 and KV2+FP32 payloads substantially. Whether the packed representations admit all of them under the claimed single reservation remains unestablished.

A KV4+GGA+PW win could simply be the benefit of spending additional bytes, or a recipe that already won before decay editing. Either reverses the claimed reason to change allocation.

**3. Created by this revision — the reuse dependency can omit the actual incumbent.**

The revision says “Run K1 first and reuse its arms,” but includes only K1 arms 1–4 at both κ values. K1 can select arm 5, its combined schedule. If that happens, K2 can declare a move toward static compressed state while the actual K1 winner remains superior.

The corrected question must compare the winning eligible allocation before and after κ editing over the same full menu. The missing κ counterparts prevent a last-round correction that preserves every proposed arm, run and decision. Consequently K2’s `accept_if` is empty.

```gate
gate:
- id: "K1"
  verdict: REJECT
  class: strong
  pattern: "cannot-fail"
  parent: ""
  missing: ""
  searched: "Reused 2026-12-13 'time-varying precision schedule recurrent state KV cache hybrid linear attention decode length adaptive bits', 2026-12-12 'progressive KV cache quantization long reasoning hybrid linear attention Qwen3.5 PM-KVQ comparison 2026' and 2026-12-13 'site:arxiv.org recurrent state quantization Qwen3.5 time varying decode precision switch delayed rounding early late GGA PW long reasoning'. New live 2026-12-13 'after:2026-12-12 progressive KV quantization hybrid recurrent state precision decay editing Qwen3.5 mixed allocation reasoning' and 'PM-KVQ recurrent state joint allocation progressive precision decay Qwen3.5 GDN long decode'. Opened PM-KVQ v2 §§3–4 and official release. Reused previous StateTier, GGA+PW and HybridQuant readings. Checked parent frontier, E-0073, E-0078, C-0159 and E-0108 MATH, ZebraLogic and RULER paired tables."
  nearest: "arXiv:2505.18610v2 §§3.1–3.3, §4.1 and Appendix C, github:thu-nics/PM-KVQ README; arXiv:2612.07603 Table 1; arXiv:2610.39931 Tables 1 and 7. C-0159 parked, E-0078 exploratory feasibility done; C-0156 parked, E-0073 feasibility done; E-0082 feasibility done; E-0108 indexed running, available joint108_math7 table."
  shown: "PM-KVQ progressively lowers KV precision and allocates bits across blocks with positional calibration. E-0078 on 120 W4 PACE48 hard MATH items found progressive KV4→KV2 .433 versus static KV2 .325 at 97.8 MiB peak KV. E-0073 tested stop-position prediction. Neither tested the proposed running-state exchange. E-0108 verifies 73 long MATH items, KV3+FP32 .753 versus K3S5 .658, paired gap .096 [-.014,.205], KV2+FP32 .534."
  open: "Whether a reservation-derived FP32-to-GGA+PW exchange improves guarded long-generation accuracy over the strongest eligible static and progressive KV policies at a common measured peak."
  reason: "Earlier constant-hazard, action-equivalence, text-carrier and 6000-token objections are resolved for the adoption endpoint. Created by this revision and independently blocking: 'if arm 5 beats both arm 4 and arm 3 by ≥ +0.03 ... the joint schedule ships'. Accuracies .84/.70/.74/.75/.79 for arms 1–5 satisfy that rule and the contradictory KILL, selecting arm 5 despite arm 1 winning by .05. The throughput tie clause can also contradict KILL. Still open: a fixed global staircase does not necessarily implement PM-KVQ's eligible block allocation. Created by this revision: the stipulated 2% peak matching is unverified, ideal K3S5 and KV2+FP32 are 118.2 and 125.8 MB. Verified primary n=73, new200 absent from the available table. No precision rejection."
  contribution: "A win would establish that a hybrid server can use early unused KV reservation for exact running-state recurrence and later exchange that precision for KV occupancy. A valid loss would retire this particular exchange against the tested policies in the named regime."
  repair: "Use one mutually exclusive guarded selection rule over all five existing arms, include the eligible published PM-KVQ components in the progressive arm, and freeze the common measured reservation before deriving schedules. Limit the negative conclusion to the tested policies."
  accept_if: "Before scoring, freeze a common packed per-sequence reservation admitting all five primary arms at the 16K output regime, charging prompt KV, recent-token buffers, the PW queue, conversion workspace and unused reserved capacity. Use the same accounting at each separately specified RULER input length. Derive both schedules from the reservation. Implement arm 3 with PM-KVQ's eligible progressive, block-allocation and calibration components, using uniform final allocation only where the cap forces it. Count eligible A0 items and charge all existing arms and guardrails to the 64 GPU-hour cap before launch. Estimate paired accuracy with item-clustered uncertainty. A recipe may ship only if it satisfies every short-output and RULER guardrail. For each state-switch recipe compare it against every eligible non-switch incumbent, requiring a minimum paired advantage of .04 with a simultaneous 95% lower bound above zero for an accuracy win. Select the highest-accuracy qualifying recipe across all five arms. A combined-schedule advantage over arms 3 and 4 alone never authorizes shipment or establishes additivity. If there is no accuracy win, permit a throughput choice only among recipes demonstrated within .02 of the best eligible recipe and only for a strictly higher measured packed throughput. Otherwise retain the best eligible incumbent when neither switch recipe can attain .04 advantage by its upper confidence bound, and report all remaining cases as inconclusive. Retire only the tested switch policies after such a loss. Secondary survival and sham results never determine adoption or identify a carrier."
- id: "K2"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "Reused 2026-12-10 'Forget Faster, Think Shorter recurrent memory hybrid', 2026-12-13 'recurrent decay rescaling quantized state error bound Gated DeltaNet half-life quantization noise forgetting gate adjustment', 2026-12-12 'progressive KV cache quantization long reasoning hybrid linear attention Qwen3.5 PM-KVQ comparison 2026'. New live 2026-12-13 'after:2026-12-12 progressive KV quantization hybrid recurrent state precision decay editing Qwen3.5 mixed allocation reasoning' and 'PM-KVQ recurrent state joint allocation progressive precision decay Qwen3.5 GDN long decode'. Reused Forget Faster, HybridQuant and GGA+PW methods, checked PM-KVQ v2 and release, E-0078 and E-0108 paired tables."
  nearest: "arXiv:2611.40077 §§3–4 and Appendix B; arXiv:2611.38968 §4.2 Proposition 1 and §§7.1–7.2; arXiv:2608.27513 DAMP; arXiv:2505.18610v2 §§3–4. C-0157 parked, E-0074 feasibility done, E-0075 and E-0082 feasibility done, C-0159 parked, E-0078 exploratory feasibility done, E-0107 shelved, E-0108 indexed running with paired MATH table available."
  shown: "Forget Faster establishes generic shortening with fixed state precision. DAMP fits precision to persistence. HybridQuant's norm bound fails as a straightforward layer-ranking model. E-0108 on 73 long MATH items already has K3S5 .658 versus KV2+FP32 .534. None establishes that changing decay reverses the allocation optimum."
  open: "Whether making κ=2 available to every eligible allocation changes the guarded accuracy winner relative to κ=1 at the same measured runtime reservation."
  reason: "The old reference-NLL and relative-scale objections are resolved for adoption by demoting mechanism evidence. Equal-byte KV2 and progressive alternatives are now named. Created by this revision and independently blocking: 'K3S5+κ2 ... beats the best equal-byte κ2 arm by ≥ +0.04' permits identical +.10 gains from κ1 scores .66/.53/.60/.61 to κ2 scores .76/.63/.70/.71. WIN fires although the allocation winner never changes. The third-recipe gain rule can ship an inferior arm. Still open: the POC omits static KV3+FP32 and the κ1 counterpart of KV4+GGA+PW, with ideal 151.7/159.4 MB payloads outside the smaller K3S5 regime. Created by this revision: K1 arm 5 can win but is excluded from the κ crossing. Same-κ KL remains reference-sensitive and cannot identify error propagation. No precision rejection."
  contribution: "A verified reversal of the matched-memory optimum would establish recurrent decay as an allocation variable for hybrid serving. A valid loss would retire this multiplier as a reason to change the preferred allocation over the tested regime."
  repair: "Require a guarded allocation-rank reversal and paired codec-by-decay interaction over an identical feasible recipe menu at κ1 and κ2. Include the actual K1 incumbent and both κ counterparts for any decisive KV upgrade, at one measured reservation. Distinguish an unchanged optimum with generic shortening from a genuine reallocation. A recipe's own gain cannot authorize shipment while another eligible recipe remains superior."
  accept_if: ""
```

```searches
searches:
- {query: "after:2026-12-12 progressive KV quantization hybrid recurrent state precision decay editing Qwen3.5 mixed allocation reasoning", where: "web / arXiv, 2026-12-13", found: ["arXiv:2611.38968"], conclusion: "No additional verified matched-reservation state-switch or decay-induced allocation reversal result."}
- {query: "PM-KVQ recurrent state joint allocation progressive precision decay Qwen3.5 GDN long decode", where: "web / arXiv and official PM-KVQ GitHub release, 2026-12-13", found: ["arXiv:2505.18610v2", "arXiv:2611.38968"], conclusion: "PM-KVQ combines progressive precision, block allocation and positional calibration. No verified joint running-state exchange against that full comparator was found."}
refs: []
papers: []
```