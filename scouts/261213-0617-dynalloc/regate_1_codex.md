# Re-gate — revision 1

**K1 remains REJECT, moderate.** The revision substantially improves the comparator set. Its new early retirement rules can still eliminate a winning method, and its pooled WIN can select a policy that loses to the best available deployment choice.

**K2 is withdrawn as an independent candidate.** Its proposed feasibility measurement remains worthwhile. The evidence does not establish that directional switching is either a published duplicate or incapable of reaching its margin.

## K1 — What the repair resolves

| Earlier objection | Revision | Assessment |
|---|---|---|
| “Static KV2+FP32 cannot stand in for progressive KV+FP32.” | “B1: PM-KVQ over continuous fp32 state.” | Resolved at the level of the intended comparison. |
| “The proposed WIN can select .76 … while … a feasible static SR state scores .78.” | “B2: PM-KVQ over static SR8” and “D: static KV3 + SR8.” | Resolved in the final WIN, subject to implementing the specified recipes. |
| “The 8.55 KiB K3 estimate differs from the stated g128 codec's 6.5 KiB.” | “K4 = 8.5 KiB, K3 = 6.5 KiB and K2 = 4.5 KiB.” | Corrected payload arithmetic. Physical exposure remains unverified. |
| “A loss against B cannot retire partial-state schedules.” | “The loss is restricted to the tested whole-state policy.” | Resolved. |
| Claude's objection that the switch target must be fixed beforehand | “one switch to the stage-1-chosen target” | Still open. There is no deterministic selection rule or independent selection set. |
| Claude's objection that A cannot win by construction | “A kept only as an oracle comparator, B1 and D carry the contest.” | The revised contest is meaningful. The original structural objection was overstated because equal capacity does not guarantee equal correctness following a switch. |

The [official Qwen3.5-4B configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json) confirms 32 layers, a full-attention interval of four, four KV heads and a head dimension of 256. The model dimensions are therefore settled.

The PI's E-0110 note strengthens the empirical premise. Its +4.1-point result at 100 MB remains compatible with zero, while the 125 and 150 MB results have positive lower bounds. These are preliminary comparisons against static K3S5 on different runners. They establish neither superiority over SR8 nor superiority over continuous FP32 with progressive KV. The revised 75 MiB tier also lacks a corresponding E-0110 result.

## Decisive objections

### 1. The stage-one retirement rule can discard the winning method

**Created by this revision. Independently blocking.**

> “If D − KV3+fp32 on items above 8K is within ±0.02 or better, the switch question is retired. D is shipped.”

This tests the accuracy of a state codec under an uncapped reference comparison. The deployment decision concerns accuracy under a binding memory cap.

Consider 600 items at one tier. Suppose D and uncapped KV3+FP32 have identical long-item accuracy, but 36 correct D generations exceed D's physical capacity. S finishes those 36 correctly through subsequent progressive KV compression, with all other outcomes identical. Then S beats D by six points. B2 might recover those answers too, but its performance is precisely the unmeasured comparison that would decide between the two methods.

The proposed rule ships D before that comparison occurs. A tie on uncapped accuracy cannot establish equality of capped accuracy.

The second retirement condition has the same problem.

> “A reachable failure is an item longer than the switch step that the best static recipe fails … and KV3+fp32 uncapped solves.”

Uncapped FP32 correctness is not necessary for the switch to recover a failure. Quantization can change subsequent generation, including correcting a previously incorrect answer. Conversely, the best static recipe can differ from S before the switch.

A valid upper bound against a comparator \(C\), given a verified common-prefix condition through divergence, is

\[
U_C=\frac{1}{n}\sum_i
\mathbf 1\{\text{reaches divergence}\}
\mathbf 1\{C_i=0\}.
\]

When S and C differ from the beginning, the common-prefix restriction supplies no useful reduction. The proposed FP32-success filter cannot be added to this bound.

The thresholds of 24 and 48 also refer to a 600-item population, whereas the final estimand includes ZebraLogic and repeated budgets. The relevant ceiling must use the final estimator's weights.

**Decision reversed:** the revision can ship D or eliminate S when S would meet the registered practical margin.

### 2. The pooled maximum can reward a dominated deployment policy

**Created by this revision.**

> “S minus max(A, B1, B2, B3, D) has a paired 95% lower bound above 0 and a point estimate of at least +0.04.”

A is selected separately by task and budget. The progressive rivals are described as individual pooled recipes. A server knows its memory tier, so it can choose a different eligible progressive policy at each tier.

For example, suppose both tasks exhibit the following results.

| Policy | 75 MiB | 100 MiB | Pooled |
|---|---:|---:|---:|
| S | .77 | .77 | .77 |
| B1 | .79 | .65 | .72 |
| B2 | .65 | .79 | .72 |
| A | .71 | .71 | .71 |

Assume B3 and D are no better, with sufficiently precise paired differences. S wins by five pooled points against every individually pooled policy. Its worst cell deficit is two points, within the allowed three points.

Yet the existing tier-specific policy scores .79 at both budgets.

This also answers the earlier objection concerning A. The necessary comparator is the strongest admissible policy at the resolution at which the deployment decision is made.

**Decision reversed:** the proposed WIN adopts S when an existing tier-specific deployment policy is uniformly better.

### 3. The released allocator does not enforce the proposed physical budget

**Still open.**

My earlier objection was that the proposed progressive comparator omitted published operations. The revised clause says:

> “It uses the released allocator, with `fbit_choices` 4,3,2 and sink, window and initial tokens at 16 bits as a stated deviation.”

The [released allocation implementation](https://github.com/thu-nics/PM-KVQ/blob/main/pm_kvq/quantization/methods/pm_kvq/allocation/allocation.py) calculates its layer memory coefficient as

```text
choices_item * hidden_size * 2 * max_len / 8 / 1024 / 1024
```

That expression prices payload. It does not include the proposed g128 metadata, protected tokens, recurrent-state storage or conversion workspace. The implementation also indexes the sensitivity dictionary by each requested width. Passing `4,3,2` to the argument parser alone does not establish that a calibrated three-bit path exists.

At 16,384 total tokens the proposed g128 metadata alone costs 8 MiB. This is material at both revised budgets.

The [published PM-KVQ §3.1](https://arxiv.org/pdf/2505.18610) describes power-of-two precision reductions and an equivalent-right-shift implementation. A three-bit extension needs a defined conversion and its corresponding calibration. The published 4/2 path remains an available comparison within the existing B arms.

For KV3 with FP32 state, reserving the candidate's 2 MiB transient and approximately 3.16 MiB maximum BF16-window overhead gives the following conservative switch positions.

| Budget | Revised estimate | Conservative total-token estimate |
|---|---:|---:|
| 75 MiB | 4.2K | 3.44K |
| 100 MiB | 8.2K | 7.38K |
| 126 MiB | 12.3K | 11.47K |

These are projections using simultaneous worst-case reservations. Actual page occupancy and transient overlap determine the exact switch position.

**Decision reversed:** an incorrectly priced progressive policy can be disqualified or truncated prematurely, allowing S to win against an artificially weakened incumbent.

### 4. The declared static oracle requires unpriced generation runs

**Created by this revision.**

> “A: the best static cell per task and M, oracle-chosen over KV{4,3,2} × {fp32, S5, SR8}.”

Stage one generates only KV3+SR8. The earlier E-0108 grid contains FP32 and S5. The packet supplies no KV2+SR8 or KV4+SR8 generation results.

These cells cannot be reconstructed by changing the memory limit on a KV3 trajectory. They use different quantized values and can produce different answers.

The eight stage-two generation runs cover the four dynamic policies at two budgets. The proposed 126 MiB dynamic control is also outside that count. At the borrowed throughput, 600 MATH items × 16,384 tokens require at most about 0.78 GPU-hours of generation per full arm. The two missing static cells therefore add approximately 1.56 GPU-hours for MATH alone, plus ZebraLogic and overhead.

There is no evidence of a 64 GPU-hour violation. The defect is that the proposed strongest static comparator cannot be selected from the declared runs.

**Decision reversed:** an omitted static KV2+SR8 or KV4+SR8 cell can outperform S while the declared comparison reports a victory.

### Precision and value

The projected precision remains unverified. Stage one can estimate discordance between its own observed policies. It cannot measure the paired variance of S against B1 or B2 before those policies have generated their answers. Budget repetitions must be clustered by item.

The original value judgment remains **moderate**. [StateTier §3](https://arxiv.org/pdf/2612.07603), [LoReS Appendix G Table 20](https://arxiv.org/pdf/2611.01864), and [ReplaySSM §7.4](https://arxiv.org/pdf/2610.13778) establish credible competing recipes. None settles active-state switching on W4 Qwen3.5-4B at these caps. E-0110 increases the plausibility of the method without settling its deployment value.

A valid victory would justify implementing the whole-state transition. A valid loss would retire that specific transition against the tested continuous recipes at the tested tiers.

## K2 — Resolution of the value split

The revision explicitly withdraws independent K2 and retains the matched-prefix feasibility test as a possible follow-up. I accept that disposition.

The earlier **2.9-point ceiling is unsupported**. Multiplying an estimated 15% exposure by a 19-point difference from different codecs and length bins produces a projection. Even monotonic damage with compression exposure does not establish that the post-switch subgroup has conditional recoverable damage bounded by .19.

The corrected criterion is sound:

- Below 36 reachable matched-control failures among 600 items, the six-point sample margin is impossible.
- At or above 36, the margin remains possible. This establishes no expected recovery rate.
- A population-level retirement requires an appropriate upper confidence bound, as the revision now states.

The missing measurement remains missing. E-0110 supplies neither the projected-FP32 matched control nor those item-level failures. Its reported improvement over static K3S5 cannot substitute for them.

[Plane §3](https://arxiv.org/pdf/2612.02307) establishes projected-state invariance. It does not test progressive directional precision release against whole-state demotion under the same growing-KV constraint. Accordingly, the earlier incremental-duplicate judgment has no decisive published or internal result behind it. The author’s withdrawal is a reasonable sequencing decision. G-0165's failed update-direction score also does not settle this intervention.

The surviving K2 measurement is a feasibility check, with no independent claim requested. I therefore return one gate row for K1.

## Final disposition

The single objection that would independently block K1 even if all others were fixed is the invalid stage-one retirement rule. It can prevent the decisive comparison from ever being observed.

The last-repair `accept_if` remains empty. Correcting the stopping logic and applying the tier-specific comparator envelope would preserve the existing runs, but completing the declared static oracle requires additional generation runs missing from the packet.

```gate
gate:
- id: "K1"
  verdict: REJECT
  class: moderate
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-13. Reused round-one searches 1018 'GDN delayed state quantization active state switch', 1043 'mid-generation switching recurrent state', 1047 'dynamic recurrent state precision during decoding', 1048 'StateTier / SinkState / LeapQuant', 1045 'Gated DeltaNet mixed precision value orthogonal rotation', and the prior full-text readings of LoReS, ReplaySSM, StateTier, Plane and PM-KVQ. Reused internal HISTORY, claims, outcomes and graveyard matches and incorporated revision PI notes E-0109 and E-0110. New search restricted to the revised implementation: site:github.com/thu-nics/PM-KVQ fbit_choices 3 bit allocate_memory.py 4,2 hybrid Qwen. Opened the released allocator, its argument parser and the official Qwen3.5-4B configuration."
  nearest: "arXiv:2505.18610 §3.1 and github:thu-nics/PM-KVQ pm_kvq/quantization/methods/pm_kvq/allocation/allocation.py lines 10–14, 43; arXiv:2611.01864 Appendix G Table 20; arXiv:2610.13778 §7.4; arXiv:2612.07603 §3. E-0110 preliminary bounded PARK comparison, different runners; E-0109 PI observation; E-0108 running; E-0100 audited hold; E-0078 exploratory done."
  shown: "E-0110 gives late-switch gains over static K3S5 of .041/.060/.085 at 100/125/150 MB, with the 100 MB interval crossing zero and same-runner confirmation pending. E-0109 gives ZebraLogic deficits of .11/.12 for 5/6-bit GGA+PW. LoReS and ReplaySSM establish credible SR rivals on different populations. The released PM-KVQ allocator prices nominal KV payload and requires sensitivity entries for each width. The official 4B configuration confirms the revised 6.5 KiB g128 KV3 arithmetic."
  open: "Whether the whole-state switch beats the strongest feasible tier-specific static or continuous recipe, including protected progressive KV and stochastic-rounding state, at 75 and 100 MiB on the specified W4 4B long-output population."
  reason: "Created by this revision, independently blocking: retiring S when uncapped D ties FP32 can discard a six-point winner if D loses 36 of 600 otherwise-correct answers to the physical cap and S recovers them. The FP32-success filter is not a reachable-gain ceiling. Created by this revision: S=.77 at both tiers beats pooled B1=.72 and B2=.72 when their tier scores are .79/.65 and .65/.79, yet loses to the tier-specific .79 incumbent. Still open: released PM-KVQ payload allocation omits physical overhead and the three-bit extension lacks demonstrated calibration. Created by this revision: A requires KV2+SR8 and KV4+SR8 generation rows absent from the declared runs. No precision or resource-cap failure is inferred. The original missing SR8 and continuous-FP32 comparator objections are addressed in principle. K2 is voluntarily withdrawn, with its matched-prefix reachable-failure check retained and no duplicate or 2.9-point impossibility established."
  contribution: "A matched-cap victory over the strongest tier-specific continuous-state and static alternatives would justify implementing a whole-state precision transition during hybrid reasoning generation. A valid loss would retire that transition at the tested caps."
  repair: "Remove retirement based on uncapped SR8 parity and FP32-success filtering. Use a valid weighted upper bound or conduct the full contest. Freeze the switch target independently of verdict outcomes. Evaluate the strongest eligible policy envelope at the deployment decision's budget resolution. Price the released PM-KVQ allocator with actual storage and verified precision transitions. Complete and charge the two missing static SR8 cells and the declared control before claiming superiority over the static oracle."
  accept_if: ""
```

```searches
searches:
- date: "2026-12-13"
  query: "site:github.com/thu-nics/PM-KVQ fbit_choices 3 bit allocate_memory.py 4,2 hybrid Qwen"
  where: "Official PM-KVQ repository, scripts/allocate_memory.py and pm_kvq/quantization/methods/pm_kvq/allocation/allocation.py"
  found: ["arXiv:2505.18610", "github:thu-nics/PM-KVQ"]
  conclusion: "The allocator prices nominal payload in MiB and looks up sensitivities by requested width. A three-bit argument alone does not establish calibrated support or physical budget compliance."
- date: "2026-12-13"
  query: "Qwen/Qwen3.5-4B config.json full_attention_interval head_dim num_key_value_heads num_hidden_layers"
  where: "Official Hugging Face model configuration"
  found: ["hf:Qwen/Qwen3.5-4B/config.json"]
  conclusion: "Confirmed 32 layers, full attention every fourth layer, four KV heads and head dimension 256. The proposed g128 KV3 payload plus metadata is 6.5 KiB per token."
refs:
- id: "github:thu-nics/PM-KVQ/allocation"
  url: "https://github.com/thu-nics/PM-KVQ/blob/main/pm_kvq/quantization/methods/pm_kvq/allocation/allocation.py"
  checked: "2026-12-13"
  passage: "allocate_memory_budget, lines 10–14 and 43. Per-width sensitivity lookup and nominal payload memory constraint."
- id: "hf:Qwen/Qwen3.5-4B/config.json"
  url: "https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json"
  checked: "2026-12-13"
  passage: "text_config full_attention_interval, head_dim, num_hidden_layers and num_key_value_heads."
papers: []
```