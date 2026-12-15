## K1

**title**  
Trade KV refinement bytes for recurrent writes after a cap-triggered state switch

**root_question**  
At 96 MB per request, does trading individual recurrent writes against KV refinements improve 16K long-output accuracy by at least 3 percentage points over the best eligible recipe, including a single late switch from fp32 state to S20?

**contribution**  
The deployment decision is whether to build a shared allocator or use a simpler cap-triggered state switch. K3-LS20 makes that decision consequential because it can preserve early state precision and release KV capacity when the cap binds using one conversion. The cheapest contrast gives both arms that same conversion and tests whether per-write exchange adds enough accuracy to justify its cost.

**source_type**  
Bridge.

**source**  
E-0121 p1d measured K3-S20 at 78.1% and K3-fp32 at 71.4% on the 96 MB MATH development comparison. That makes native K3 with head-mixed state a required baseline. E-0110 found that late fp32-to-GGA+PW conversion with KV3 beat static GGA+PW by 4.8 points at 100 MB and 7.7 points at 150 MB. E-0111 retired a different switch on the PK ladder at 144.83 MB. Neither establishes K3-LS20 accuracy at 96 MB. E-0067 motivates testing individual write retention, while E-0131 requires showing that both actions are physically available at a real allocation event. GGA+PW supplies the fixed-age merge control. Downshift supplies the nested-KV reclaim control. [GGA+PW §4.3](https://arxiv.org/html/2610.39931v1) · [Downshift §§3.2–3.4](https://arxiv.org/html/2612.18060v1)

**first_pass**  
Repair of stage-2 K1. The decision remains whether per-write sharing earns adoption. K3-LS20 is now a mandatory comparator, and the challenger receives the same late conversion. SnapKV-D eviction is an explicit fallback in the executable policy and its accounting.

**thesis**  
D1 / G-31 b. Joint runtime KV and recurrent-state allocation on fixed-W4 Qwen3.5-4B.

**hypothesis**  
Use two interventions. The cheaper one, K3-LS20, starts with native K3 g128 and fp32 state, then switches once to S20 at the last boundary where conversion and the next allocation both fit. The challenger uses the same trigger, conversion, and S20 head map. After conversion, it can merge a bundle of pending pure writes to retain a KV refinement, or retain the writes and release that refinement. Both actions have to return usable bytes before the next allocation. Either arm invokes the same SnapKV-D fallback when its precision actions cannot cover the shortfall.

For a pending write \(u_i v_i^\top\), compute the merge residual \(Q(S+u_i v_i^\top)-(S+u_i v_i^\top)\) on shortlisted groups and project it through the next read. Rank KV choices using measured codec perturbations on separate non-verdict inputs. The directional prediction is that two requests at the same occupancy can prefer opposite exchanges because their live recurrent transitions have contracted different writes. A whole-state switch can capture the benefit of delaying compression, but it makes the same post-switch allocation decision for both requests. That makes it the stronger control and the cheaper recipe to ship when the exchange adds little.

**rival**  
Include native K3-LS20 and native K3-S20, the strongest eligible published or project recipe, and a control with the challenger’s KV codec, identical late switch, and separately adaptive state and KV policies under a frozen split. Include exact-state KV-only reclaim if it qualifies. Keep native K3-LS20 even if the nested prefix is nominally three bits, since the two quantizers may produce different values. A recipe supporting both short and long workloads remains eligible and is evaluated on both. Existing E-0110/E-0111 rows and available state and KV artifacts can be used without rerunning their original experiments. A cap-matched K3-LS20 row is missing. Price its integration, state conversion and execution separately from the cost of retrieving those results. Apply the same rule to published comparators. A missing local integration leaves eligibility unresolved until checked.

**estimand**  
The smallest paired MATH exact-answer accuracy difference between the locked shared allocator and any eligible comparator at the same measured 96 MB cap and serving cost, with a 16,384-token generation limit.

**poc**  
First run K3-LS20 and the challenger on 64 fresh non-verdict requests that reach the binding boundary. On a common packed path, verify the conversion’s transient peak, codec values before and after conversion, PW queue initialization, usable pages released, and the ability to continue through 16K. Tabulate the first eviction position, total and unique tokens evicted, compaction and conversion GPU time, and stall time for each arm. Require both exchange actions to be legal on real allocation events. The same eviction implementation and settings apply across arms, while realized evictions may differ.

Then use up to 200 disjoint synthetic reasoning items for a complete-generation headroom test against K3-LS20, the best static cell, and the same-codec frozen split. This slice can screen large effects, and the frozen action menu bounds only itself. Proceed to a locked contest if the action is feasible and the menu shows headroom against the cheaper recipes. Plan the confirmatory count against independent paired discordance and verify the fresh-item inventory before locking it. Report MATH and ZebraLogic separately, with the required long-input guardrails and packed continuous-admission check. No benchmark items enter calibration or policy selection.

**win_kill**  
**WIN** if the simultaneous paired lower bound exceeds +3 points against every eligible competitor, the actual peak fits the hard cap, end-to-end serving cost is matched, the packed path meets the serving requirement, and task guardrails pass. Select the shared allocator. **KILL** this per-write exchange at 96 MB if a valid comparison puts its upper bound below +3 against an eligible incumbent. Select the qualified recipe supported by the comparison. That can be K3-LS20, a static cell, a same-codec frozen split, or a stronger recipe that serves both lengths. Where the comparison establishes a practical tie, select the cheaper qualified recipe. An interval crossing +3 is inconclusive. An unresolved baseline, physical allocation failure, or shortfall in eligible items is a feasibility result.

The attack’s outcome illustrates the repaired decision. With 1,400 items, 82.5% for the challenger, 78.1% for K3-S20 and 82.0% for K3-LS20, assume 64 discordant pairs against K3-S20 and 141 against K3-LS20. The approximate simultaneous interval against static clears +3, while the interval against K3-LS20 is about −1.5 to +2.5 points. Even if cap, serving cost and guardrails all pass, the required accuracy comparison fails. Select K3-LS20 if it is the cheaper qualified recipe and the other arms offer no useful gain. If the same-codec frozen split or a recipe qualified at both lengths is cheaper and equally accurate, select that recipe instead.

**secondary**  
Measure what deferring state rounding buys independently of exchange by comparing K3-LS20 with K3-S20. Within the matched late-switch arms, report write ages and residuals, discarded refinements, evicted token positions, cap hits, and decision logits. The method contest can pass regardless of which mechanism explains the accuracy gain.

**arithmetic**  
With the supplied decimal-MB ledger, \((96-51.5)\,\text{MB}/6{,}656\) B is about 6,685 resident KV tokens beside fp32 state before transient costs. A nominal 20 MB S20 state leaves room for about 11.4K K3 tokens before conv state, workspace and other reservations. These are resident-token capacities, including any retained prompt tokens. The E-0111 median of 13.3K is a generation-length measurement on its A0 screen. It motivates counting eviction but does not give the eviction rate for either repaired arm.

Charge conversion scratch and any overlapping state copies against the same hard peak. Charge evictions, compaction, refill, merge scoring and stalls to the arm that incurs them. The existing S20 and late-switch components avoid rebuilding their underlying algorithms, but the exact 96 MB combination still needs a measured run. Budget the 64-request smoke and the subsequent headroom test separately, with a target of at most 4 GPU-hours for the headroom slice after smoke-measured rates are available. At 0.20 paired discordance, a simultaneous critical value of 2.4 gives approximate half-widths of 7.6 points at 200 and 2.9 points at 1,400. The latter is a planning count, not an established inventory. Neither the packed conversion peak nor qualifying throughput for K3-LS20 or the challenger was verified.

```repair
repair:
- id: "K1"
  answers:
  - "Omitted K3-LS20 -> required native-K3 comparator; challenger shares its cap-safe fp32-to-S20 conversion."
  - "Prior switch verdict used PK at another cap; batch 0145 used fixed outputs -> retain those results as evidence and measure the missing 96 MB K3 comparison."
  - "82.5 versus 82.0 can look like a win over static -> require a simultaneous lower bound above +3 against K3-LS20 and every other eligible comparator; the concrete example instead selects the cheaper qualified recipe."
  - "Implicit SnapKV-D eviction -> explicit shared fallback; charge conversion peak, physical reclamation, eviction and compaction time, and log token counts and positions per arm."
  changed: "The test isolates per-write exchange after a shared late switch, adds the native and same-codec controls, and accounts for transient memory and eviction on the packed path."
  dropped: ""
```

```searches
searches:
- query: "Live recurrent-state precision switching under memory pressure in Gated DeltaNet hybrids, through 2026-12-15"
  where: "arXiv and OpenReview via web search"
  hits: ["arXiv:2611.26153 GDNShift: Live Migration and Joint State Scheduling for Gated DeltaNet Inference", "arXiv:2612.07603 Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving"]
  open: "GDNShift recovers state across replicas. StateTier keeps the running state fp32 and compresses resting copies. Neither supplies a cap-matched native-K3 late-S20 row."
refs:
- {id: "arXiv:2611.26153", title: "GDNShift: Live Migration and Joint State Scheduling for Gated DeltaNet Inference", url: "https://arxiv.org/abs/2611.26153", checked: "2026-12-15"}
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.07603v2", checked: "2026-12-15"}
papers:
- {id: "arXiv:2611.26153", title: "GDNShift: Live Migration and Joint State Scheduling for Gated DeltaNet Inference", date: "2026-11", result: "Compact update logs reduced the mean exact handoff gap from 790.8 to 149.5 ms across 120 pure-GDN configurations", assumption: "Replicas have identical weights and can recover state at a token boundary", endpoint: "Cross-replica handoff gap and source release time", open: "In-place lossy conversion of active state under a hard per-request cap and its effect on long-output accuracy", contradicts: []}
```