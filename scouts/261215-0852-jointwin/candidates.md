# Candidates (batch 261215-0852-jointwin; order random; source hidden; after the pre-gate attack and its repair)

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

## K2

- **title:** Length-integrated pricing for the one-search joint KV x state DP, with a serving-throughput constraint: charge each plan the eviction its bytes force over the output-length distribution, and pick only among plans that serve as fast as the incumbent.
- **root_question:** At caps of 96–128 MB on long-output hybrids, would a one-search joint KV × state DP beat the best static or late-switch recipe by at least 3 pt at equal measured memory and no slower packed serving, if each plan were charged the expected eviction cost over the output-length distribution?
- **contribution:** If the DP wins, it is a joint KV × recurrent-state allocator for long-output hybrids that prices plans over the output lengths they will serve. It would beat static cells at small caps while serving at least as fast. Two practices would change:
  - D1 ships it.
  - Hybrid quantization papers that price plans at one length (HybridQuant prices at 512 tokens) change their accounting.

  If it loses, joint widths are retired at caps where outputs outrun the cap, and D1 ships per-cap static or late-switch cells.
- **source_type:** bridge (our observation × a paper's account)
- **source:** Unchanged from the judged candidate, plus one source:
  - (1) E-0128 p3h: DP pick vs best static cell is −2.5 at 96, −1.4 at 128, +0.3 at 160 and +3.3 at 192 MB.
  - (2) E-0128 p3b: fast128 lacks cap compaction.
  - (3) E-0111 screen: median output 13.3K, so most items outrun the length a plan can hold at the cap, L_M.
  - (4) arXiv:2611.38968 §4.4: prices a plan at a single length.
  - (5) New: E-0126 p3 and p7 measured per-codec kernel ms/layer (base 2.36, auto_be 2.07) and plan-level serving rates (K2S5 5,254 vs JK128L16 3,672 tok/s). These show that mixed-width plans serve slower. Removing (5) removes the throughput term and the constraint, and the objection would stand again.
- **first_pass:** From stage-1 entry 1, via stage 2. This repair answers the pre-gate attack (uncharged packed throughput) and adds the late-switch comparator, K3-LS20, that I raised against K1.
- **thesis:** D1 (G-31 b) one-search DP, together with D3 serving eligibility.
- **hypothesis:**
  - **Objective term (unchanged):** E_evict(p) = Σ_L P(L)·e(max(0, L − L_M(p)), keep = (M − s(p))/b(p)), added to the measured additive unit costs.
    - b(p) and s(p) are the plan's KV bytes per token and its state bytes.
    - L_M(p) = (M − s(p))/b(p) is the length at which the plan must start evicting.
    - P(L) is the A0 output-length distribution on non-verdict MATH-train items.
    - e(·) is the strided-JSD curve of SnapKV-D eviction at K3, as a function of evicted tokens and keep budget.
  - **New: decode time as a measured cost.** Per-step decode time is close to a sum of per-layer kernel times for each layer's codec (E-0126 p3 ms/layer). The DP's units carry t_u from those measurements. The archive lookup at cap M takes the best plan whose predicted time T(p) = Σ t_u is at most the incumbent's measured step time. This is a lookup filter on the one Pareto archive: no lambda, no re-search per cap.
  - **Mechanism and prediction:**
    - At 96 and 128 MB, eviction pricing moves bytes toward fewer bytes per token (uniform 3-bit KV, cheaper state heads).
    - Uniform widths are also the fast plans (K2S5 is 43% faster than JK128L16), so the eviction term and the speed constraint push the same way.
    - So the filter should seldom bind, and the pick should beat the best static or late-switch recipe by ≥3 pt at no lower serving rate.
    - At 192 MB the pick is unchanged.
  - **Rejected alternative intervention:** check throughput only after the pick (a post-hoc gate). It is weaker: it can reject the pick and leave no eligible joint plan, and only a re-search would repair that, which the directives forbid. The in-lookup filter always returns the best feasible archive plan.
- **rival:** The strongest eligible recipes at matched measured peak memory and packed serving rate are:
  - B1: the best static cell per cap (K3-S30 or K3-S20 at 96 MB; K3-fp32 or PK432-S20 at 128 MB), with the same SnapKV-D fallback.
  - B2: K3-LS20, with the state in fp32 until the cap binds and then switched to S20. It needs no search, and E-0110 found late switching beats static compression by +4.4 to +7.7 pt at KV3 and equal memory.
  - C: the existing DP at a design length equal to the cap's 75th-percentile output length.

  The account behind them is HybridQuant's static split per memory type, plus our p3h tie read as noise. It predicts A ties max(B1, B2) within 1 SE.

  Counterexample (the attack's own case): A beats B1 by 4 pt at both caps, clears the confidence bound and beats C by 1 pt. But A serves at 5,000 tok/s and B1 at 6,200. Under the repaired WIN, the throughput clause (A ≥ 0.95 × best comparator's packed tok/s) fails, so the outcome selects B1. A second case: A beats B1 by 4 pt but B2 is within 1 pt of A. The clause "A − max(B1, B2) ≥ 3" fails, so B2 is selected as cheaper. Both counterexamples are excluded.
- **estimand:** The paired MATH-dev accuracy difference A − max(B1, B2), pooled over 96 and 128 MB at equal ledger peak. The ratio of packed serving rates, A / max(B1, B2), is a gating quantity reported beside it.
- **poc:**
  - **Step 0 (CPU, 0 GPU-h):** split the existing p3h and p3e rows by whether each item's output exceeds the pick's L_M. Proceed only if the deficit is at least twice as large above L_M. Resolve what "@8K" means in p3h and whether the same eviction fallback was used.
  - **Step 0b, missing feasibility fact:** can the packed engine (engine98u / E-0126 line) run cap-binding SnapKV-D compaction and the late switch? Cheapest check: a 1-item smoke at 96 MB on gs15 GPU 7. If not, the throughput contest is a D3 feasibility result. Accuracy then runs alone and is labelled "accuracy only; serving not established".
  - **Step 1 (about 2 GPU-h):** measure the e(·) curve (30 non-benchmark traces, 6 keep budgets × {fp32, S20}) and the t_u table, reused from E-0126 p3 ms/layer plus a smoke check on 4 plans (predicted vs measured step time within 10%). Then run the DP and look up 96 and 128 MB under the time filter.
  - **Step 2 (about 8–10 GPU-h, fake quant):** accuracy for A, B1, B2 and C, on 120 dev items × 3 seeds × 2 caps.
  - **Step 3 (about 6 GPU-h, RTX PRO 6000):** only if A clears the accuracy WIN. Measure packed serving for A and the best comparator at each cap under continuous admission, at least 2,048 requests (the D3 rule), with measured peak.
- **win_kill:**
  - **WIN** requires all of:
    1. A − max(B1, B2), pooled, ≥ +3.0 with lower 95% bound > 0, and no cap below −1 SE.
    2. A − C > 0.
    3. A's packed tok/s ≥ 0.95 × the best comparator's at the same measured peak.

    After WIN, the length-integrated, speed-filtered DP becomes D1's method and enters the locked Suite-v1 contest against KIVI g128, GGA+PW and PM-KVQ.
  - **Outcome table:**
    - Accuracy passes and throughput fails: the best comparator ships, and A remains a research lead.
    - A − C ≈ A − max(B) > 0: the design-length DP (C) ships, as the simpler recipe.
    - B2 is within 1 pt of A: B2 ships, as cheaper.
  - **KILL:** upper 95% bound of A − max(B1, B2) below +3. This retires joint per-unit widths at eviction-bound caps for this model and workload. D1 ships B1 or B2, whichever is more accurate, with ties going to the faster one.
  - **Inconclusive:** an interval spanning 0 to +3. Next step: 240 fresh dev items (about 12 GPU-h).
  - **Feasibility:** if both arms fall below 6,000 tok/s, that is a D3 feasibility result, not a K2 finding.
- **secondary:** Bytes the pick moves from precision to bytes per token; evicted tokens per item in each arm; cap-hit transitions; how much e(·) differs between fp32 and S20 state (E-0120 predicts under 10%); predicted vs measured step time.
- **arithmetic:**
  - Step 0: 0 GPU-h.
  - Step 1: about 2 GPU-h.
  - Step 2: 4 arms × 2 caps × 360 rows ≈ 8–10 GPU-h, at about 2,000 tok/s and 10K tokens per row on the fast path.
  - Step 3: 2 arms × 2 caps × 2,048 requests × about 10K tokens at about 4,000–6,000 tok/s ≈ 4–6 GPU-h.
  - Total about 20 GPU-h, under 64.
  - Accuracy precision: paired SE about 2.0–2.5 per cap (p3h and E-0121 p1d, same design), about 1.6 pooled. A +3 effect is about 1.9 SE, so this sample size can only KILL if the observed difference is at or below about −0.2.
  - Throughput: a run of 2,048 requests has a window-to-window SD of a few percent (E-0126 p4 steady intervals 5.9–6.6K), enough to resolve the 5% margin.
  - Borrowed: per-cap SE from p3h and E-0121 p1d; serving rates from E-0126 p4 and p7 (different plans, so used for sizing only).
