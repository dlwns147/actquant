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

```repair
repair:
- {id: "K2", answers: ["uncharged packed throughput (A 5,000 vs B 6,200 tok/s would still fire WIN) -> WIN clause (3): A's packed tok/s >= 0.95 x best comparator at the same measured peak; outcome 'accuracy passes, throughput fails' ships the comparator", "fake-quant rate cannot establish serving eligibility -> Step 3 packed serving, >= 2,048 continuously admitted requests on RTX PRO 6000, plus Step 0b engine feasibility smoke; both arms < 6,000 = D3 feasibility result, not a K2 finding", "(own consistency) strongest cheaper adaptive recipe -> K3-LS20 added as comparator B2"], changed: "method: per-unit measured decode time t_u (E-0126 p3 ms/layer) added to the DP's units and used as a lookup filter on the one archive (no lambda, no re-search); post-hoc throughput gate rejected as weaker; late-switch comparator added; serving stage and engine feasibility check added", dropped: ""}
```

```searches
searches: []
refs: []
papers: []
```

I ran no new web search; the throughput clause and decode-time term rest on the project's own E-0126 measurements. Three things are unverified:
- Whether decode time is close to additive in per-layer kernel times for mixed plans. The Step 1 smoke checks that.
- Whether the packed engine supports eviction under a binding cap and the late switch. Step 0b checks that.
- What "@8K" means in p3h. Step 0 checks that.
