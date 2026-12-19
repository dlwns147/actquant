I'm proposing one remedy, not two. The second remedy I could build would target C1, the width-response mispricing, and by my own numbers it cannot get past HX1017. It goes in as the control instead.

## R1: Price each head by its exit hazard on the plan's own free-running rollouts, then re-plan until the rollouts and the plan agree

**The wrong decision.** Eq. 8 prices each head-width along a fixed reference trajectory. The midpoint selector, whose histories are teacher-fixed, also tied DB7 and HX1017 at 869/1,024. Both choose DB7 (Eq. 8 cost 1.8681 vs 5.3846). The only statistic taken on each plan's own trajectory orders them the other way: missing exits 91.31 % (DB7) vs 88.09 % (HX1017). Free-running accuracy also orders them the other way, by +14.09 / +9.80 pp, and all of that difference is in caps.

Raw cases `algebra|1026` and `algebra|1083` show where the score is lost: DB7 writes the right answer and then never emits `</think>`. The fpt1 identity says the gap in correct finishes is a sum, over the states a plan actually visits, of the change in one-step transition probability times the value of continuing. So the price has to be taken where that plan's own rollouts go, at the exit decision.

**Objective.** P_k is the current plan, with b_h the width of head h from the menu {2,3,4,6,8}.
- **Rollouts.** R_k is a set of free-running rollouts of P_k on N = 256 DeepScaleR calibration prompts (E-0172's disjoint set, seed 172001), with a 16,384-token horizon on the real 128-token cache path.
- **Window.** For rollout r, W_r is the set of positions from the first `\boxed` inside the thinking text to the rollout's end (exit or cap). If there is no `\boxed`, W_r is empty.
- **Hazard.** q_t(P) = p_P(`</think>` | x_<t) is computed by forced replay of r's own tokens under plan P.
- **Price of a move** (head h to width b′, all other heads fixed):

  ΔΛ_h(b′) = (1/N) Σ_r Σ_{t∈W_r} [ q_t(P_k with h→b′) − q_t(P_k) ]

  ΔΛ is the change in expected cumulative exit hazard inside the missed-stop window. Inside W_r the value of an exit is about the finished-answer accuracy (97 %), which is nearly constant. So by fpt1, ΔΛ is proportional to the change in correct finishes, to first order.
- **Re-plan.** Choose P_{k+1} to maximize Σ_h ΔΛ_h(b′_h) over b′_h ∈ {b_h−1, b_h, b_h+1}, subject to the state ledger staying ≤ 6,998,368 B. This is a multiple-choice knapsack solved by dynamic program over bytes. A move is allowed only if its ΔΛ beats zero by 2 paired SEs across rollouts; that is the trust region, and it comes from the noise, not a tuned count.
- **Iterate.** Start from P_0 = DB7, which is benchmark-free; HX1017's lineage is excluded from S1 calibration. Run k = 0, 1 and stop early if no move passes.

**What changes, step by step.**
1. Sample P_k's own rollouts.
2. Mark each rollout's post-conclusion window.
3. Batch 16 single-head variants as rows of one forced replay, and read q_t for every move b_h±1 on all 768 heads.
4. Solve the byte-neutral exchange program.
5. Re-roll and repeat.

The incumbent's version of this: Eq. 8 sums squared gradient-weighted writeback residuals of every head-width along one reference trajectory, and does one global DP. It never sees the states the plan itself creates.

**Concrete case.**

| | Existing method (Eq. 8) | This rule |
|---|---|---|
| Pick between DB7 and HX1017 | DB7, cost 1.8681 vs 5.3846 | The plan with fewer missed exits on its own rollouts: HX1017, 88.09 vs 91.31 % |
| Agrees with free-running accuracy? | No | Yes, by +14.09 / +9.80 pp |

The per-head ΔΛ values do not exist yet. Step 3 measures them first and freezes them before any benchmark row.

**Why this is not a repeat.**
- **"Generated-history head prices"** (Not run) regressed per-head width contrasts on missing-exit fractions across pool plans. It was excluded for a forecast below HX1017, not refuted. This rule fits no regression across plans. It measures each move directly on the current plan's own rollouts, in the exit window, and re-plans.
- **E-0168 replay selection** (+1.40 pp) and **E-0165's retained-response price** (−31×10⁻⁶) priced teacher distance on non-own traces. That is the quantity C2 says is blind to the mechanism.
- **vsp1** found P(correct) too noisy to feed a DP. Here the target is a hazard summed over thousands of positions per rollout, not a 0/1 outcome.

**Prediction.** Scored on the E-0172 panel (441 MATH, 546 ZebraLogic, two seeds).

DB7 and HX1017 on this panel are derived by re-weighting E-0169's per-bin MATH accuracy to the new bin counts 118 / 109 / 167 / 47:
- DB7: (118·80.5 + 109·56.9 + 167·29.1 + 47·12.8) / 441 = **48.0**
- HX1017: (118·91.9 + 109·71.9 + 167·43.2 + 47·21.3) / 441 = **61.0**
- ZebraLogic: assumed unchanged from E-0169, about 68 / 78.

R1: **MATH 65 ± 4, ZebraLogic 81 ± 4**. This is a guess. It assumes R1 removes a further ~5 pp of caps beyond HX1017, which was only the best member of an 8-plan pool. For scale, quad dither removed 17.74 pp of caps by a different mechanism. Finished-answer accuracy should stay at or above 96 %.

That margin over HX1017 (+4 / +3) is about the trial's simultaneous half-width (4.22 / 3.53). Clearing the HX1017 bound is therefore uncertain, while clearing DB7 and G7 is likely.

**Before any verdict (frozen).** On the other 256 calibration prompts, P_final's empty-history missing-exit rate must fall below both DB7's and HX1017's E-0172 values.

**If C2 is wrong.** ΔΛ is noise, few moves pass the trust region, and the plan stays near DB7, at about 48–51 / 68–70.

**Control: the E-0167 first-power plan.** It is already built: 144 heads changed from DB7 at the same bytes, never scored. If the gain comes from mispriced width response (C1), not from the trajectory, this plan reaches it. Predicted 49–52 / 68–71 (derived: C1 shrinks the mispricing to about 1.6× but does not reverse it).

**Falsifiers.** Any one of these retires R1:
- the frozen calibration check fails;
- the simultaneous lower bound against DB7 is ≤ 0 on either task;
- the first-power control scores within 2 pp of R1;
- wrong finished answers rise by more than 3 pp, meaning R1 bought exits with premature answers.

**Nearest published methods.**
- **GGA+PW** decides per-head state widths by a DP over Eq. 8 on a reference trajectory. R1 prices on the plan's own rollouts and at the exit decision.
- **DAgger** (Ross et al., 2011) re-collects states visited by the learner's own policy to correct imitation. R1 uses the same on-policy loop, but to price storage widths, with no learning.

**Cost.**
- **Build:** a forced-replay fork harness with 16 head-variants per batch, reusing E-0169's chunked path and exit flag; about one day.
- **GPU time:**
  - per iteration: rollouts 0.35 GPU-h, plus forks of 1,536 moves × 32 rollouts × about 8K tokens ≈ 400M forced tokens ≈ 5.5 GPU-h;
  - two iterations: about 12 GPU-h;
  - calibration check: 0.7 GPU-h;
  - scoring R1 and the control: about 4 GPU-h;
  - total about 17 GPU-h, inside the roughly 34 GPU-h left after E-0172's 30 GPU-h.
- **Run time:** same codec and bytes. Only the width map changes, so tok/s matches DB7 (3,996).

```remedies
remedies:
- name: "Own-rollout exit-hazard head prices with fixed-point re-planning"
  cause: "C2: Eq. 8 and the midpoint selector price heads on teacher/reference histories (both choose or tie DB7: 1.8681 vs 5.3846; 869 vs 869/1024) while the loss is missed exits on the plan's own trajectory (DB7 caps 46.45 vs HX1017 31.67% MATH, finished accuracy flat 97.39/96.93; algebra|1026, |1083 write the answer and never stop); only own-history exits order the pair right (91.31 vs 88.09%)"
  objective: "Delta_Lambda_h(b') = (1/N) sum_r sum_{t in W_r} [q_t(P_k with head h at b') - q_t(P_k)], q_t = p(</think> | x_<t) by forced replay of plan P_k's own rollout r, W_r = positions from first in-think \\boxed to rollout end; maximize sum_h Delta_Lambda_h(b'_h), b'_h in {b_h-1,b_h,b_h+1} of menu {2,3,4,6,8}, s.t. state ledger <= 6,998,368 B; a move is admissible only if its paired 2-SE lower bound over rollouts > 0; iterate P_0 = DB7, k = 0,1"
  changed_choice: "1 roll out P_k free-running on 256 DeepScaleR calibration prompts (16,384 tokens, real 128-token path); 2 mark post-conclusion windows; 3 forced-replay each rollout with every single-head move b_h+-1 (16 variants per batch) and record exit hazard; 4 solve byte-neutral MCKP over admissible moves; 5 re-roll and repeat once; freeze plan and calibration forecast before any benchmark row"
  incumbent_choice: "GGA Eq. 8 DP: one global DP on squared gradient-weighted writeback residuals along one reference trajectory, blind to states the plan itself creates; picks DB7"
  example: "DB7 vs HX1017 at equal bytes: Eq. 8 -> DB7 (1.8681 < 5.3846); own-rollout exit criterion -> HX1017 (88.09 < 91.31% missing exits), matching free-running accuracy +14.09/+9.80 pp; per-head Delta_Lambda values are measured in step 3 and frozen before scoring"
  predicted: "E-0172 panel: R1 65 +- 4 MATH / 81 +- 4 ZebraLogic (guess: about 5 pp fewer caps than HX1017); DB7 48.0 / ~68 and HX1017 61.0 / ~78 (derived: E-0169 per-bin accuracies reweighted to bins 118/109/167/47); margin over HX1017 is about the 4.22/3.53 pp simultaneous half-width, so beating HX1017's bound is uncertain"
  rival_predicts: "if C2 is wrong, few moves pass the trust region and the plan stays near DB7: 48-51 / 68-70; existing method DB7 48.0 / ~68"
  falsifier: "P_final's empty-history missing-exit on the held-out 256 calibration prompts not below both DB7 and HX1017 (frozen, pre-verdict); or simultaneous lower bound vs DB7 <= 0 on either task; or the first-power control within 2 pp of R1; or finished-wrong share up > 3 pp"
  control: "E-0167 first-power-priced plan (already built, 144 heads changed vs DB7, same bytes, unscored): gives the gain if the cause is width-response mispricing (C1); predicted 49-52 / 68-71"
  nearest_method: "GGA+PW (arXiv 2610.39931): DP over per-head state widths on Eq. 8 along a reference trajectory — R1 prices on the plan's own rollouts at the exit decision; DAgger (Ross 2011): re-collects learner-visited states for imitation — R1 uses the on-policy loop to price storage widths, no learning"
  cost: "build ~1 day (fork harness on E-0169 chunked path); ~12 GPU-h for two iterations (0.35 rollouts + ~5.5 forks, ~400M forced tokens each) + 0.7 calibration check + ~4 scoring R1 and control = ~17 GPU-h within S1's 64 (34 left after E-0172); run time unchanged: same codec, <= 6,998,368 B, tok/s as DB7 (3,996)"
```
