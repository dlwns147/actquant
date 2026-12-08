# Preregistration — E-TBD: Fresh-item inventory, historical replay audit and joint §7 operating characteristic

- Type: diagnostic
- Target claims: C-0014; competing hypotheses C-0022 (item-limited), C-0023 (variance-limited); informs C-0011
- Question (one sentence): How many eligible fresh verdict items exist per task, and how large a margin over the stronger baseline at both target budgets would the full §7 rule detect with 80% joint power against both knapsack and grid, given the observed paired variance and dependence?

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0022 item-limited | ≥1 required task has 0 eligible fresh clusters | every required task has ≥1 verified eligible cluster and 0 unresolved items |
| C-0023 variance-limited | with full coverage, δ80 > 1.3 (or censored > 3.0) for the median variance-source arm, or P(≥1 false loss \| pick ties stronger baseline) > 0.25 | δ80 ≤ 1.0 for every source arm and false-loss ≤ 0.10 |
| Adequate (negation of both) | full coverage, δ80 ≤ 1.0 for every source arm, false-loss ≤ 0.10 | either hypothesis above holds |

Reference values (planning only, not feasibility bounds): 1.0 ≈ oracle shortfall of the independent pool (C-0003); 1.3 ≈ the largest knapsack − s0le macro gap (C-0001).

## Design
- **Manipulated variable:** none (audit). The simulated margin δ ∈ {0, 0.25, …, 3.0} macro points over the stronger baseline at T = {5.155, 5.762}, and 0 elsewhere.
- **Scenario (one simulated pick mean per budget):**
  - gap_b = paired macro mean of (knapsack − grid) on historical items at budget b.
  - μ_P(b) = max(μ_K(b), μ_G(b)) + δ·1[b∈T].
  - Planted contrast means: m_K(b) = max(0, −gap_b) + δ·1[b∈T] and m_G(b) = max(0, gap_b) + δ·1[b∈T].
  - δ80 is defined along this scenario.
  - Sensitivity: the same calculation with gap_b at each end of its paired 95% CI.
- **Controlled:**
  - fixed 8-family macro weights;
  - task-prompt cluster resampling, carrying all budgets and both contrasts together;
  - TREC coarse and fine items that share a query form ONE cluster;
  - A100 contrasts only.
- **Decision event per replicate (§7):** PASS = (all 4 target contrasts {K, G} × T have one-sided lower bounds > 0 at simultaneous 95%, Bonferroni α = 0.05/4 each) AND (no significant loss among the 16 non-target contrasts).
  - Loss test: one-sided at α = 0.05, Holm-adjusted across the 16 (primary).
  - Unadjusted per-test α = 0.05 is reported as a secondary.
  - SEs are linearized and cluster-robust.
- **Strongest simple baseline:** independence-assumption normal power using the C-0001 SEs.
- **Data:**
  - stored item-level outputs of the intact arms (knapsack, grid, s0le, rjsd, sgap, genome, cpf) at the 10 budgets;
  - HELMET and LongBench(-E) source files;
  - calibration sets (RULER, LBE);
  - HELMET-50 and R17 manifests;
  - logit passes.

  Fresh answers stay sealed.
- **Variance-source arms:** the independent arms whose contrasts with BOTH knapsack and grid are complete (same items, all 10 budgets, every required task) and not disqualified by S1. HELMET-50-only arms are reported descriptively (per-item SD), not used as sources.
- **Seeds:** 3 (s = 1, 2, 3). One `numpy.random.Generator` per seed, created once and advanced across all replicates, δ values and scenarios. R = 2000 replicates per (scenario, arm, seed, δ).
- **Known-answer / sanity tests (must pass before any outcome is read):**
  1. 20 seeded used items are all flagged as used. A previously exposed item re-inserted under a different split ID adds 0 fresh items.
  2. Replay reproduces the recorded task scores exactly and C-0001's four intervals within ±0.05.
  3. Comparing an arm with itself gives 0 difference on every resample.
  4. Recentring check: at δ = 0, the mean of the simulated contrast estimates is within 3 Monte-Carlo SE of the planted m, AND the across-replicate SD is within 10% of the analytic cluster SE. This shows sampling variation is retained.
  5. Planted synthetic arm: knapsack outputs with randomly chosen wrong items flipped to correct, giving +1.0 macro. The simulated PASS probability must lie within ±0.05 of the analytic MVN probability of the SAME decision event, under the same covariance Σ and the same Bonferroni/Holm rule, at every δ grid point.
  6. The 3 seeds give the identical outcome class.

## Metrics
- **Primary:**
  - per task: eligible / exposed / unresolved fresh-cluster counts;
  - δ80 per (scenario, source arm), linearly interpolated between grid points. If power < 0.8 at every δ ≤ 3.0, report "δ80 > 3.0 (censored)" together with the power at 3.0;
  - P(≥1 significant non-target loss) when δ = 0 (the pick ties the stronger baseline), counted per replicate.
- **Secondary:**
  - per-task paired SD per source arm vs knapsack and vs grid;
  - the correlation matrix across budgets and contrasts implied by Σ;
  - the full power curves;
  - unadjusted-loss-rule results.
  - **Replay audit (S1), per task × budget on historical discordant rows:** generated-token counts, output-type counts (placeholder, repeat, empty, bare "unanswerable", valid-but-wrong label, other), the number of rows with gold-span log-probs available vs missing, and the paired gold-span log-prob difference where available. Plus a list of disqualified contrasts with the reason (prompt-hash or scoring-convention mismatch).

## Decision rule (outcome → next action)
Outcomes are checked in this order and are mutually exclusive.

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| **I: inconclusive.** Any of: unresolved-provenance items in a required task; grid outputs missing at any budget; no complete variance-source arm; a known-answer test failing | Joint covariance or exposure cannot be determined | C-0014 stays open, with the missing inputs named. C-0022/C-0023 unchanged | S1: the smallest check that recovers the named input |
| **B: item-limited.** ≥1 required task has 0 eligible fresh clusters | The fresh §7 verdict cannot be formed as specified | C-0022 → supported (audited E). C-0014 answered as a coverage deficit | S2. PI checkpoint (blocking) only if a §7 or verdict-design change is proposed |
| **C: variance-limited.** Full coverage, and δ80 > 1.3 or censored for the median source arm, or false-loss > 0.25 | The verdict is resolvable only for large margins | C-0023 → supported (audited E). C-0022 → refuted. C-0014 answered with δ80 and false-loss values | S2. PI checkpoint only if a gate change is proposed |
| **A: adequate.** Full coverage, δ80 ≤ 1.0 for every source arm and false-loss ≤ 0.10 | A §7 trial is interpretable at effects of planning interest | C-0022 and C-0023 → refuted (audited E). C-0014 answered. C-0011 stays open | S2/S3 with a quantified verdict |
| **D: sensitivity-dependent.** Anything else (δ80 between 1.0 and 1.3, or the class changes across source arms or gap endpoints) | Precision depends on the future pick's variance or on the baseline gap | C-0014 open, with the δ80 range by source and scenario. C-0022 → refuted if coverage is full | S1: the smallest check that narrows the range |

## Budget
- Max GPU-hours: 0. CPU ≤ 4 h on `cpu-max10` / `nogpu`; never on the login node.
- Max wall-clock: 1 day.

## Pseudocode
```
TASKS = all HELMET-200 tasks + 8 LongBench-16K tasks; T = {5.155, 5.762}; NT = budgets \ T
# S0 inventory
for t in TASKS:
    elig[t], exposed[t], unresolved[t] = inventory(t)  # normalized query + source-text hash; all splits incl. LongBench-E,
                                                       # verdict/HELMET-50/R17/logit/calibration manifests; 16K fit; json_kv regenerability
run_known_answer_1()
# S1 replay audit (per task x budget)
for arm in INTACT_ARMS: for b in BUDGETS:
    ok[arm,b] = prompt_hashes_match(arm,b) and scoring_convention_match(arm,b) \
                and rescore(archived_generations(arm,b)) == recorded(arm,b)
for (X,C) in [(x,c) for x in INDEP for c in (K,G)] + [(K,G)]:
    for b in BUDGETS: for t in TASKS:
        rows = discordant(X,C,b,t)
        report(t, b, X, C, token_counts(rows), output_types(rows),
               goldspan_available(rows), paired_goldspan_diff(rows))
disq = {(X,C,b) for X,C,b if not (ok[X,b] and ok[C,b])}
run_known_answer_2_3()
# Outcome I checks (never index a disqualified or missing contrast)
missing = [t for t in REQUIRED if unresolved[t] > 0]
missing += [b for b in BUDGETS if not grid_outputs_present(b)]
SOURCES = [X for X in INDEP if all((X,C,b) not in disq and complete(X,C,b) for C in (K,G) for b in BUDGETS)]
if not SOURCES: missing.append("no complete variance-source arm vs both comparators")
if missing or known_answer_failed: return OUTCOME("I", missing)
if any(elig[t] == 0 for t in REQUIRED): return OUTCOME("B", zero_tasks)
# baseline gap and residuals: recentre ONCE on historical data, BEFORE any resampling
gap, gap_lo, gap_hi = paired_macro_mean_ci(K - G)          # per budget
for X in SOURCES: for C in (K,G): for b in BUDGETS: for t in TASKS:
    d = cluster_diffs(X, C, b, t)                           # shared TREC queries = one cluster
    e[X,C,b,t] = d - d.mean()
def planted(delta, g):
    return {(C,b): (max(0,-g[b]) if C==K else max(0,g[b])) + (delta if b in T else 0)
            for C in (K,G) for b in BUDGETS}
for g in (gap, gap_lo, gap_hi):
  for X in SOURCES:
    for s in (1,2,3):
      rng = np.random.default_rng(s)                        # one stream per seed, advanced throughout
      for delta in DELTAS:                                  # 0, 0.25, ..., 3.0
        m = planted(delta, g); n_pass = n_floss = 0
        for r in range(R):
          idx = {t: rng.integers(0, n_clusters[t], size=elig[t]) for t in TASKS}
          est, se = {}, {}
          for C in (K,G): for b in BUDGETS:
            vals = {t: m[C,b] + e[X,C,b,t][idx[t]] for t in TASKS}   # no recentring after resampling
            est[C,b] = macro(vals); se[C,b] = cluster_robust_se(vals)
          tgt_ok = all(est[C,b] - z(1-0.05/4)*se[C,b] > 0 for C in (K,G) for b in T)
          loss = holm(p_one_sided_loss(est, se, [(C,b) for C in (K,G) for b in NT]), 0.05)
          n_pass += tgt_ok and not any(loss); n_floss += any(loss)
        power[g,X,s,delta] = n_pass/R; floss[g,X,s,delta] = n_floss/R
        Sigma = cluster_cov(e[X], elig)                     # same dependence assumptions
        analytic[g,X,delta] = mvn_prob_pass(mean=m, cov=Sigma, rule=same_rule)
      delta80[g,X,s] = first_crossing(power[g,X,s,:], 0.8) or "censored > 3.0"
run_known_answer_4_5_6()   # recentring check; planted arm vs analytic within 0.05; seed agreement
classify A / C / D on (delta80, floss[delta=0]) per the decision rule
```
