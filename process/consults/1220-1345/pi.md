# PI position (written before reading answer.md)

(a) Causes, ranked
1. Wrong target, kept too long: every cost model priced per-write error; the measured loss is non-termination (caps; finished answers ~97 % right). Once E-0168/E-0169 showed that, we kept selecting plans by exit proxies (E-0169 A1, E-0172 selector, E-0174 pricing) instead of deriving a model of WHY widths change termination. Selection gives a plan, not a model. Our choice, reinforced by the kit (below).
2. The note of 12-20 04:02 (subtractive dither makes the per-head additive cost derivable) was never turned into a plan step: the idea cycles chose codec remedies (SR-q, B2) and exit pricing instead. Our choice.
3. Engineering churn: 2-4 relaunches per experiment for stage paths, OOM, cadence mismatch, engine interfaces; each experiment copies the engine tree and re-patches it.
4. User-driven side lines (dither speed G-100, rounding variants G-104, published rivals G-105, causal G-106) were each turned into experiments in parallel rather than folded into the model question.

(b) Kit-caused parts (to file if Codex agrees)
- Idea cycles must produce a "trial" with a single benchmark verdict; a derivation has no natural slot ("caps: derivations 0" in every plan this week); so cycles favour runnable remedies over models. Fix: a plan for a modelling goal must carry >= 1 derivation step with a held-out prediction check, or say why not.
- Plans are scored by "first_test of our method" order rules: a selection rule counts as "our method", so selectors pass as method progress. Fix: for a model goal, "method" must be a cost function with a prediction checked on held-out plans before any selection.
- Executor briefs copy whole engine trees per experiment (copy, never edit), so the same path/env bugs recur in every copy (E-0173 and E-0175 had the same two bugs). Fix: one shared, tested launcher per engine version; experiments pass arguments only.
- Every new user line becomes a new experiment and a replan; nothing caps parallel side lines against the main deliverable. Fix: a "main deliverable step running?" check before any side experiment.

(c) Next step
Derive the per-head cost under subtractive dither (noise variance s^2 4^-b / 12 per write, accumulated by the head's decay alpha: /(1-alpha^2), weighted by output sensitivity), check it predicts measured state error per head on captures (held-out heads), then DP at 6,998,368 B and test vs HX1017+quad on fresh items. Refuted if the predicted per-head error misses measured error (rank corr < 0.7) or the DP plan loses to HX1017+quad beyond noise. If E-0176 shows KV dominates caps, add the KV term first.
