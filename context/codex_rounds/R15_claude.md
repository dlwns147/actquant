# Round 15 — Claude (sealed; written after reading LEDGER.md, before reading R15_codex.md): the generator question
## What the ledger already says
- Known: every knapsack-independent arm with a full 8-family verdict is a METRIC PICK. They are J- or J-family-optimized (s0le, rjsd, sgap, genome, cpf, nv8sel, jrsel, selm, ...).
  - The R14 oracle over five of them loses by 1.01 / 0.92 at 5.155 / 5.762.
  - The Nov 26 cross-fitted headroom check found the best non-knapsack arm below the knapsack at four budgets.
  - Opening the space with the genome / MAP-Elites search (Nov 26-28) found better J and LOST, so moving further along J goes the wrong way.
  - MAD (Nov 28-29) maximised part disagreement among TIED-J configs: no larger task differences.
- NOT known: whether the admissible space contains a knapsack-beating config OFF J's basin. No verdict has ever been run on configs drawn WITHOUT a metric (uniformly from the feasible set near the cap). Every verdict-scored pool so far was shaped by J or a J-family score, so 'no winner found' and 'no winner exists' are confounded.
## Proposal: a metric-free, extreme-value measurement of attainable headroom (decides generator vs. metric work)
- Observation: all scored pools are J-shaped; the knapsack (built without joint J) wins with worse J; every prose-fidelity reading ranks it below s0le.
- Gap: ledger row E2 (an admissible pool with winners?) has no metric-free sample. The record cannot tell whether the loss is a SEARCH-SPACE property or a J-BASIN property.
- Hypothesis (math): let U be the 8-family macro of a uniformly drawn feasible config near the cap (memory in [0.99 b, b]), with tail ~ GPD(xi, sigma) above a threshold.
  - The expected best of N draws is u + sigma (N^xi - 1)/xi (Pickands / GPD quantile). It is about u + sigma ln N if xi -> 0.
  - If the knapsack's macro lies within the attainable range for N = 10^3 to 10^4 (the size of a 50x200 search), the space CONTAINS winners. The losses then come from J steering away from them, and generator work must change the steering signal.
  - If the extrapolated best-of-10^4 stays below the knapsack, the admissible space as parameterised (stage-1 bit menus, per-layer KV groups) is the limit. Generator work must change the SPACE: finer granularity, or the joint menu stage 1 prunes.
  - Uniform sampling is knapsack-independent and benchmark-free (verdicts only judge), so both branches are admissible.
- Falsification / decision rule (registered before any verdict): N = 12 uniform feasible draws per target (5.155, 5.762), seed 0, sampled by rejection from the stage-2 product space's stage-1 sets AND from the unrestricted genome space (6 + 6), to separate the stage-1 restriction from J steering.
  - Prediction (mine): the random-draw mean is 2-4 points below s0le (random configs are much worse), but the GPD-extrapolated best-of-10^4 reaches the knapsack at 5.762 and NOT at 5.155.
  - The genome-space draws reach higher than the product-space draws.
  - Falsifier: the best-of-10^4 interval excludes the knapsack at both targets -> space-limited (my 5.762 prediction fails).
- Minimal PoC: 24 configs x (HELMET-200 + LongBench-16K) on A100, ~1.3 A100-h each, ~32 A100-h; plus J / TR for each draw (cheap) to place them relative to J's basin. Token / logit reading: per task, which tasks the best random draws win, compared with the knapsack's TREC / recall wins.
## Red team
- 12 draws per budget is thin for a GPD tail. The extrapolation will have a wide interval, and the decision may land in 'unresolved'.
- Uniform feasible draws may all be far worse (deep in the space), so the tail estimate leans on the shape parameter. A stratified draw (uniform in allocation, not genome) would be more efficient, but it adds a design choice.
- It is a measurement, not a method. Its value is that it decides which of two research programmes (steering signal vs. space) can beat the knapsack. That question has been open since Nov 26 and confounded every metric screen.
