# Stage S1 diagnosis for thread T08: do per-module precision thresholds cause the benchmark damage? (claim C-0040)

## Summary

C-0040 says benchmark damage from compression behaves like a hinge: it stays flat until the precision of one of a few specific modules drops below a threshold, then rises steeply. It also says the configurations chosen by J (the token-averaged JSD to FP16 used by our original search) cross those thresholds while the knapsack does not. I propose three experiments, ranked by information per GPU-hour.

- **P1 (zero GPU, first).** Check whether the archive and the eight verdict-scored independent arms vary module precision enough for a threshold to be visible at all.
- **P2 (main test, about 30–40 L40S GPU-hours).** Sweep one module group at a time around a reference that has nothing to do with the knapsack, and measure damage on freshly generated, benchmark-free decision tasks. A hinge model and a linear model predict different curve shapes here.
- **P3 (zero GPU, rejection only).** Ask whether module-floor features from P2 explain per-task verdict differences among the existing independent arms, with one budget held out at a time.

I am moderately confident this is the right order. C-0040 has no evidence yet and rests on reasoning only. It also has two scope problems, described next, that must be fixed before anything is preregistered.

## Two scope problems with C-0040 as written

1. **Damage as a sum of per-module hinges is an additive decomposition.** CHARTER §3 excludes additivity and decomposition analyses of the loss. The graveyard also already contains G-0023, the "H3 additive single-module price", which raised pair agreement by 0.14 on Qwen3 and lowered it by 0.13 on Llama. The falsifier "a piecewise model with at most three module thresholds beats the linear model" therefore needs restating. [INFER]
   - **Restated, testable form:** for a single module group, with every other module fixed, the damage-versus-bits curve has a knee. That means the slope below some bit level is much larger than the slope above it.
   - **Why this differs from G-0023:** G-0023 predicted a constant per-module price that adds up across modules. The hinge account predicts a near-zero price above the knee. P2 measures exactly that difference, so this is not a re-proposal of G-0023 (it meets G-0023's `revive_if`). [INFER]
2. **"Thresholds that the knapsack respects" requires reading the knapsack's allocation.** The charter forbids using the knapsack's allocations "in any way". The falsifier does not need it: "J-selected arms satisfy every fitted threshold" can be checked on the J arms alone. I therefore drop the knapsack half of the claim from every fit and every check below. Whether a single read-only lookup after the thresholds are locked would count as an allowed "diagnostic on intact configurations" is a question for the PI, listed at the end. [INFER]

**Nearest previous attempts:**
- G-0023 (additive single-module price);
- the "structural" metric readings in `context/LEDGER.md` §A;
- R11, the crossed weight × KV-cache skeleton search, which found log-additive weight/KV structure and recorded no task verdict.

None of them measured single-module dose-response curves on decision outputs. [OBS:context/LEDGER.md]

---

## P1 — Is there enough spread in module precision to show a threshold? (0 GPU-h, CPU job)

- **Target:** a precondition for C-0040's second prediction. If the J arms never go below some bit level in any module group, no threshold can separate them from anything else.
- **What is measured:**
  - **Pools:** the 10,520-config archive (`iter_200.stats`) and the `archs.csv` of the eight verdict-scored independent arms (s0le, rjsd, sgap, genome, cpf, nvbed, dopt, prbf) at all 10 budgets.
  - **Module groups (24):** {q, k, v, o, gate, up, down weight bits; K cache bits; V cache bits; ThinK pruning ratio}, crossed with layer tercile (first, middle, last third of layers). Some combinations are merged, giving 24 groups.
  - **Per group and pool:** the distribution of the minimum precision within the group, and the share of configs at 2, 3 and 4 bits.
  - **Per group:** whether the eight independent arms at 5.155 and 5.762 GiB span at least two bit levels.
  - **No J values are used.** J only defines the archive, not any quantity measured here.
- **Predictions:**

| Outcome | Hinge account | Smooth (linear) account |
|---|---|---|
| Independent arms at the targets go down to 2–3 bits in some groups | Needed for the hinge to explain the archived losses | No specific prediction |
| Every group in every independent arm stays at 4 bits or more at the targets | The hinge cannot explain the 5.155 / 5.762 deficits unless thresholds sit at 4 bits or above | Consistent |

Only one branch of this table discriminates. The experiment stays in because it costs nothing and can make P2 unnecessary.

- **Sanity check:** the bytes recomputed from `archs.csv` must match each arm's reported memory to within 0.5 %. This shares code with C-0037 (memory miscounting) in another thread, so it is reused, not duplicated.
- **Cost:** 0 GPU-h, one CPU job.
- **Ledger effect:**
  - No spread below 4 bits in any group: C-0040 is restated as "thresholds at 4 bits or above" or moved to the parking lot. P2 is narrowed to the groups that do vary.
  - Spread exists: P2's grid is restricted to the observed ranges.

## P2 — Single-module dose-response on benchmark-free decision tasks (top proposal)

- **Target:** C-0040's central claim, restated as "damage-versus-bits curves have knees in a few module groups".
- **Reference config:** at 5.155 and 5.762 GiB, the grid-baseline config at that budget, or a uniformly sampled archive config if no grid config exists. Neither depends on the knapsack.
- **Intervention:** lower one module group at a time through its admissible levels (for example 8 → 6 → 4 → 3 → 2 weight bits; KV bits and group sizes over their allowed values; ThinK ratio over 4 levels). Everything else stays at the reference. Memory changes during a sweep. That is acceptable for a diagnosis, and memory is recorded.
- **Damage is measured on freshly generated synthetic decision tasks only.** These are new-seed generators, kept disjoint from both the verdict items and the fresh six-task pool (json_kv, three KILT tasks, banking77, clinic150):
  - (a) json_kv-style key/value retrieval at 16K;
  - (b) ICL classification with random label names, which separates class decisions from name copying (see C-0007);
  - (c) multi-document question answering built from synthetic facts.
- **Per item, we record:**
  - decision accuracy;
  - gold-span log-probability and the margin over the top competitor;
  - the output type (suffix copy error, valid-but-wrong label, early stop, restart), as CHARTER §6 asks.
- **Predicted outcomes:**

| Reading per module group | Hinge (C-0040) | Smooth / linear | Diffuse accumulation (no single module matters) |
|---|---|---|---|
| Slope ratio below vs above the best single breakpoint, with breakpoint chosen on held-out sweep levels | 3 or more in at most 3 groups; about 1 elsewhere | About 1 in every group | About 1, small slopes everywhere |
| Accuracy change from reference to one level above the knee | Lower bound of interval contains 0 | Clearly negative | Near 0 |
| Output-event type below the knee | One dominant event type per module (e.g. K-cache groups → suffix copy errors) | Mixed | Mixed |

The three accounts predict different patterns in the first row, so the experiment discriminates.

The slope ratio of 3 is a decision threshold that must be locked in the preregistration before any data is seen. If S2 does not accept a fixed constant, the alternative is to compare a single-breakpoint model with a linear model by held-out likelihood per group and lock the comparison rule instead.

- **Known-answer sanity checks:**
  1. The reference config against itself (two runs with identical seeds) gives zero damage and identical generated tokens.
  2. A uniform all-module sweep from 8 to 2 weight bits reproduces the expected pattern: flat from 8 to 4 bits, a steep drop at 2. If the probe cannot see this known cliff, it cannot see a module-level one.
  3. Each synthetic generator gives FP16 accuracy between 0.6 and 0.95, so there is room to move in both directions.

  Before submitting, smoke-test on one item and one config, with `no_grad` checked.
- **Cost (estimate, needs the timing smoke test):**
  - About 24 groups × 4 levels × 2 targets ≈ 190 configs.
  - About 150 items per config at 16K context.
  - About 0.15–0.2 L40S GPU-h per config, so about 30–40 GPU-h, under the 64 GPU-h cap.
  - After P1, groups that do not vary can be dropped, which brings this down to about 15–20 GPU-h.
- **Ledger effect:**
  - Knees in at most 3 groups and the J arms below at least one knee at both targets: C-0040 is supported as a mechanism. It then goes to S2, where a search metric would be derived from the knee model fitted on benchmark-free data only.
  - Knees but no J arm below any of them: the second half of C-0040 is falsified. The claim is restated as "thresholds exist" (an observation) and does not explain the knapsack's advantage.
  - No knees: C-0040 goes to the graveyard with `revive_if` "a single-module sweep at another length or model shows a slope ratio of 3 or more". The thread closes.

## P3 — Do module floors explain per-task verdict gaps among existing independent arms? (0 GPU-h, rejection only)

- **Target:** whether the knees found in P2 connect to scored benchmark decisions.
- **What is measured:**
  - For each of the eight independent arms at each of the 10 budgets (about 80 arm-budgets), count the P2 knees the config falls below.
  - Correlate that count with per-task verdict scores, holding out one budget at a time.
  - The knapsack is excluded.
- **Data rule:** verdict data is used only to judge. The 40-config panel has already judged about 30 metrics, so this can only reject C-0040, never support adopting it.
- **Predictions:**
  - Hinge: arms with more knee violations lose on the tasks whose output events match the violated module (for example, K-cache knee violations go with json_kv losses), at most held-out budgets.
  - No hinge link: no association, or an association that reverses across budgets.
- **Sanity check:** a permutation of knee labels across module groups must give a null correlation.
- **Cost:** 0 GPU-h.
- **Ledger effect:** a clear null closes the benchmark link of C-0040 even if P2 finds knees. A positive result changes nothing until there is a prospective trial.

## Why the top proposal beats the others

P2 is the only experiment where the hinge, linear and diffuse accounts predict different measurements. It also does so on new, benchmark-free observations that nobody in the project has: single-module dose-response on decision outputs, with the output type recorded. P1 is free and should run first because it can shrink or cancel P2. Only one of its outcomes discriminates, though. P3 reuses an over-used panel and can only reject. All three avoid the knapsack's allocation and the additive-price form already in the graveyard.

## Open question for the PI (non-blocking)

May a single read-only lookup of the knapsack's per-module precision be made **after** the P2 thresholds are locked, only to check the "knapsack respects the thresholds" half of C-0040? Without it, that half stays untested. The rest of the thread does not depend on the answer.

## Parking lot

- Whether the knees found on Qwen3-8B at 16K stay in the same place at 64K and on Llama-3.1-8B. This matters for the one-procedure-for-all-models rule, but belongs after P2.