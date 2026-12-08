# S8 analysis — E-0003 (full-budget seed replay for C-0033, thread T05)

## Summary
E-0003 was meant to test C-0033: the claim that re-running the Qwen3-8B stage-2 compression search with new random seeds picks clearly different allocations that tie on the prose score J but differ by at least 1 macro point on benchmarks. It stopped at its preregistered feasibility gate, so C-0033 was not tested. It stays `hypothesized`.

Two findings did come out of the gate. Both rest on measurements, and one rests partly on an unledgered run.
- **The archived search does not reproduce from its stored arguments and seed.** The ledgered seed-0 replay matched only 4 of the 50 archived round-1 candidates. A second seed-0 run with identical inputs proposed a different batch, so the search is nondeterministic at a fixed seed. The size of that run-to-run difference is about the same as the difference between seeds.
- **Three full searches cannot fit in the 64 GPU-hour cap at the observed archive-hit rates (0–16%).** My recomputation (below) gives 93–167 GPU-h for the search alone, before any benchmarks.

I am confident in both findings as statements about round 1. Whether the nondeterminism grows or shrinks over 200 rounds is not known.

## 1. What was preregistered
- **Predictions.** At each of 5.155 and 5.762 GiB, the picks from the three new seeds (1, 2, 3) would each:
  - lie within prose-score (log-J) repeatability of the archived pick;
  - lie more than 0.3 standardized allocation units from it;
  - together span at least 1 eight-family macro point on HELMET-200 plus LongBench-16K.

  A falsifier was convergence, or a range below 0.4 points. [OBS:results_inbox/E-0003/prereg.md]
- **Gates before the full runs:**
  - an archive-lookup replay of archived seed 0 must reproduce the archived candidate identities;
  - a repeated replay must agree with itself;
  - the completion cost, including benchmarks, must be shown to fit in 64 GPU-h.

  If affordability could not be shown, the prereg says to "finish with the feasibility result and keep the seed question open". Failed checks or incomplete runs mean C-0033 stays hypothesized. [OBS:results_inbox/E-0003/prereg.md]

## 2. What the raw data shows (read before the exec report)
The replay script (`code/e0003_replay.py`) runs the archived search routine `product_bo3` on its archived arguments. It uses a stub evaluator that never runs the model: for an exact allocation match it returns the stored J, and for a miss it returns NaN. Archived round 1 is archive rows 520–569. [OBS:results_inbox/E-0003/code/e0003_replay.py]

| Run (round 1 only, 1× L40S) | Ledgered? | Archive hits / 50 | Rows hit | Predicted-front size in log |
|---|---|---|---|---|
| seed 0, run A (job 1700862) | no | 5 | 520, 521, 522, 527, 529 | 15,308,028 |
| seed 0, run B (job 1700950) | yes | 4 | 521, 527, 529, 543 | 15,255,604 |
| seed 1 | yes | 8 | 520, 521, 522, 527, 529, 542, 543, 544 | — |
| seed 2 | yes | 5 | 521, 522, 529, 543, 544 | — |
| seed 3 | yes | 0 | — | — |

Sources: `results/*.json` and the `[moo]` lines in `results/logs_text/` (I read the log lines for the two seed-0 runs only). [OBS:results_inbox/E-0003/results/replay_s0_r1_rep.json] [OBS:results_inbox/E-0003/results/logs_text]

What the table means:
- **The known-answer replay check fails.** The ledgered run alone shows it: 4/50 matched, against a required 50/50 in the same order. [OBS:results/replay_s0_r1_rep.json]
- **The search is nondeterministic at a fixed seed.** The two seed-0 runs share only 3 hits (521, 527, 529). They start from the same 520 measured configs and the same 6/6 pool lookups, yet already differ in the predicted-front count before selection. The randomness therefore enters in the surrogate fit or the front computation, which runs as a "genome RBF on cuda" step, not only in the seeded sampling. [OBS:results/logs_text] [INFER] One side of this comparison is the unledgered run A, but its log exists with a recorded sha256. [OBS:results/provenance.json]
- **Same-seed variation is as large as cross-seed variation.** Seed 1 contains every hit of seed-0 run A. Seed 2 shares 3 hits with run A and 4 with run B. Rows 521 and 529 show up in four of the five runs. This looks like a small, almost deterministic core of proposals (perhaps the front-swap configs) plus a large stochastic remainder. [OBS:results/*.json] [INFER]
- **Exact-hit fraction is a weak proxy for "same allocation".** A miss may still be a near-identical allocation. No allocation distance was computed. [INFER]
- **Known-answer tests for the outcome metrics** (serialization distance 0, range 0 on identical outputs, planted +1 range) were not run, because no distance or range code exists. [OBS:exec_report.md]

### My recomputation of cost
The executor modeled the cost as proposal overhead plus (1 − hit rate) × miss cost, taking the miss cost from the ledger's whole-search total of 31–48 GPU-h per roughly 10,000 evaluations. That total already includes proposal overhead, so the executor's figures double-count it. [OBS:results/cost_sensitivity.json]

I removed the historical overhead (200 rounds × 119–139 s) from the total, which gives a pure miss cost of 8.8–14.5 s per evaluation. With that:

| | Executor | My recomputation |
|---|---|---|
| Search alone at 0% hits | 112.8–167.2 GPU-h | 93–144 GPU-h (matches the prereg's 93–144) |
| Hit rate needed for search alone to fit under 64 GPU-h | 0.53–0.72 | 0.40–0.66 |
| Observed round-1 hit rate, new seeds | 0.16, 0.10, 0.00 | same |

[INFER] The conclusion does not change: the search alone is over the cap at any plausible hit rate. The benchmark reserve is still unpriced. Later rounds will probably match the archive less often, since the archive holds one trajectory and the new trajectories drift away from it. [INFER]

### Exec report vs raw data
- The exec report's numbers match the raw files, and its labels ("unverified", "archive-lookup consistency only") are accurate.
- **Compute is misreported upstream.** `audit.json` and `poc.md` report 0.7996 GPU-h. The ledger shows 0.2456 GPU-h verified, plus 0.3083 GPU-h unverified, for 0.554 GPU-h total. The engine's figure equals 2 × 0.2456 + 0.3083 = 0.7995, which looks like the four ledgered jobs counted twice. The 0.7996 has also gone into the project budget in `STATE.yaml`, so the engine's GPU-h accounting should be corrected. [OBS:results_inbox/E-0003/audit.json] [OBS:results/provenance_run.txt] [INFER]

## 3. Applying the decision rule as written
At both targets the row that applies is **"failed checks or incomplete runs → report each measured clause, leave untested clauses open, keep C-0033 hypothesized"**. The budget clause ("cannot justify a completion estimate within 64 GPU-h → finish with the feasibility result") also applies.

| Clause of C-0033 | Status |
|---|---|
| New picks lie within prose repeatability | untested (no picks; no independent rescoring) |
| New picks lie more than 0.3 standardized allocation units from the archived pick | untested |
| Benchmark range of at least 1 macro point | untested |
| Convergence (the falsifier) | untested |

**Is the rule now wrong?** I think it is still correct, but the framing behind it is off. The prereg treats the seed as the variable it manipulates. Because the search is nondeterministic at a fixed seed, "seed" is not a controlled variable here. Any rerun of C-0033 should compare independent search replicates (runs), not seeds. I am not changing the recorded outcome because of this.

## 4. Deviations from the prereg and their impact

| Deviation | Impact |
|---|---|
| Only round 1 was replayed; the 2-round A100 job has no result | Low. Round 1 already fails the replay check. |
| No full searches, picks, repeatability band, benchmarks or bootstrap | Total. None of C-0033's predictions were tested. |
| Miss cost taken from whole-search totals, not trace timings | Moderate. It biases the cost upward, but the corrected figure is still over the cap. |
| Run A is outside the job ledger | It weakens the same-seed self-agreement evidence. The failed replay against the archive rests on the ledgered run alone. |
| Replay ran on L40S; the archived search's GPU type is unknown | Unknown. It could explain the archive mismatch, but not the run-A vs run-B mismatch: both ran on L40S with the same image. |

## 5. Alternative explanations for the replay failure

| Explanation | Strength |
|---|---|
| **Nondeterministic CUDA work in the surrogate or front step** | Strong. The two same-seed runs on the same GPU type differ in predicted-front count with identical inputs. [OBS:logs] |
| **Code or environment drift since the archive was written** (search code, torch/CUDA version, GPU type) | Plausible, and not excluded. It could add to the archive mismatch but cannot explain the same-seed disagreement. Cheapest check: compare the archived run's code hash or environment with the deployed one, if it was recorded. |
| **Cache-key bug** (sorted JSON with no scoring provenance; duplicate rows keep only the last position) | Weak. It would turn true hits into misses only if serialization differed. The 6/6 pool lookups and the repeated hits on 521 and 529 show the key works for archived rows. [OBS:code/e0003_replay.py] |
| **Archived seed was not 0** | Unchecked and possible. However, no seed (0–3) reproduced round 1, and the same-seed disagreement stands regardless. |

## 6. Proposed claim status changes

```yaml
claim_updates:
  - id: C-0033
    status: hypothesized
    evidence_add: [{type: experiment, ref: E-0003}]
    notes: "E-0003 stopped at its preregistered feasibility gate. No new-seed picks, allocation distances, prose repeatability or benchmark ranges were measured, so no prediction of C-0033 was tested. Because the stage-2 search is nondeterministic at a fixed seed (C-0064), any future test of C-0033 should treat independent search runs, not seed values, as the manipulated variable."
new_claims:
  - id: C-0064
    kind: observation
    title: "Archived Qwen3 stage-2 search is not reproducible at fixed seed"
    statement: "An archive-lookup replay of the archived Qwen3-8B stage-2 search (product_bo3 in tests/elite_search.py with the arguments stored in iter_200.stats) at seed 0 on one L40S reproduced 4 of the 50 archived round-1 candidates in the ledgered run. A second seed-0 run with identical inputs proposed a different batch (5 of 50 archive hits, 3 shared with the first) and reported a different predicted-front size (15,308,028 versus 15,255,604 candidates), so the search's proposals are nondeterministic at a fixed seed before any model evaluation."
    status: observed
    evidence: [{type: experiment, ref: E-0003}]
    parents: [C-0033]
    predictions: ["If the nondeterminism comes from CUDA kernels in the surrogate or front computation, two seed-0 round-1 replays with torch deterministic algorithms enabled and the surrogate computed on CPU will propose identical 50-candidate batches."]
    falsified_by: "Two seed-0 round-1 replays with deterministic settings and a CPU surrogate still propose different batches, which would locate the nondeterminism elsewhere in the search code."
    notes: "One of the two seed-0 runs (SLURM job 1700862) has no job-ledger row; its log and sha256 are stored in results/provenance.json."
  - id: C-0065
    kind: observation
    title: "Full three-seed replay exceeds the per-experiment cap"
    statement: "Round-1 exact-archive-hit fractions for new stage-2 search seeds 1, 2 and 3 on Qwen3-8B were 0.16, 0.10 and 0.00. Using the recorded whole-search cost of 31 to 48 GPU-hours per roughly 10,000 evaluations, minus the measured 119 to 139 GPU-seconds of proposal overhead per round, three 50-by-200 searches need about 93 to 144 GPU-hours of search alone at zero hits and fit under 64 GPU-hours only if 40 to 66 percent of all proposals are archive hits, before any benchmark scoring."
    status: observed
    evidence: [{type: experiment, ref: E-0003}]
    parents: [C-0033]
    predictions: []
    falsified_by: ""
```

## 7. New observations and what they mean for other threads
- **For main and T07 (C-0038, the claim that a uniform feasible sample hides winners):** `s0le`, the J-search pick, is one draw from a nondeterministic search. Every knapsack-vs-`s0le` gap in the charter baseline (for example +0.87 at 5.155 GiB) treats `s0le` as fixed. The variation between search replicates is unknown, so we cannot say how much of the knapsack's lead reflects the J objective and how much reflects this particular search draw. [INFER] This does not change T07's design, which samples uniformly rather than searching, but it is a caveat on what the baseline means.
- **For any future search-METHOD thread:** a new search compared against `s0le` must use several independent runs or fix the nondeterminism first. Otherwise a win or loss from a single run is confounded with run-to-run noise. [INFER]
- **Mostly-random proposals.** A few proposals (rows 521 and 529) recur in almost every run while the rest are random. This suggests the round-1 batch is a few front-swap configs plus random coverage picks; the log line says "coverage selection: no predicted gain, no hypervolume". [SPEC]

## 8. Queued experiments
This thread has no queued or pending experiments (`mine_pending` is empty), so there is nothing to cancel. The A100 two-round replay script in E-0003 has no recorded result. It should not be resubmitted as is: misses return NaN, so round 2 would be driven by missing values, and its partition lines conflict. [OBS:exec_report.md]

## 9. Most valuable next stage
**S1 for T05, at low priority, with C-0033 rewritten.** The full replicate test costs more than 64 GPU-h, which would need PI approval. Its value to the charter goal (a new metric or method that beats the knapsack) is indirect, and the PI's 12-03 directive ranks diagnostics below metric and method threads.

The scientific content of C-0033 can be tested more cheaply. The rewritten question: do allocations within J repeatability of `s0le` at 5.155 and 5.762 GiB, but far from it in allocation space, differ by at least 1 macro point on the benchmarks? Candidates would come from the existing 10,520-config archive under a locked rule, not from new searches.
- **Nearest previous attempt:** G-0091 (the R15 archive witness test). That test asked how common knapsack-beaters are, and was dropped at about 300 A100-h. This version asks how widely J near-ties spread on benchmarks, with about 3 configs per target, so it is a different and much smaller question.
- **What a positive result would mean:** J is flat relative to benchmark variation, so any new metric must break J's ties. That bears directly on the metric threads (for example T10, error projected onto answer-discriminating directions).
- **Cost:** benchmark cost per config is not known yet. The cheapest way to find out is to read the run times of the stored HELMET-200 and LongBench-16K jobs under `save/awq_table/*/m_helmet200_a100`.
- **Optional side check:** the 0.2 GPU-h determinism test described in C-0064 (CPU surrogate plus deterministic flags). It is worth running only if a search-method thread needs `s0le` to be reproducible.
- **If the per-config benchmark cost makes 6 configs exceed about 30 GPU-h,** pause T05 instead.

```brief
E-0003 (rerunning the Qwen3-8B compression search with three new random seeds) stopped at its built-in feasibility gate, so claim C-0033 (different search seeds pick different allocations that tie on the prose score but differ on benchmarks) was not tested and stays a hypothesis.

Two things were measured. First, the archived search cannot be reproduced. Replaying it with its stored seed 0 matched only 4 of the 50 archived first-round candidates. A second seed-0 run with identical inputs proposed a different batch, so the search gives different answers on every run even with the same seed. This was measured directly, though one of the two seed-0 runs is missing from the job ledger. One consequence: our J-search pick s0le is one draw from a noisy search, and nobody has measured how much the benchmark comparisons between s0le and the knapsack depend on that draw. Second, three full searches would cost about 93 to 167 GPU-hours for the search alone (the executor's 113 to 167 plus my correction for double-counted overhead, 93 to 144). That is well over the 64 GPU-hour per-experiment cap, because only 0 to 16 percent of new-seed proposals could reuse archived scores.

Bookkeeping issue: the engine records this experiment as 0.80 GPU-hours. The job ledger shows 0.25 GPU-hours verified plus 0.31 unverified, 0.55 in total. The engine figure looks like the ledgered jobs counted twice, and it has also gone into the project budget.

Recommendation: keep this thread at low priority and rewrite the question so it needs no new searches. Take about three configurations per target memory budget (5.155 and 5.762 GiB) from the existing 10,520-config archive that tie with s0le on the prose score but differ in allocation, and benchmark them. If their benchmark scores spread by at least 1 macro point, the prose score cannot tell good allocations from bad ones, and any new search metric has to break those ties. We don't know the benchmark cost per configuration yet. The cheapest way to find out is to read the run times of the stored benchmark jobs. If six configurations would cost more than about 30 GPU-hours, pause the thread.
```