# Phase B review: two S8 analyses of E-0003 (thread T05, claim C-0033)

## Summary
Both candidates analyze E-0003, the planned full-budget rerun of the Qwen3-8B stage-2 compression search with new seeds 1, 2 and 3. E-0003 tests C-0033, the hypothesis that different search seeds pick allocations that tie on the prose score J but differ by at least 1 macro point on benchmarks. Both reach the correct preregistered outcome. The run stopped at its feasibility gate, no picks exist, and C-0033 stays `hypothesized`.

I re-checked the raw files: the per-run hit counts and archive rows, the predicted-front sizes in the logs, `jobs.jsonl`, `provenance.json`, `cost_sensitivity.json`, `audit.json` and `STATE.yaml`. Every number either candidate reports matches them. Neither candidate has a fatal flaw, and I found no fabricated citations; neither cites any papers. A is clearly more useful. It finds two things B misses:
- the search gives different proposals on two runs with the same seed;
- an error in the engine's GPU-hour bookkeeping.

A also corrects the cost model. A's weak spot is that it states the nondeterminism finding more firmly than the provenance supports.

---

## Candidate A

### Fatal flaws
None.

### Evidence checks (all verified against raw files)
- **Hit rows per run.** Seed-0 run A hit rows {520, 521, 522, 527, 529}. Seed-0 run B hit {521, 527, 529, 543}. Seed 1 hit {520, 521, 522, 527, 529, 542, 543, 544}, seed 2 hit {521, 522, 529, 543, 544}, and seed 3 hit none. All of these match the `positions` arrays in `results/*_r1*.json`.
- **Predicted-front sizes.** The two seed-0 logs report 15,308,028 and 15,255,604 predicted-front candidates. Both match the `[moo]` lines. The two jobs' sbatch files differ only in job name and output path, and the exec report says the deployed replay script's sha256 never changed. So "same inputs, different proposals" is supported.
- **Cost recomputation.** I reproduced A's figures:
  - The recorded whole-search cost of 31–48 GPU-hours over about 10,000 evaluations is 11.16–17.28 s per evaluation.
  - Subtracting the proposal overhead (200 rounds × 119–139 s) leaves 8.8–14.5 s per miss.
  - Three searches at 0% archive hits then cost 93–144 GPU-hours.
  - The hit rate needed to fit under the 64 GPU-hour cap is 0.40–0.66, versus the executor's 0.53–0.72.

  The executor's own `cost_sensitivity.json` admits the double-count ("includes the historical proposal overhead, so adding p double-counts some overhead"), so A's correction is justified.
- **GPU-hour bookkeeping.** `audit.json` and `STATE.yaml` both record 0.7996 GPU-hours (`gpu_h_used: 0.7996`). The ledgered jobs sum to 0.2456 GPU-hours, and the unledgered job adds 0.3083 GPU-hours. Then 2 × 0.2456 + 0.3083 = 0.7995, so the ledgered jobs were very likely counted twice. The true total is 0.554 GPU-hours. A's finding holds.

### Evidence problems (overstatement, not fabrication)
1. **The nondeterminism rests on an unverified run, but A's ledger entry and brief do not say so.** The same-seed comparison depends on job 1700862 (the first seed-0 replay). The executor and the auditor both label that job unverified: it has no job-ledger row and was never reconciled with scheduler accounting. Even so:
   - the proposed C-0064 `statement` says plainly that "a second seed-0 run with identical inputs proposed a different batch" and gives it status `observed`, with the caveat only in `notes`;
   - the brief says "This was measured directly."

   A ledger statement must stand alone, so the qualifier belongs inside the statement. A better route is a `hypothesized` claim backed by a cheap verifying rerun. The log does exist with a sha256 and is internally consistent, so I think the finding is probably real, but its status should not run ahead of its provenance.
2. **The localization of the randomness is weaker than written.** A says the randomness enters "in the surrogate fit or the front computation… not only in the seeded sampling." But the predicted-front count also changes across seeds 1, 2 and 3 (15.27M, 15.29M, 15.34M), so that step already uses the seeded random-number generator. The same-seed difference fits CUDA kernel nondeterminism, but it fits an unseeded generator in the same step (torch CUDA RNG, Python hash order) equally well. A's proposed falsifier ("still differ with a CPU surrogate and deterministic flags") does cover the second case, so this is about framing.
3. **"Same-seed variation is as large as cross-seed variation"** rests on two same-seed runs and three cross-seed runs. Seed 3's 0/50 hits fall outside the same-seed range (4–5/50). "Comparable in these few runs" would be the honest wording.

### Fixable weaknesses
- **Mixed cost range.** The summary and brief give "93–167 GPU-h", which combines the corrected low end with the executor's uncorrected high end. A should say 93–144 GPU-hours (corrected) and give the executor's 113–167 separately.
- **Unknown GPU for the archived search.** The cost correction subtracts proposal overhead measured on L40S from a historical total whose GPU type is unknown. That is a small caveat on the 93–144 figure and should be stated.
- **The rewritten C-0033 has a cost A has not priced.** The proposal takes archive configs that tie with `s0le` (the J-search pick) on J but sit far from it in allocation, and benchmarks them. Defining "within J repeatability" needs a repeatability band, which E-0003 never measured, so that cost must be included too. The proposal must also respect the charter note that the 40-config panel is "fit only to reject": a spread result is a diagnosis, not an adoption. A correctly separates this from G-0091 (the dropped R15 archive-witness test, about 300 A100-hours), because the question and its size differ.

### Unique value (should survive into the synthesis)
- The finding that the search is nondeterministic at a fixed seed, with its consequence: future tests of C-0033 must treat independent search runs, not seed values, as the manipulated variable.
- The caveat that `s0le` is one draw from a noisy search, so the knapsack-vs-`s0le` gaps in the charter baseline have an unmeasured search-replicate component.
- The corrected cost model, with a required hit rate of 40–66%.
- The double-counted GPU-hours in `audit.json` and `STATE.yaml`, which should go to the engine.
- The warning not to resubmit the A100 two-round script, because misses return NaN and round 2 would be driven by missing values.

### Clarity
Good overall. IDs are explained at first use, and the tables give their baselines. The brief is readable for the PI. The only problem is the 93–167 range noted above.

---

## Candidate B

### Fatal flaws
None. B's conclusions are correct as far as they go.

### Evidence problems
- **Generic evidence tags.** Most tags are the generic `[OBS:E-0003]` rather than a specific file, which makes them hard to check. The numbers themselves are correct.
- **The reuse statistic checks out.** "8.7% ± 8.1 percentage points" matches the sample mean and standard deviation of 16%, 10% and 0%.

### Fixable weaknesses (one serious)
1. **B misses the same-seed nondeterminism.**
   - B's table lists both seed-0 runs (4/50 and 5/50), but it never notes that they proposed different batches.
   - B's restatement of the gates leaves out the preregistered "repeated replay must agree with itself" gate. The exec report marks that gate failed, with an unverified label.
   - B attributes the archive mismatch generically to "hardware, software, or random-state differences."

   As a result, B's recommended next step aims at the wrong thing: "compare the archived and replay proposal code, candidate encoding, random-state initialization, and recorded environment." Two runs with the same code, same seed and same GPU type already disagree, so comparing against the archive cannot recover exact proposals until the run-to-run nondeterminism is fixed.
2. **B does not catch the 0.80 vs 0.55 GPU-hour bookkeeping error**, which has already gone into the project budget.
3. **B flags the overhead double-count but does not quantify it.** It says the calculation "may double-count proposal overhead" and stops there.
4. **B's C-0064 carries little information.** It only restates the hit counts and gives no prediction or falsifier.

### Unique value
- B points out that the executor's "about 0.1 GPU-hours for a two-round diagnostic" is not supported by the timings. That is a correct and useful catch.
- B argues that duplicate archive keys "cannot explain those 46 absent keys." This is a crisp argument against the cache-key explanation.
- B explicitly notes that the earlier stdout's "sanity passed, 0 GPU-h" claims conflict with the records.

### Clarity
Mostly clear prose, though dense. B has no PI brief. That is not strictly required at this stage, but A provides one. Several sentences rely on unexplained shorthand: "fixed-input repeatability band", and "objective convergence to hypothesis development" (B means a confirmed prose-score gap would send the convergence question back to the hypothesis stage).

---

## Head-to-head
A is more useful for the next step. Both get the decision rule right, but only A extracts what E-0003 actually taught us. The search is nondeterministic at a fixed seed, which reframes C-0033 around search replicates and adds a caveat to every knapsack-vs-`s0le` comparison. A also gives a corrected and quantified cost model, and it finds a real budget-accounting bug. A's main defect is fixable: it presents the same-seed finding, which depends on an unledgered run, as `observed` without qualifying the statement. B is accurate but misses the self-agreement gate, and its next-step diagnostic aims at the wrong target.

```verdict
preferred: A
fatal:
  A: []
  B: []
fabrication_suspected:
  A: []
  B: []
```