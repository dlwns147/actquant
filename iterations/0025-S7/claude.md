E-0012 is finished and its prediction failed. On synthetic prompts that use no benchmark data, the shuffle-agreement sign matched the archived benchmark winner at only 1 of the 4 budgets; the prereg needed all 4. All three known-answer checks passed, and the run used 1.36 GPU-h measured against an 8 GPU-h cap.

**What was run.** C-0042 claims that a compressed configuration's benchmark ranking follows how stable its answers are when demonstrations or documents are reordered without changing the correct answer. Qwen3-8B was run with the knapsack and `s0le` configurations at four memory budgets, 8 arms in total. Each arm answered 201 synthetic prompts in 4 orders each, with greedy one-token answers.
- 102 prompts are classification-by-example (about 550 tokens).
- 99 are record lookups, picking one of 240 records (about 4.2K tokens).
- Answers are read after the last prompt token attends to each arm's compressed cache.

**Results.** One deterministic run per arm, 201 prompts × 4 orders. Agreement is the fraction of order pairs giving the same answer; accuracy is the fraction of orders answered correctly.

| Budget (GiB) | Archived winner | Agreement, knapsack / s0le | Difference [95 % CI] | Matches? | Accuracy, knapsack / s0le |
|---|---|---|---|---|---|
| 4.548 | s0le | 0.823 / 0.763 | +0.061 [+0.018, +0.104] | opposite | 0.300 / 0.352 |
| 5.155 | knapsack | 0.814 / 0.898 | −0.084 [−0.119, −0.050] | opposite | 0.582 / 0.506 |
| 5.357 | s0le | 0.902 / 0.767 | +0.135 [+0.096, +0.176] | opposite | 0.522 / 0.506 |
| 5.762 | knapsack | 0.848 / 0.845 | +0.003 [−0.033, +0.040] | same sign, interval spans 0 | 0.582 / 0.525 |

- **Saturation:** no arm went above 0.98 agreement (highest 0.902), so the prereg's saturation falsifier does not apply.
- **Pilot subset** (first 32 prompts, 2 orders): the sign matched at 0 of 4 budgets.

**Checks.**
- The correct answer was the same in every order of every prompt, checked before decoding.
- Sending the identical prompt twice gave the identical token for all 8 arms.
- A scripted arm that always gives the same wrong answer scored agreement 1 and accuracy 0.
- Prompt hashes were identical across arms.

**Caveats.**
- **Record-lookup prompts are mostly answered wrong:** accuracy is 0.005–0.217 for every arm, so many answers there are stable but wrong. Most of the agreement differences come from this family; classification accuracy is 0.94–0.95 above 4.548 GiB.
- **The comparison with E-0011's answer-direction measurements was not run**, because E-0011 has produced no outputs yet.

**Deviations from the prereg.**
- I ran the larger design directly and report the 32-prompt pilot as a subset of the same data. The prereg allows the extension on timing grounds, and each arm took 8–9.5 minutes.
- The prereg asks for the same prompt list as E-0011, which doesn't exist yet, so I built and froze a new one before any arm ran.
- After the first smoke test failed on a two-token answer word ("falcon"), the answer words and letters were restricted to single tokens. No arm output existed yet.

The probe and analysis scripts (`e0012_shuffle.py`, `e0012_analyze.py`) are new files in `search/tests/rloop/`, as the standing directive requires; nothing existing was changed there. I also added the required dated one-line pointer to `search/PROJECT.md`.

Everything else is in `experiments/E-0012`:
- exec_report.md
- results/summary.json
- results/per_prompt.csv
- results/figures/agreement_accuracy.png

```exec-report
status: done
gpu_h_used: 1.36
results_dir: experiments/E-0012/results
sanity_test_passed: true
deviations:
  - "Ran the extended design (201 base prompts x 4 orders) directly; the registered 32-prompt x 2-order pilot is reported as a subset of the same decodes."
  - "E-0011 (geometry test) has no manifest, so a new synthetic manifest was built and frozen before any arm was decoded."
  - "Code words and label letters were filtered to single tokens under the Qwen3 tokenizer after the first smoke run failed on a two-token word; no arm output existed then."
  - "One deterministic greedy run per arm; the three generator seeds are pooled into one set of base prompts."
  - "The shared discordance analysis against E-0011 geometry outputs was not run because those outputs do not exist yet."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0012_shuffle.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0012_analyze.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md (one dated pointer line, per directive)
summary: "On 201 synthetic prompts x 4 answer-preserving orders, the knapsack minus s0le shuffle-agreement sign matched the archived winner at 1 of 4 budgets (opposite at 4.548, 5.155 and 5.357 GiB; +0.003 with a CI spanning zero at 5.762 GiB); no arm exceeded 0.98 agreement."
```

~~~brief
**What changed.** E-0012 (answer agreement under answer-preserving shuffles, testing C-0042, the idea that a configuration's benchmark ranking follows how stable its answers are when prompt order changes) has run. The agreement sign matched the archived benchmark winner at 1 of 4 memory budgets; the prediction needed all 4.

**What was run.** Qwen3-8B was compressed with the knapsack configuration and with our search pick `s0le` at 4.548, 5.155, 5.357 and 5.762 GiB. Each of the 8 versions answered 201 synthetic prompts that use no benchmark data: 102 classification-by-example prompts and 99 record lookups among 240 records. Each prompt was shown in 4 orders that do not change the correct answer, and the model gave a greedy one-token answer each time. For each version we measured the fraction of order pairs giving the same answer (agreement) and the fraction of orders answered correctly (accuracy). No 16-bit reference model was used.

**Result.** Agreement, knapsack versus `s0le`, from one deterministic run per version:
- 4.548 GiB: 0.823 vs 0.763. The knapsack is more stable, but `s0le` won on the benchmark.
- 5.155 GiB: 0.814 vs 0.898. `s0le` is more stable, but the knapsack won.
- 5.357 GiB: 0.902 vs 0.767. The knapsack is more stable, but `s0le` won.
- 5.762 GiB: 0.848 vs 0.845, the same direction as the benchmark but with a 95 % interval spanning zero.

So the count is 1 of 4 against a prediction of 4. No version exceeded 0.98 agreement. Accuracy, knapsack versus `s0le`, was 0.300 vs 0.352, 0.582 vs 0.506, 0.522 vs 0.506 and 0.582 vs 0.525 at the four budgets.

**Checks.** All three built-in checks passed:
- the correct answer was the same in all four orders of every prompt;
- repeating an identical prompt gave the identical answer for all 8 versions;
- a scripted always-wrong answerer scored full agreement and zero accuracy.

The first smoke test stopped because one answer word was two tokens long; answer words were then restricted to single tokens before any real decoding. Departures from the plan:
- the larger design (201 prompts, 4 orders) was run directly, with the planned 32-prompt pilot reported as a subset;
- the prompts are a new frozen set, because the planned shared set from E-0011 (the answer-direction error test) does not exist yet.

Compute was 1.36 GPU-hours measured against an 8 GPU-hour cap.

**Caveats.** The record-lookup prompts are mostly answered wrong by every version (accuracy 0.005 to 0.217), so many answers there are stable but wrong. Most of the agreement differences come from these prompts; classification accuracy is 0.94 to 0.95 above 4.548 GiB. The planned comparison with E-0011's measurements could not be run because E-0011 has produced no outputs yet.
~~~