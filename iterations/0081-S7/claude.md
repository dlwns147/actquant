E-0025 is done, and the preregistered rule gives **KILL** at 5.762 GiB. On the held-out half, the per-task allocations scored 3.0 points below the single common allocation. The 95% interval was −6.26 to +0.26, and the upper bound is under the +2 threshold. All self-tests, the one-item alignment check and the input checks passed.

Before the reviewer looks at this, note one change made after seeing the outputs. My first decoding check flagged 132 rows where the first generated token differed from the top-listed token, and that turned every comparison into HOLD. All 132 turned out to be exact bf16 logit ties, so the generated token was still a valid greedy choice. I changed the check to "first token has the maximum logit" and left the decision rule alone. Under the original strict check, the primary result would be HOLD instead of KILL. The first-run summary is kept in `results/strict_check_v1/` and the change is listed as deviation 1 in `exec_report.md`.

Files are in `experiments/E-0025/` (`exec_report.md`, `results/`). The new script is `search/tests/rloop/task_tradeoff_split.py`, and I added one dated pointer line to `search/PROJECT.md`, as the directives require.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0025/results
sanity_test_passed: true
infeasible: false
deviations:
  - "Decoding check corrected after the first full run: a first token that differs from top20_ids[0] is flagged only if its logit is below the maximum. All 132 such rows were exact bf16 ties. The strict version invalidated every contrast (primary HOLD instead of KILL); kept in results/strict_check_v1/."
  - "Gold hash = sha256 of the JSON-serialised panel answer; salted split string = 'T13-73|task|cluster' (prereg did not specify either)."
  - "Failure taxonomy approximations: ICL wrong-valid-label = parsed output is in the panel's gold-label set; json_kv partial copy = rougeL_recall>0; KILT partial overlap = f1>0."
  - "The engine's first run of the one-item command failed (rc 2) because the script did not exist yet; rerun after writing it."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/task_tradeoff_split.py
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md
summary: "Held-out task-specific minus common at 5.762 GiB = -3.00 pp, 95% [-6.26, +0.26] (n=50 clusters/task) -> KILL; 5.155 GiB +0.33 pp [-3.44, +4.11]; all fixtures and alignment checks passed."
```

~~~brief
**What changed.** E-0025 ran. It tested whether picking a separate memory allocation for each task beats picking one shared allocation, when both are judged on held-out questions. At the 5.762 GiB memory cap, the per-task choices scored 3.0 percentage points lower than the shared choice (95% interval −6.26 to +0.26). That meets the preregistered kill condition.

**What was run.** No new model runs. This re-reads the stored outputs of E-0022 (Qwen3-8B, 16,384-token context, 20 random allocations per memory cap, six tasks with 100 question clusters each). Each task's clusters were split 50/50 by a fixed hash. On the first half I chose one shared allocation (best six-task average) and one allocation per task. On the other half I compared them question by question. The intact knapsack allocation was scored on the same held-out half as a reference.

**Result.**
- The prereg predicted a held-out advantage with a lower bound of at least +2 points (win) or an upper bound below +2 (kill).
- 5.762 GiB (the decision cap): −3.0 points (upper bound +0.26), so kill. On the half used for choosing, the same comparison was +4.0 points.
- 5.155 GiB (secondary): +0.33 points (−3.44 to +4.11), unresolved. On the choosing half it was +8.0.
- Against the knapsack on held-out questions:
  - 5.762 GiB: per-task −6.0 points, shared −3.0 points.
  - 5.155 GiB: per-task −14.0 points, shared −14.3 points.
- Per task at 5.762 GiB (per-task minus shared): kilt_nq −12, kilt_triviaqa −6, kilt_hotpotqa +2, icl_banking77 −2, icl_clinic150 0, json_kv 0 (same allocation chosen for both).
- One frozen pool and one greedy run per allocation.

**Checks.** All synthetic known-answer, rejection and decision tests passed. The one-question alignment check passed. Every input passed the prompt-hash, answer-hash, metric, completeness and memory-cap checks. One deviation matters: my first decoding check flagged 132 outputs whose first token differed from the top-listed token. All were exact ties in bf16 logit values, so the check was relaxed to "first token has the maximum logit". Under the original strict check the result would have been unresolved instead of kill.

**Caveats.**
- The decoding-check fix came after seeing the outputs.
- Only 50 held-out clusters per task.
- One pool and one run per allocation, so pool-to-pool and run-to-run variation is unmeasured.
- Ties decided several per-task choices at 5.155 GiB, including a 5-way tie on kilt_nq.
- The other eight memory caps were not measured.
~~~