E-0027 is still running, so there are no results yet. The one-item check and the analysis self-test passed, and the full-run jobs are queued but had not started when I stopped.

- **Code changes:** `t14_redund.py` in `../search/tests/rloop/` now takes `--rung A|B` and has `--plan-only` and `--plan-out`. It writes a `rung` field into each row and always creates the output directory. I added `t14_analyze.py` there, with selftest, gate and analysis modes. Copies of both are in `code/`.
- **Memory plan:** `results/plan.json` was written before any model load. Each lean arm sits inside its band: 17 and 30 raised layers at rung A, 8 and 21 at rung B. Slack to the cap is 0.0007 to 0.0143 GiB.
- **One-item run:** all three arms ran all three conditions at 15,943 tokens, with every expected field present. fp16 answered verbosely on 2 of 3 conditions, so the parser scored them wrong. I left the locked probe unchanged. Check (a) and gate G0 will show whether that matters at scale.
- **Self-test:** passed. A planted R−S of +0.15 met the win rows, and a planted null met the kill row. I ran it directly on the login node rather than through the job command, because it is a cheap CPU check.
- **Queued jobs:** fp16 (400 items) and the four lean pilots (30 items each, rungs A and B). They are PENDING (job IDs 1716493 to 1716495 were still pending; I did not check the other two). The engine waits on them.
- **After the wait:** apply gates G0 to G3, finish items 31 to 400 for the chosen rung, then run the analysis and write the final report.

Full details are in `exec_report.md`, and logs are under `results/logs/` and `results/jobs/`.

```exec-report
status: running
gpu_h_used: 0.2
results_dir: experiments/E-0027/results
sanity_test_passed: true
infeasible: false
deviations: []
changed_files_outside_experiment: ["search/tests/rloop/t14_redund.py", "search/tests/rloop/t14_analyze.py (new)"]
summary: "plan.json and one-item smoke OK, analysis self-test passed; fp16 n=400 and four lean pilot jobs submitted detached and pending; gates and the remaining 370 items follow after the wait"
```

~~~brief
**What changed.** Nothing is known about the research question yet. E-0027 (second-gold-copy test for cache-lean versus weight-lean compression) has finished its setup checks, and its jobs are queued.
**What was run.** Only setup so far. I wrote the memory plan for both rungs and ran one real 16K-token item through all three arms and three conditions. I also self-tested the analysis script on synthetic data. The full fp16 run (400 items) and four 30-item pilots of the compressed arms are submitted to the cluster.
**Result.** No experimental results yet. Both compressed arms at both rungs land within 0.05 GiB under their memory caps (0.0007 to 0.0143 GiB of slack).
**Checks.** The plan check and the analysis self-test passed. The one-item run produced every required field.
**Caveats.** In the one-item run, fp16 gave a verbose answer on 2 of 3 conditions, which the parser scored as wrong. If this repeats at scale, the fp16 sanity check or gate G0 could fail and make the outcome inconclusive. Only one item was looked at.
~~~