E-0043 has no results yet: the first job is queued on A100 (Slurm 1719885) and hasn't started, so no check has run.

**What that job runs, in order (it stops at the first failure):**
1. **One-item checks:** one archive config scored on one lookup item, and the alignment arm on one item.
2. **Value screens:** the independent-head and joint-head scores for every layer and value option. They are computed on the full-precision model over two independent draws of 16 public-corpus windows of 16,384 tokens.
3. **Verification gate and pair freeze:** the gate checks that the layers where a pair differs in value bits are actually read on the answer prefix. The chosen pairs are then written to `results/stage1/pairs.json` before any judge item is scored.
4. **Known-answer test:** a pair with value bits 2 vs 8 in the read layers, scored on 100 calibration items.

**Next round:** if the known-answer test passes, I'll start the judge runs:
- both members of each frozen pair on 600 items (only the first 400 are counted unless more than 20% of the first 50 items are discordant, as the prereg says)
- the full-precision, aligned and orthogonalised arms on 100 items
- each member on the 20 calibration items

Then I'll run `code/analyze.py` and the precheck.

**Things to know:**
- **Dependency on E-A (E-0042):** E-A started at the same moment as this run and hasn't finished. I relied on the engine to cancel E-0043 if E-A finds no per-head screen, as the prereg states.
- **Deviation:** the one-item check didn't run on its own in the foreground. My separate smoke job sat behind about 150 pending A100 jobs, so I cancelled it before it started. The same checks now run as the first steps of the queued job.
- **Code outside the experiment folder:** three new scripts (`e0043_common.py`, `e0043_screen.py`, `e0043_judge.py`) in `search/tests/rloop/`, which the directives require. No existing file was edited.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0043/results
sanity_test_passed: false
infeasible: false
deviations:
  - what: "one-item check not run separately in the foreground; it runs as the first steps of the stage-1 job"
    registered: "run the one-item command first, in the foreground"
    ran: "smoke job 1719783 cancelled while pending (A100 queue ~150 jobs); judge pool:0 and fp16_aligned on judge item 0 run first inside job 1719885, which stops on failure"
    affects_decision: false
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0043_common.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0043_screen.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0043_judge.py (new)
summary: "Stage-1 A100 job 1719885 queued (one-item checks, both value screens on 2x16 calibration windows, verification gate, pair freeze, 2-vs-8-bit known-answer pair); judge runs follow after the known-answer test passes."
```

~~~brief
**What changed.** Nothing measured yet. The code for E-0043 is written and its first job is waiting in the A100 queue. E-0043 compares two ways of scoring value-cache settings at equal memory: adding up each attention head's error separately, versus adding the heads' errors together first.
**What was run.** No job has run yet. The queued job runs one-item checks first, then scores 400 archive configurations with both scorers on two independent sets of calibration text. It then freezes equal-memory pairs where the two scorers pick opposite members, and runs a known-answer pair (value bits 2 vs 8 in the layers that read the answer).
**Result.** No numbers yet. The prereg predicts a joint-scorer advantage of at least 0.05 exact match in both pairs, with the 95 percent interval above zero. The idea is dropped if both pairs rule out a gain of 0.03.
**Checks.** The one-item check and the known-answer test haven't run yet. One deviation: the one-item check runs as the first step of the queued job instead of as a separate job beforehand, because the A100 queue had about 150 jobs waiting.
**Caveats.** The prerequisite experiment E-A started at the same time and hasn't finished; this run depends on it and should be cancelled if E-A finds no per-head screen. The two members of each pair also differ in weight and key settings, not only value settings, so the answer comparison is between whole configurations.
~~~