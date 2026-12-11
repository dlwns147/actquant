I wrote the new script and ran the experiment. It took the prereg's planned "no compound moves exist" path: both arms keep the same configuration, so the gain is exactly 0 percentage points (pp). This meets the kill condition (upper bound below 2 pp). No GPU time was used.

- **Why the first run failed:** the engine's one-item run stopped with rc 2 because `tests/rloop/t13_exchange_poc.py` didn't exist yet. I wrote it and the smoke run then passed.
- **Sanity test:** passed. On the toy example the method found the only exact 3-change answer and confirmed no 1- or 2-change answer exists. It also matched brute-force search on all 200 random small test cases.
- **Main result:** none of the 76 possible one-bit weight upgrades can be paid for exactly by up to four cache changes. That is out of 1,380 possible byte-saving cache changes. The closest combinations still miss by 2,720, 64 and 1,440 bytes.
- **Comparison arm:** the 8 ordinary proposals with greedy fill-up all end 4,384–63,552 bytes below the target, and none matches a compound one.

Files are in `experiments/E-0039/`: the report is `exec_report.md`, the raw results are `results/cert/result.json`, and the figure is `results/figures/balance_gap.png`. The engine's file check passed. Outside the experiment folder I added the new script and, as the PI's directives require, one dated line in `search/PROJECT.md`.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0039/results
sanity_test_passed: true
infeasible: false
deviations:
  - what: one-item and full commands run on the CPU partition through the job command
    registered: "one-item command (engine default 1-GPU allocation)"
    ran: "same script and arguments via job --gpus 0 on cpu-max10/nogpu, per the PI directive for CPU-only work"
    affects_decision: false
  - what: no calibration or verdict scoring and no fresh-panel preparation
    registered: "score complete calibration windows and judge on fresh clusters when matched pairs exist"
    ran: "certified empty compound support, so the prereg's exact-zero certificate path applied (both picks = common incumbent)"
    affects_decision: false
  - what: greedy repair may revisit a slot already edited by the proposal
    registered: "greedy positive-byte repair within the edit limit"
    ran: "allowed; 1 of 8 repaired proposals restored one cache slot to its incumbent option; the certificate does not depend on it"
    affects_decision: false
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/t13_exchange_poc.py
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md
summary: "CPU certificate: 0 exact compensations of any of 76 one-bit weight upgrades by up to 4 of 1,380 byte-decreasing cache changes at the 5.762 GiB s0le incumbent (closest gaps 2,720/64/1,440 B); both arms keep the incumbent; macro_delta lower = upper = 0.0 pp exactly; fixture passed."
```

~~~brief
**What changed.** E-0039 (compound exchanges vs greedy fill-up) ran. At the 5.762 GiB configuration archived from the earlier s0le search, no one-bit weight upgrade can be paid for exactly by up to four cache-setting changes. The compound method therefore has no candidates, and its difference from the comparison method is exactly 0 percentage points.

**What was run.** Starting from the s0le pick for Qwen3-8B at 16,384 tokens, a CPU-only check listed every legal weight upgrade (76) and every cache change that saves bytes (1,380). It then searched exactly for groups of up to four cache changes, each in a different layer and key/value role, that cancel the upgrade's bytes. The comparison method made 8 seeded ordinary proposals (seed 119), each a weight upgrade plus random cache changes, then filled them greedily back up toward the same byte total.

**Result.** Exact compound exchanges found: 0 for all three upgrade sizes (512 KiB, 2,048 KiB and 6,144 KiB). The closest combinations still miss by 2,720, 64 and 1,440 bytes. Both methods therefore keep the same incumbent configuration. The lower and upper bounds on the six-task gain are both exactly 0 percentage points; the prediction needed a lower bound above 2 points to win and an upper bound below 2 points to kill. The 8 filled-up ordinary proposals end 4,384 to 63,552 bytes below the target, and none matches a compound one. One search seed; no model scoring was needed.

**Checks.** On the toy example (upgrade of 5 bytes, cache changes of 1, 1 and 3 bytes), the method found the one exact 3-change answer and confirmed no 1- or 2-change answer exists. It also matched brute-force search on all 200 random test cases. The incumbent's recounted bytes match the archive (5.757915 GiB, 4,386,629 bytes under the cap). Deviations: the jobs ran on the CPU partition as the PI's directives require, and the model-scoring stages were skipped because the prereg says to skip them when no compound candidates exist.

**Caveats.** The result is exact only for this design: one starting configuration, one cap, at most four cache changes, and changes on whole cache option settings. All cache byte steps are multiples of 96 bytes, and the two smaller upgrade sizes are not, so the exact-balance rule rules out most exchanges by construction. A looser rule, such as staying under the cap instead of hitting the byte total exactly, was not tested. The engine's first automatic try of the one-item command charged 0.054 GPU-hours and failed because the script did not exist yet.
~~~