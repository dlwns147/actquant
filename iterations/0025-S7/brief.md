**What changed.** Both problems the audit raised for E-0012 (the shuffle-agreement test of claim C-0042: does a configuration's ranking follow how often its answers stay the same when the order of examples is changed?) are fixed, and no result changed. The registered metric is still 1 of 4 budgets, against a prediction of 4.

**What was run.** One CPU-only job (no GPU, 50 seconds) did two things. It rechecked each of the ten earlier GPU job logs against the job ledger, the archived configuration row each job loaded, and the raw output it wrote. It then re-ran the unchanged analysis with a fixed figure.

**Result.**
- **Logs:** all ten logs were in the results folder all along, and all ten are consistent with the ledger.
  - The first smoke test failed as recorded: one answer word, "falcon", splits into two tokens. It stopped before decoding anything and wrote no output.
  - The second smoke test decoded 2 prompts.
  - Each of the 8 production runs (the knapsack configuration and the s0le configuration at 4.548, 5.155, 5.357 and 5.762 GiB) loaded the intended configuration within its memory budget and decoded all 201 prompts.
- **Figure:** it now starts at 0, so bar heights are proportional to the values. For example, at 5.357 GiB the agreement bars are 0.902 (knapsack) and 0.767 (s0le).
- **Statistics:** summary, metrics and per-prompt tables are byte-identical to the earlier versions.

**Checks.**
- The reconciliation check passed for all 10 jobs, and the original known-answer tests are unchanged.
- There is no deviation from the preregistration beyond the axis fix and the added log copies and check.

**Caveats.**
- My best guess is that the auditor's copy of the folder left out .log files, but this is not confirmed. Plain-text copies were added so the logs can be checked either way.
- Some logs end with a harmless docker cleanup message ("rw layer snapshot not found"), printed after the run had finished.

_E-0012 executed by claude. Codex audit: PASSED after 2 round(s); compute 1.36 GPU-h (measured). Interpretation happens in S8._
