# PI note (12-09, before launch_2): scoring path
scripts/score.py cannot score this prereg as written: every decision row is one aggregate unit "all" (score.py flags
one-unit rows on the full-results path -> invalid) and with zero eligible events the bound rows are undefined (score.py
-> hold, the prereg -> kill on eligible_events). The PI decision: the verdict is read from results/registered_verdict.json
(code/aggregate.py applies the locked prereg rows as written); score.py's output is kept beside it and its difference is
reported. The pre-launch check and the audit judge registered_verdict.json against the prereg. Kit gap filed
(process/kit_issues_pending.md).
