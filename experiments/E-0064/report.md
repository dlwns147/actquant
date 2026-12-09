status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0064

## Milestones
- [x] code written (code/: env.sh, arms.py, items.py, scorer.py, run_eval.py, aggregate.py, ids_check.py, sanity.py,
  test_scorer.py, test_aggregate.py, job.sh, smoke.sh, launch.sh, finalize.sh)
- [x] sanity test PASS (results/smoke/sanity.json, ids_check.json, smoke.md)
- [ ] smoke through the production scorer (2 train items x 6 arms x 2 models) — running, code hash f652d3bd28020e2c
- [ ] full run launched (run ids in jobs.jsonl)
- [ ] done

## Calls
- 2026-12-09 exec_1 (build round): in progress.
