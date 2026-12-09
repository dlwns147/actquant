status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0070

Smoke in progress (exec_1). Details are filled in at each milestone.

## Milestones
- [x] code written: code/{env.sh, job.sh, run70.py, clock.py, panel.py, aggregate.py, test_labels.py, known_answer.py,
  sanity.py, repro69.py, awqgptq61.py (verbatim E-0068 copy), launch.sh, finalize.sh}
- [x] clock (results/clock.json): h(2B) = 124.0, h(4B) = 59.5 tokens; D = 5376 for both
- [x] panel frozen (results/panel.json): 145 PG-19 + 200 FreeLaw (min 10,497 tokens)
- [x] W3 layer-0 calibration, 2B and 4B (results/qweights/)
- [x] label unit tests (19/19) and known-answer contrast (3/3) pass
- [ ] sanity: E-0069 reproduction (running)
- [ ] smoke through the production scorer (running)
- [ ] full run launched (by the PI after the pre-launch check)
- [ ] done

## Calls

## Breakdown and outputs

## Deviations from the prereg

## Problems / what a fix round needs

## Cleanup
