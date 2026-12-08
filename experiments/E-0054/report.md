status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0054
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

## Milestones
- [x] code written: code/{env.sh,sanity.py,smoke.sh,pace_ppl.py,trace_nll.py,finalize.py,finalize.sh,launch.sh,port_hybridquant.patch,configs/*.yaml}; repos cloned to /SSD/actquant_rloop/E-0054/{hybridquant@5032cac,StateQuant@71d6db6}
- [x] sanity test: identity quantizers equal BF16 exactly on 2B and 4B (max |logit diff| 0.0, prefill + 32 greedy decode steps); hybridquant hook coverage PASS (results/smoke/sanity_*.jsonl). BF16 GSM8K 4B within 0.05 of 0.600: full run only (smoke n=5)
- [ ] smoke through the production scorer (1-2 units; per_unit.jsonl written; score.py runs)
- [ ] full run launched (run ids in jobs.jsonl)
- [ ] done (results/per_unit.jsonl complete; `python scripts/score.py` output saved as verdict.json)

## Calls
<!-- one line per executor call: date · what it did · files changed -->

## Breakdown and outputs
<!-- score.py per-level table (every Breakdown factor); failure types counted in the outputs; 2-3 quoted examples per
arm (a win, a loss) with their signals -->

## Deviations from the prereg
<!-- each: what, registered, ran, does it change what the win / kill rows compare -->

## Problems / what a fix round needs
- (in progress) smoke E-0054-smoke-4b / -2b running on GPUs 3 / 4

## Cleanup
<!-- deleted (paths, size); left on purpose (path, why) -->
