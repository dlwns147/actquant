E-0043 stopped at its known-answer test, which failed, so no judge items were scored and there are no prediction-vs-result numbers. The failure isn't a code bug: the experiment can't run as registered.

**What happened.** The stage-1 job (Slurm 1719885, rc 0, 1.29 GPU-h) finished:
- **One-item checks:** passed, with every field the prereg expects produced.
- **Screens:** both screens were computed on two independent calibration draws, and their self-checks passed.
- **Verification gate:** found 9 layers that read the answer (13, 19–24, 28, 29).
- **Pairs:** frozen before any judge item.

**Known-answer test** (`results/sanity_summary.json`, 100 calibration items, one run per arm):
- Exact match was 0.92 with 8-bit value cache in the answer-reading layers and 0.90 with 2-bit, a gap of +0.02 (95% interval −0.02 to 0.06). The prereg needed at least 0.20, minus a 0.05 tolerance.
- The bit setting is applied correctly: the value error on the gold rows is 0.248 at 2 bits vs 7.8e-5 at 8 bits.
- The gold-vs-rival logit margin does respond: 3.589 vs 3.859, with the 8-bit arm higher on 59% of items. Exact match on this lookup task barely reacts to value precision.

**Only one eligible pair.** At 5.762 GiB one pair was frozen (pool configs 256 and 225). At 5.155 GiB none of the 5 disagreeing pairs differs in value settings on a layer that reads the answer, so the "both pairs" win rows can't be met.

**What would fix it:** a judge task whose exact match actually responds to value-cache error, checked on a pilot before setting a threshold, or the logit margin as the primary readout. The 5.155 GiB cap falls under the prereg's "no eligible pair" outcome.

I didn't run the judge runs or the alignment arm (except its one-item check), so `metrics.json` was not written and the precheck was not run.

`jobs.jsonl` records my cancelled smoke job 1719783 as rc 0 with 0.33 GPU-h. It has no log and no output, so that figure is probably the time it spent waiting in the queue, not GPU use.

```exec-report
status: failed
gpu_h_used: 1.29
results_dir: experiments/E-0043/results
sanity_test_passed: false
infeasible: true
deviations:
  - what: "one-item check ran inside the stage-1 job, not as a separate foreground job"
    registered: "run the one-item command first, in the foreground"
    ran: "judge pool:0 and fp16_aligned on judge item 0 as the first steps of job 1719885 (A100 queue ~150 pending); smoke job 1719783 cancelled while pending, but jobs.jsonl still lists it as rc 0, 0.33 GPU-h"
    affects_decision: false
  - what: "screen granularity"
    registered: "record A_h, dV, W_O^h; S_indep / S_joint per config"
    ran: "per-layer, per-value-option tables with FP16 attention on 2 x 16 wikitext-2 windows of 16,384 tokens, summed over layers per config"
    affects_decision: false
  - what: "experiment stopped after the known-answer test failed"
    registered: "2 frozen pairs x 400-600 judge items; alignment arm on 100 items"
    ran: "no judge items; 1 eligible pair (5.762 GiB), 0 at 5.155 GiB"
    affects_decision: true
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0043_common.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0043_screen.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0043_judge.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md (one dated pointer line)
summary: "Known-answer test failed: 8-bit vs 2-bit value cache in the 9 read layers gives lookup EM 0.92 vs 0.90 (+0.02, CI -0.02..0.06, 100 items; required >= 0.20) although gold-row value error is 7.8e-5 vs 0.248; only 1 eligible disagreeing pair (5.762 GiB, none at 5.155); judge not run."
```

~~~brief
**What changed.** E-0043 (joint versus independent-head value screen) cannot run as registered. On fresh 16K-token lookup prompts, cutting the value cache from 8 to 2 bits in the 9 layers that read the answer changes exact match only from 0.92 to 0.90 (100 items). The preregistered known-answer test needed a gap of at least 0.20.
**What was run.** Both value-error screens were computed on the full-precision Qwen3-8B. They differ in whether the heads that share a cached value row are scored separately or together. The text was two independent sets of 16 public wikitext windows, and the 400 highest-memory archive configurations near the 5.155 and 5.762 GiB caps were scored. A check on 20 calibration lookup items found 9 layers that attend strongly to the answer record. Equal-memory pairs where the two screens disagree were then frozen. Last, a known-answer pair (2-bit versus 8-bit value cache in the answer-reading layers) was scored on 100 calibration lookup items.
**Result.** No prediction could be tested. The known-answer gap was +0.02 exact match (95 percent interval −0.02 to 0.06) against the required 0.20. The value error on the gold rows was 0.248 at 2 bits versus 0.000078 at 8 bits, so the bits were applied. The mean gold-versus-rival logit margin rose from 3.589 to 3.859. Only one eligible disagreeing pair exists, at 5.762 GiB. At 5.155 GiB the 5 disagreeing pairs differ only in layers that do not read the answer.
**Checks.** The one-item checks passed and the screen self-checks passed (error falls with bits; the joint value stays between 0 and 4 times the independent value). The known-answer test failed. Deviations: the one-item check ran inside the main job because of the queue, and the screens are per-layer tables computed on the full-precision model.
**Caveats.** The known-answer test used one base configuration, one decoding run and 100 items. The base already uses 2-bit value cache in most other layers. A cancelled job is still billed at 0.33 GPU-hours in the job log. A redesign needs a judge whose exact match responds to value error, or the logit margin as the primary measure.
~~~