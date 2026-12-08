# E-0026 exec report — infeasible as written

**Question.** At a matched 5.155 GiB, does the cache-lean minus weight-lean exact-match gap change when the gold record appears twice?

**Outcome.** The prereg's arm rule cannot be run. No full run was started, so there are no results. The one-item smoke check ran through the job command (`results/jobs/20261204-095028_ed1d4e_cpu_job.log`). The input check passed (`[t14] inputs ok`). The run then stopped while building the arms.

**What was done.** The probe `tests/rloop/t14_redund.py` did not exist; that was the cause of the earlier rc=2. I wrote it as a new file, adapted from `e0012_shuffle.py` and `e0013_frame.py`. It has a UUID record generator, three conditions (S_early, S_late, R), greedy decoding of up to 48 tokens, teacher-forced gold-span log-probability, a parser, `--arm fp16|W_lean|KVq_lean|all` and `--check-inputs`.

**Why it is infeasible.** Memory computed with `e0013_frame.memory()` at 16,384 tokens, cap 5.155 GiB (5,535,139,102 bytes). All weights are at one bit width, all layers, K and V at group 128, no pruning. These numbers came from a direct CPU call, and I did not save them to a file under `results/`.

| K/V bits | weights 2-bit | weights 3-bit | weights 4-bit |
|---|---|---|---|
| 4 (W_lean) | 4.759 GiB | 5.568 GiB | 6.377 GiB |
| 2 (KVq_lean) | 4.480 GiB | 5.289 GiB | 6.098 GiB |

The prereg says both lean arms start with all layers at 3-bit weights and raise some to 4-bit. The all-3-bit base is already above the cap for both arms (5.568 and 5.289 GiB), so the arms cannot be built, and the script's "all-3-bit base exceeds cap" assertion fired.

**Exact change that would fix it.** Start both lean arms from all-2-bit weights and raise whole layers from 2 to 3 bits at evenly spaced indices, as far as the cap allows. One layer costs about 0.0225 GiB, so the 0.05 GiB band is reachable. The expected result is about 17 layers at 3-bit for W_lean (about 5.14 GiB) and about 30 layers for KVq_lean (about 5.15 GiB). Both numbers are my estimates and were not run through the script. Because 2-bit weights are much lower quality than the 3→4 design assumed, the PI should confirm that this is the intended comparison. After that change, the probe needs only its weight-bit constants (3→2 base, 4→3 raised) edited.

**Deviations.** None executed. No results, `metrics.json` or figures exist.

**Changed files outside the experiment.** `search/tests/rloop/t14_redund.py` (new).
