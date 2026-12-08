I fixed the one blocking issue from the audit: the memory figure now plots all four memory accountings for both arms. Only the figure was regenerated. No experiment job was rerun and no reported number changed.

**What I changed:**
- **Figure script.** The old loop in `code/figs.py` dropped the inv_freq-only and KIVI word-packing curves for `s0le`. The script now draws two side-by-side panels with shared axes: the knapsack on the left, `s0le` on the right. Each panel shows all four accountings in the same colours and line styles. The target budgets (5.155 and 5.762 GiB) are shaded.
- **The violation the audit asked to name.** At 5.762 GiB, KIVI word packing puts both arms over the cap, so that accounting changes the baseline's eligibility too, not just the knapsack's. Both panels label the excess at that budget:

  | Arm | Over the cap by |
  |---|---|
  | knapsack | 20,660,443 bytes |
  | `s0le` | 5,296,603 bytes |

- **Caption.** I rewrote the `memory_slack.png` entry in `results/figures.yaml`. It names this shared violation and lists every clipped point: all accountings at 6.368 GiB, plus `s0le`'s inv_freq-only point at 5.559 GiB. It now describes the `s0le` curves too:
  - Under KIVI word packing, `s0le` is over the cap at 4.953, 5.762, 5.964 and 6.165 GiB, by 1.8–6.9 MiB.
  - Under the rotary-cache recount, `s0le` is over only at 4.548 GiB.
- **Report.** `exec_report.md` has a new round-2 section describing this fix. I checked the numbers in the new caption and section against `results/full/memory.csv` and looked at the figure (PNG, 112 KB).
- **Commands.** The fix used only `python3 code/figs.py`, plotting from the unchanged round-1 outputs. It is CPU-only, took seconds, and did not go through the job command.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0010/results
sanity_test_passed: true
deviations: []
changed_files_outside_experiment: []
summary: "Audit round-2 fix: memory_slack.png now plots all four accountings for both arms in aligned panels and names the shared 5.762 GiB KIVI-word cap violation (knapsack +20,660,443 B, s0le +5,296,603 B); no experiment rerun, no numbers changed."
```

~~~brief
**What changed.** The memory figure for E-0010 (whether the knapsack's memory is miscounted, and which arm fits its budget) now shows all four memory accountings for both arms. Before, it hid that the strictest accounting puts the `s0le` baseline over its budget at the 5.762 GiB target as well, by 5,296,603 bytes, next to the knapsack's 20,660,443 bytes.

**What was run.** Only the figure script was rerun, on the unchanged raw results from the previous round. The figure now has two side-by-side panels with the same axes, knapsack on the left and `s0le` on the right. Each panel shows bytes above or below the budget cap under four accountings:
- the project's own formula, which the selection used;
- a recount that keeps the stored rotary-position table;
- a recount that stores only the rotary frequency vector;
- that last recount plus KIVI-style packing of whole codes into 32-bit words.

**Result.** No number changed. The two registered outcomes are as before:
- The six-task minus eight-family difference covers zero at both targets, so the count is 2, against a prediction of more than 1.
- The number of memory discrepancies above 0.5% of the budget that change eligibility or reverse the order is 0, against a prediction of more than 0.

Under the word-packing accounting, the knapsack is over the cap at 8 of 10 budgets and `s0le` at 4 of 10. Both arms are over at 5.762 GiB.

**Checks.** The known-answer checks from the previous round still pass and nothing was recomputed. I checked the new caption's numbers against the raw memory table. There are no deviations from the prereg.

**Caveats.** None of the four accountings matches the runtime memory layout. Weights are not packed at runtime, and the KIVI sink and residual buffers are not modelled. So whether either arm actually fits its budget is still unknown.
~~~