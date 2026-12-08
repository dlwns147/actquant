**What changed.** Nothing about the results; this round fixed the evidence trail. The runtime logs the auditor could not see now reach it. An extra compute allocation is documented from scheduler status snapshots taken at the time, but what it produced cannot be checked. The claim that the archived inputs are identical to the new ones is narrowed to the questions where that is actually shown.

**What was run.** One CPU-only job (no GPU, 72 seconds), plus a small extraction run on the login node. Together they:
- copy the logs;
- check each log's time stamps against the compute records;
- rebuild the timeline of the requeued reference run;
- tabulate, for each model variant and label map, how many questions have inputs shown identical to the archived generation run;
- report the "best constant class offset" ceiling comparisons with both ends of their uncertainty brackets.

No model was rerun.

**Result.** All previously reported numbers are unchanged. Examples:
- Held-out residual accuracy at 5.155 GiB, original map: +0.120, 90% interval [0.063, 0.154], 175 questions, one model per arm. The prediction was within ±0.02.
- The 5.155 GiB knapsack still fails the registered 95% agreement check between its generated and best-scored answers on label maps 0–2 (0.926, 0.909 and 0.937).

Inputs shown identical to the archived generation run:
- all 175 questions on the original label map, for every model variant;
- only 63–68 of 175 questions on each renamed map.

With both ends of the brackets reported, the knapsack's optimal-offset ceiling beats the uncompressed reference's ceiling by 0.074–0.097 accuracy at 5.155 GiB and 0.069–0.103 at 5.762 GiB. These are in-sample numbers with no interval.

**Checks.**
- Every completed job's log time stamps match its recorded run time to the second.
- The known-answer tests and the archived-accuracy reproduction passed in earlier rounds and were not affected.
- Compute was about 3.57 GPU-hours, against a registered cap of 3.0. At most 3.92 if two unobserved scheduler windows were also used.

**Caveats.**
- The overrun comes from a scheduler requeue that the job wrapper did not record. That first allocation is backed only by status snapshots; its output cannot be checked.
- On the renamed label maps, most questions have no historical input hash. Identity there rests on matching gold labels and identical code.
- The archive did not keep the generated tokens, only the parsed answer.

_E-0002 executed by claude. Codex audit: FAILED after 3 round(s); compute 1.57 GPU-h (measured). Interpretation happens in S8._
