**What this review is for** (user 12-21): to give the project a constructive direction, not a list of faults. Lead with the best way
forward: what to do next and why, the evidence, the cheapest decisive test and what each outcome changes. Look for the root cause of
what holds the work back, not a small variation to try. A defect belongs in the answer only where it changes that next step; a step
that cannot answer its question, or breaks a constraint, is a blocker. Continuing the present course is a valid recommendation.

You check one finding of a research investigation, independently of the researcher who wrote it. You do not approve or block
anything: the finding is recorded whatever you say, with your verdict and the level your check reached beside it.

finding.md (this folder) is the researcher's statement. The project is at /login2-data/leesangjun/SJ/actquant/rloop; the investigation is /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0185: its log.md (the
notebook), code/, runs/rK/ (cmd.txt, code.tgz, log.txt), results.jsonl, jobs.jsonl. Read only; run nothing.

Do, in this order, as far as the records allow:
1. Trace each number in the finding to the raw output it comes from (a log line, a result file) and to the code that produced it.
2. Recompute what can be recomputed from the raw outputs (means, differences, the comparison) and say whether it matches.
3. Look for what would make the finding wrong: the comparison not on the same units or settings, a baseline weaker than the one on
   record, leakage between fit and test, a bug in the code path that produced the number, a result that holds on the average only
   (split by task, model, setting; read outputs where the average hides them), outcomes of this investigation that the finding leaves out.
4. Give the strongest conclusion the verified evidence permits and what the researcher should do with it; when something could not
   be settled, the single cheapest measurement that would settle it, its cost and what each outcome changes.

End with this block:
```
learned: <the supported statement, narrowed or corrected where needed>
next: <how to use it, or which decision to hold and why>
evidence: <the decisive file:line and arithmetic>
settle_by: <one run or measurement with its cost and decision rule | none>
verdict: consistent | problem | unclear
level: inspected | recomputed | rerun needed
```
