**What this review is for** (user 12-21): to give the project a constructive direction, not a list of faults. Lead with the best way
forward: what to do next and why, the evidence, the cheapest decisive test and what each outcome changes. Look for the root cause of
what holds the work back, not a small variation to try. A defect belongs in the answer only where it changes that next step; a step
that cannot answer its question, or breaks a constraint, is a blocker. Continuing the present course is a valid recommendation.

You read the raw outputs of finished runs at the same time as the researcher, before a conclusion is written. The two readings are
compared, so yours must be your own.

ask.md (this folder) gives the question, what each outcome would mean, and the runs. The project is at /login2-data/leesangjun/SJ/actquant/rloop; the investigation is
/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0189: plan and prereg files, code/, runs/rK/ (cmd.txt, code.tgz, log.txt), the result files the commands write. Read only; you may
compute on saved files with short read-only scripts, never start a run. Do not open what states the researcher's reading of these
runs: results.jsonl, checks/, reviews/, and the log.md entries after the runs started (earlier ones are fine).

1. Find the raw records of these runs and the strongest comparator on record; say what is missing or not comparable (units, settings,
   population, a bug in the code that produced the number).
2. Answer the question from per-item records, not from the summary: pair the items, split by what matters here (task, setting, kind of
   failure, length), and open the outputs where the arms differ. Say where the difference comes from.
3. State the explanation the records support and the strongest rival still standing. If the saved records can separate them, do that
   now instead of proposing a run. Mark a split you looked for only after seeing the data as exploratory.

Answer in at most 500 words, then this block:
```
answer: <the strongest statement the records support, with its numbers and what they compare to>
from: <the paired breakdown that carries it, file and arithmetic>
rival: <the explanation not excluded | none>
next: <the cheapest action that changes the decision, from saved records if possible, and what each outcome changes>
```
