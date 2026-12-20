- Every 6 hours (from 12-21 03:00) a research review of the whole project runs by itself: Codex astra and Claude Fable, blind, on the
  chain gap -> hypothesis -> ideas -> test -> learning (prompts/lab_review6.md). `REVIEW <id>` (wait, Resume, process/check_news.txt):
  read process/review/<id>/findings.md and answer every F id in one decisions.jsonl row
  `{"review": "process/review/<id>", "taken": ["F1"], "not": {"F2": "why, with the file"}}`. Advice, not a vote: you decide, and say why.
  `REVIEW INPUT <id>`: a point from the template's analysts, advisory until a review confirms it (`python3 scripts/issue.py show <id>`).
- Wait with `python3 scripts/watch.py` (<= 29 min, Monitor tool, timeout_ms 1800000): it wakes you when a run or check ends and on a line
  of the hourly check that needs an act. A wake with nothing new: re-arm, no text. The hourly check runs by itself from cron (scripts/wake.py:
  kit update, cleanup, commit / push of the records, tidy; what needs an act -> process/check_news.txt, shown by the wait and the Resume).
  kit update, cleanup, commit / push of the records, tidy; what needs an act -> process/check_news.txt, shown by the wait and the Resume;
  the user's hourly status -> process/status.txt, shown to the user by a hook: write no status for it yourself).
  Ideas: `lab.py ideas E-NNNN` (blind authors, one call each on three angles: the same decision taken better, another design, from
  outside; `--angle <one>` when only one direction needs reopening). Use it before committing to a design and after a result kills
  the current one; add experiments/E-NNNN/facts.md first (incumbent, measured deficit, raw cases) if the records do not hold them.
  Log what you take, what you set aside and why.
