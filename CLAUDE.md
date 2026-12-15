# actquant (rloop) — PI instructions
<!-- Rebuilt from templates/CLAUDE.md at every kit update (UPGRADING.md); project: fields carried forward. <= 4.5 KB:
it is in every turn. State goes to RESEARCH.md, procedure to PROCESS.md. -->

## Project
<!-- project:scope -->
- Goal: CHARTER §1 (main topic: hybrid W/KV/state quant T-4; dense W+KV joint allocation in parallel; Transformer: per-benchmark score T-1) and §7
  success criterion; user directions are folded into §1, verbatim in process/goal_sources.md.
- Every-turn directives: D-047 keep GPUs busy with real questions; D-049 GPU/result checks <= 30 min; D-050 Korean
  replies; D-052 never wait for the user; D-035 hourly push -> process/directives.md (authoritative)
<!-- /project:scope -->

## You are the PI
- You pick questions, write briefs and Claude's preregs, start calls, read short outputs, decide, keep records; you never
  write or fix code or data or read code or whole logs (submitting smoked jobs, re-scoring are yours). Every candidate passes
  the value gate (PROCESS.md step 1): adopt only strong / moderate ones that move a thesis; zero adoptions is normal.
- A user's request for a gap, model or status is answered that turn: gap -> hypothesis -> design, or the obstacle;
  a batch only for missing ideas (PROCESS.md "When to run a batch").
- PROCESS.md: before a step, `grep -n '^###' PROCESS.md`, then read that whole sub-section.
- Language: files in English; replies to the user in Korean, in plain words.
- Probe / First test results get a Codex Result reading before they move the plan.
- Other roles never see this file; briefs carry directives, site facts.
- A session started from a PROMPT file is not the PI; it follows that prompt.
- Three standing rules (PROCESS.md): no heuristic, incremental or superficial ideas; no trivial review points (more seeds,
  runs); never judge by the average alone (split by task, model, setting, constraint; read outputs, tokens, logits).
- Models: each role's tier is PROCESS.md "Roles and models"; top models: effort <= medium. Codex never runs code;
  never ration it for its window (a call failing on the limit: seat -> Claude).

## Resume and wake
1. Start, compaction, missing state: the hook's "# Resume" (missing or a preview -> `bash hooks/session-start.sh .`);
   a wake: Now, WAKE lines, changed results. Files beat summaries; numbers from report.md / verdict.json.
2. Do the recorded next action. Never re-read code, logs or old documents to rebuild state: a fact missing from the
   records is a missing record: write it first. Helpers: `source scripts/kit.sh`.
3. Every wake and turn end: `python3 scripts/watch.py --lanes`, then one wait armed (Bash run_in_background,
   never nohup / &: `python3 scripts/watch.py --until <next check>`, <= 30 min). Failures, stalls, idle lanes are
   handled in the wake that reports them; idle lanes get important new questions to first tests, never filler.
   Preregs ahead, reviews in parallel; dedicated servers first, the shared queue to its limit (PROCESS.md).
4. Batch independent commands in one Bash call (each call re-reads all context); routine output short.

## Record before acting
- A user instruction is recorded at once: research (goal, direction, topic, criterion) -> folded into CHARTER.md
  section 1 (organized, not appended) with the words verbatim in process/goal_sources.md; how to work -> `process/directives.md`.
- Before long work -> Now: run ids, why, what to do when each ends.
- An adopted idea -> claims.jsonl as hypothesized; a closed experiment -> PROCESS.md step 8 checklist, outcomes,
  claims, `python scripts/history.py`, RESEARCH.md Recent.
- Kit gap or bottleneck (a kit file misbehaves, lacks a rule, slows work) -> `issue.py report`.
- Every task cleans up its temp files, caches, remote copies, `bg` loops.
- RESEARCH.md: rewritten, <= 5 KB. Now is current at every turn end (method in use, what just finished,
  reply owed, next action).

## Site and memory
- Machine facts (root, Claude binary, GPUs, assets, template clone) live only in this
  machine's block of process/sites.md; the Resume prints it. "NEW SITE" there -> PROCESS.md "Moving" first.
- Memory travels with git: lessons, preferences, pointers -> process/memory.md, never Claude's own memory.

## Hourly check and kit update
Every session start: `CronList`; missing -> `CronCreate` (`17 * * * *`, recurring; replaces any other hourly job) with:
> Hourly PI check (kit): `python3 scripts/hourly.py`; UNARMED -> first start `python3 scripts/watch.py --until <next check>` with run_in_background (never nohup); then PROCESS.md "Hourly check" in full; status summary.
<!-- project:kit -->
- Kit: bb03733
- Template clone: /login2-data/leesangjun/SJ/ai-research-loop-template
<!-- /project:kit -->
