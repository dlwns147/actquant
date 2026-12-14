# Research process (session mode)

One Claude session, the **PI**, runs a project. Fresh model calls do the work around it:
- Claude executors implement and run experiments.
- Two scouts propose questions blind to each other; both start from the recent literature, on rotating areas.
- Both models run the value gate, which tries to retire each question before it gets an id.
- The two models take turns as the author of preregs; the other model reviews them.
- Read-only reviews and audits go to the model that did not write what is judged.

There is no engine and no orchestration code: the flow is this procedure plus the records below. The only scripts are
helpers that make no decision: `scripts/score.py`, `scripts/packet.py`, `scripts/history.py`,
`scripts/literature.py`, `scripts/issue.py`. The old engine is in the template's `reference/engine/`, for reference
only. Incident evidence behind the rules: the template repo's docs/PROCESS_history.md.

## Contents
Grep `^##` for this map. Sections and what they cover:
- The three standing rules
- Roles and models
- Records
- Setup (once per project)
  - Shell helpers and model calls
- The loop
  - The wait (watch.py)
  - What to read on a wake
  - On every wake; Hourly check
  - Jobs: fill end lines
  - GPU lanes: ready buffer, where GPU work runs, the idle order
- One idea, end to end
  - 1. Questions
  - Step 1: Theses and user directions
  - Step 1: Frontier and choosing a batch's areas
  - Step 1: When to run a batch; budget and cycle time
  - Step 1: Inputs the scouts get
  - Step 1: Run the scout batch
  - Step 1: Value gate
  - Step 1: Pre-gate attack
  - Step 1: Apply the gate verdicts (adopt / repair)
  - Step 1: Repair by the author
  - Step 1: Re-gate after a repair
  - Step 1: After the last repair: accept_if, Design route
  - Step 1: Record dispositions and adopted claims
  - Step 1: Continuations and PARK
  - Step 1: PI leads and candidates
  - Step 1: Calibration and trial measure
  - 2. New experiment
  - 3. Review
  - Step 3: Before review 1 (decision table, sample size)
  - Step 3: Run a review
  - Step 3: Answer a review
  - Step 3: Probe
  - Step 3: Round cap
  - Step 3: Cross-review
  - 4. Fix check, then Lock
  - 5. Execute
  - Step 5: Who executes
  - Step 5: Executor model tier
  - Step 5: Write the brief and start the executor
  - Step 5: Act on report status; pre-launch check
  - Step 5: Pre-launch check
  - 6. Score
  - 7. Audit
  - 7b. Setup correction
  - 8. Close
  - Step 8: Portfolio
  - Step 8: Decision review
- Project track (advancing the project, not only finding gaps)
- Moving to another site (machine, container, or a session elsewhere)
- Context
- Keeping up with the kit
- Problems with the kit itself

## The three standing rules
Every prompt that proposes carries the first, every prompt that reviews carries the second, every prompt that runs,
reviews or audits an experiment carries the third, word for word (the PI follows all three; `tests/test_kit.py`
checks the prompts):

**Proposal rule.** Never propose heuristic, incremental or superficial ideas (an easy test of an important question is welcome): a knob, threshold, prompt or
pipeline tweak; a subset, stratum or variant of an earlier question; a re-measurement, more seeds or a larger run; an
association read as a mechanism; a peripheral application. Propose only questions whose answer would change what the
field believes or does. A method is not a tweak when its design follows from an established mechanism or a published
failure and it is tested against the strongest existing method at matched cost.

**Review rule.** Never make trivial review points: more seeds, samples, units or runs, replication, "more analysis",
extra baselines that stand for no rival account, robustness or wording no decision depends on, housekeeping. Criticize
hard on what could change the verdict or the value of the research.

**Analysis rule.** Never judge a result by its average alone. Break every metric down by task, model, setting and
constraint (each factor the design varies), and read more than the score: the generated outputs (tokens, lengths,
failure types, real examples) and the model's signals (logits, margins, probabilities) wherever the run can record
them. A claim holds only where the breakdown supports it; say where it fails.

## Roles and models

| Role | Who | Model / effort | Reads | Writes |
|---|---|---|---|---|
| PI | the interactive Claude Code session | the session's model | records, short outputs | records, preregs, briefs |
| Scouts | `cx` and `cl` (below), read-only, two stages (the second resumes the first); sources and areas rotate every batch | Codex stage 1 gpt-6.2-sol / medium (`cxm`), stage 2 also sol / medium (`cxmr`; user 12-13: astra in stage 2 plus the gates would fill the Codex window); Opus / medium, $5 cap (repairs: sol / Sonnet medium) | stage 1: the charter + one source (literature slice or observations); stage 2: the other source; never the claims or theses | `scouts/<batch>/codex.md`, `claude.md`, `roles.txt` |
| Value gate | both, `cx` and `cl`, fresh calls, blind to each other (re-gates resume: `cxr` / `clr`) | Codex gpt-6.3-astra / medium; Claude Opus / medium | anonymous candidates + theses + records | `scouts/<batch>/gate_codex.md`, `gate_claude.md` |
| Prereg author | step 2, **Author**: the model whose scout proposed the candidate; otherwise Codex for odd E numbers, Claude for even (user 12-13). Claude = the PI; Codex = `cxm` / `cxmr` on its own author thread, the PI saves its block verbatim | Codex gpt-6.2-sol / medium | the claim, gate lines, records | `experiments/E/prereg.md` (via the PI) |
| Reviewer, fix check | the model that did not author the prereg, read-only | Codex: sol medium (`cxm`), fix check sol low (`cxl`); Claude: Sonnet (`cls`) | a review packet | `experiments/E/review_N.md`, `fixcheck_N.md` |
| Executor | `claude -p`, a fresh call per brief | three tiers, step 5: Sonnet / low (no code), Sonnet / medium, Opus / medium only with the brief's reason line; $ cap per call (PI sets) | its brief, the prereg and the code it names | code/, results/, jobs.jsonl, report.md |
| Auditor | `codex exec`, read-only, blind (the executor is a Claude) | gpt-6.3-astra / medium for the full-run audit of a scored verdict whose analysis code is new; gpt-6.2-sol / medium (`cxm`) for a verdict from an analyzer an astra audit already passed (same commit, other setting), other audits and re-audits (user 12-13) | an audit packet (no report, no PI notes) | `experiments/E/audit_N.md` |

**Effort cap: medium.**
- Every Claude and Codex call runs at effort medium or lower, ad hoc ones included (a user-requested survey, a one-off
  review or cross-review, a script that calls `codex exec` or `claude -p`). Never high / xhigh / max.
- Mechanical calls (launch checks, decision reviews) run at low.
- The PI session too: `effortLevel: "medium"` in `.claude/settings.json` (templates/claude_settings.json).
- Codex never runs code or experiments.
- Claude calls start with `--setting-sources user`: they never load the project's CLAUDE.md or its hook, so everything
  they need (directives in their scope, site notes, GPUs) goes into their brief.

## Records

| File | Who writes, when | Size |
|---|---|---|
| `CHARTER.md` | the user; the PI folds research the user asks for later ("also consider X", a new goal, area, priority or criterion) into section 1 at once (organized: main goal / areas / how work is chosen / rules), the words verbatim and dated in `process/goal_sources.md`, with a Changes line | |
| `process/goal_sources.md` | PI: the user's research directions verbatim, dated, with ids (templates/goal_sources.md); never edited (a log). CHARTER section 1 is the one current version: each new direction is folded in at once; only the affected clauses are rewritten (not appended), each citing its governing ids (`G-n, replaces G-m`), with the date, old ids, new ids and the change in process/CHANGELOG.md; a PI inference is never written as a user requirement without the user's confirmation | |
| `CLAUDE.md` | built from `templates/CLAUDE.md` (kit sections + `project:` fields); rebuilt at every kit update | <= 4.5 KB (kit part ~3.8 KB) |
| `RESEARCH.md` | PI, rewritten after every decision (Queue reconciled with finished work and current directives, superseded lines archived; `watch.py --lanes` warns above 5 KB): **Now** (the method in use, what runs with run ids and assigned GPUs, what to do when each ends, what just finished, any reply owed, what will wake you, next action) / Standing / Queue / Recent (last 10) | <= 5 KB |
| `process/directives.md` | PI, **before** acting on any user instruction about how to work (process, reporting, resources, call rules; research content goes to CHARTER.md); rules below the table | active <= 3 KB |
| `process/sites.md` | PI: one block per machine / container the project runs on (root, Claude binary, compute and our GPUs, assets, template clone, site notes, probe; templates/sites.md); the hook prints this machine's block | |
| `process/memory.md` | PI: the project's memory (lessons, user preferences on how to work, pointers), one line each; travels with git and is printed in every Resume; Claude's own auto-memory is never used for the project (it stays on one machine and folder) | <= 3 KB |
| `process/methods.md` | PI, at every close that supports a claim: the method it enables or why none (step 8) | |
| `process/milestones.md` | optional, user-set: milestones and blockers ("Project track") | |
| `process/site_notes.md` | PI: site rules every brief carries (servers, GPUs, containers, asset folder, cleanup), one `## <site>` section per site | |
| `process/CHANGELOG.md` | PI: every change of a project rule or of the kit version (date, what, why, superseded directive) | |
| `decisions.jsonl` | PI: questions for the user and deferred decisions (templates/decisions.example.jsonl); rows are updated by id, closed rows stay | |
| `process/theses.md` | PI: the 1-4 directions every adopted claim must move (templates/theses.md) | |
| `process/observations.md` | PI: results of ours that no account explains; the only project input scouts read (templates/observations.md) | |
| `scouts/<batch>/` | the two scouts' lists, `candidates.md` + `keys.md`, the gate's `gate.md`, the PI's `dispositions.md` | |
| `experiments/index.md`, `HISTORY.md` | generated by `python scripts/history.py` (after each decision and at every hourly check) | generated |
| `experiments/E/prereg.md`, `prereg.lock` | PI; lock = `sha256sum prereg.md` after the review; earlier revisions as `prereg.rN.md` | |
| `experiments/E/review_N.md`, `audit_N.md` | Codex | |
| `experiments/E/calls/` | every brief (`exec_N.PROMPT.md`), packet and raw JSON receipt of the calls for E | |
| `experiments/E/report.md` | the executor, from its first minute | 1 page |
| `experiments/E/jobs.jsonl` | launch line by the executor before each launch, end line by the job itself; the PI fills only lines still `running` | |
| `process/calls_running.txt` | `pid@host name output` per background call (`track` / `ex`); the PI removes a line once it has read the call; machine state, not in git | |
| `process/site_status.sh` | optional probe of remote runs and our GPU lanes for watch.py (templates/site_status.example.sh) | |
| `process/site_cleanup.sh` | optional: deletes our temporary files, caches and closed experiments' remote copies; run at every hourly check (templates/site_cleanup.example.sh) | |
| `experiments/E/results/` | the executor (`smoke/`, per_unit.jsonl, metrics.json, logs); `code/finalize.sh` aggregates | |
| `experiments/E/verdict.json` | `scripts/score.py` | |
| `knowledge/` | PI: claims, graveyard, outcomes, literature (templates/knowledge/SCHEMA.md) | |
| `archive/engine/` | engine-era pages, kept as is, read on demand | |

**Directives** (`process/directives.md`):
- Each entry: id, date, scope, the user's words verbatim. Your reading goes on a separate `PI reading:` line; a
  reading that narrows scope beyond the words waits for the user's confirmation, as a decisions row.
- **One current set.** Every original entry is kept verbatim (id, date, scope, words), Active or Retired; superseded
  ones go under Retired.
- Compare a new directive with every active one. A later instruction replaces only the clauses it explicitly changes;
  unaffected obligations, exceptions and scopes stay: rewrite the old entry's current reading, citing both ids. Move
  only a fully replaced entry to Retired, with `superseded by D-n`.
- Precedence ambiguous -> open a decisions row; meanwhile continue compatible work, assuming no new permission and
  dropping no restriction.
- Retire a clause as `kit <commit>` only when that commit covers its full scope for every affected role.
- Never drop a requirement to meet the size cap: merge overlapping readings instead, citing all ids.
- The hook prints `DIRECTIVES INCOMPLETE` when not all of Active fits: read the whole file before any decision,
  dispatch or launch, and consolidate in that wake.
- Every role gets its directives whole: `python3 scripts/directives.py <scope>` (scopes PI, exec, audit, scout, gate;
  `all` always included) builds the executor brief, the scout and gate packets.

State lives in these files, never only in the conversation or on one machine. Templates: `templates/`. The project is
a git repository with a remote (templates/gitignore): everything above is committed except machine state
(calls_running.txt, helpers.txt) and large raw files, so any machine that clones it resumes from the same records.

## Setup (once per project)
Work from the project root (the folder with CHARTER.md); every command below assumes it as the shell's cwd.
1. `pip install -r <template clone>/requirements.txt` for the Python the session uses; `mkdir -p process experiments
   knowledge/literature scouts`; copy PROCESS.md, prompts/, scripts/, hooks/, templates/; then copy:
   - templates/CHARTER.md (fill it), templates/RESEARCH.md;
   - templates/directives.md -> process/directives.md;
   - templates/claude_settings.json -> .claude/settings.json (merged into an existing one; committed: the Resume hook
     travels with git to every machine and container);
   - templates/theses.md -> process/theses.md, templates/observations.md -> process/observations.md;
   - write process/site_notes.md; templates/sites.md -> process/sites.md (this machine's block);
     templates/memory.md -> process/memory.md;
   - templates/gitignore -> .gitignore (a git remote the next machine can clone);
   - when runs go to servers the session cannot see, or the project owns fixed GPU lanes: write
     process/site_status.<site>.sh from templates/site_status.example.sh (watch.py runs this machine's probe, else
     process/site_status.sh).

   Before the first prereg, the PI fills CHARTER 3b (the evaluation suite) from the papers' own evaluation settings
   and the user's goals, and shows it to the user once; afterwards a user correction of a setting bumps its version.
2. Build CLAUDE.md from templates/CLAUDE.md (kit sections as they are, the `project:` fields filled).
3. The hook needs no per-project install: `python3 <template clone>/scripts/install_hook.py` once per machine adds
   the kit's user-level SessionStart hook (hooks/kit-hook.sh) and, where crontab exists, a cron line for
   scripts/wake.py: every 15 min, a project with no live watch whose session sat idle 45 min gets one PI turn
   (`claude -p --continue`: the hourly check, no background watch); `"wake": false` in kit.json turns it off. The hook
   finds the project from the session's folder (the root, one root up to three folders below, or the root named in a
   `.kit-root` file of the session folder) and prints its Resume at startup and after every compaction; it stays
   silent in `claude -p` calls and packet folders.
4. `python scripts/history.py`, then open a fresh session and check that "# Resume" appears.

### Shell helpers and model calls
- **kit.sh.** Helpers live in `scripts/kit.sh` (no decisions). Put `source scripts/kit.sh` at the start of each Bash
  call that uses them (functions do not survive between calls or a compaction). It sets `CLAUDE` from CLAUDE.md's site
  field and defines `cresult`, `track`, `cx`, `cl`, `clr`, `cxr` and `ex` (the executor launcher, step 5).
- **slot.** Every model call goes through `slot` (scripts/slots.py, used by `cx`, `cl`, `clr`, `cxr`, `ex`): it starts
  when the machine can take it (limits: scripts/slots.py header) and waits otherwise, at low CPU and disk priority. No
  count limit per day or batch: start what the situation needs; the gate spaces it. `python3 scripts/slots.py status`
  shows the state.
- **Background helpers** that are not a call or a run (watch loops, queue drivers, pollers, syncs) start only with
  `bg <E|pi> <name> <hours> <cmd...>` (kit.sh): registered in process/helpers.txt and ended by `timeout` after
  <hours>. watch.py ends a helper when its experiment closes (an outcomes row, no live call naming it and no live run
  of it; a local run lives while any process of its process group or session does) and wakes on an unregistered
  process of the project older than 2 h (end it, or restart it with `bg`). Nobody leaves a loop running that no
  record owns.
- **ssh reuse.** Remote checks (GPU state, job alive, log tail) reuse one ssh connection per server: the hook adds
  ControlMaster / ControlPersist to ~/.ssh/config and every ~/.ssh/*.conf with hosts (configs passed with `ssh -F`); a
  config kept elsewhere needs the same block (templates/site_status.example.sh shows the options inline).
- **Register background calls** for the wait: `cx ... & track "<E or batch>/<role>" <out.md>` (`ex` does it itself);
  the line leaves `process/calls_running.txt` when you have read the call's output.
- **Cache.** `FORCE_PROMPT_CACHING_5M=1` for read-only calls only (a one-shot call never reuses its cache after 5
  minutes; the default 1-hour cache write costs 2x the input price against 1.25x). Executors keep the default: they
  wait on jobs between turns.
- **Read-only calls.** `cx <packet> <out.md> <log>` is a read-only Codex call, `cl <packet> <out.md> <receipt.json>`
  the same for Claude: any read-only role (scout, gate, review, audit, cross-review) can go to either.
- **Who judges**: the model that did not write the thing judged (executors are Claude, so audits go to Codex; a prereg
  goes to the model that did not author it; a cross-review goes to the other model); where the author is hidden or
  both wrote (scout lists), both judge.
- **Failed call.** `cresult receipt.json out.md` fails (exit 1) on an error or an empty answer: the call did not
  deliver; record it and decide whether to retry (a new numbered attempt).

## The loop

### The wait (watch.py)
- Exactly one background wait is armed at any time, none longer than **30 minutes**:
  `python3 scripts/watch.py --until <next check HH:MM>` (run in the background). Write in RESEARCH.md Now what the
  armed wait is.
- It reads the records (calls in `process/calls_running.txt`, open runs in jobs.jsonl, the optional
  `process/site_status.sh` probe of remote servers and our GPU lanes, templates/site_status.example.sh) and wakes you
  when:
  - a call ends; a run ends or leaves the queue without an end line;
  - a call's streamed output (`ex`, `cx` logs; never a json receipt) or a run's log stops changing (stalled: 20 / 30
    min; runs of an experiment whose executor is alive are left to it);
  - a lane of ours stays idle (10 min);
  - the check time comes.
  kit.json `"watch"` changes the minutes.
- An end or stall that already holds when the wait starts wakes at once: handle it, or pass `--ok "<text>"` (a piece
  of the printed line) once its reason is in Now. An explained idle or stall stays `--ok` until the dependency Now
  names for it changes.
- A wake whose conditions are all already explained in Now (`--ok`), with nothing else changed, is one short turn:
  the GPU checker, re-arm, end; no re-reading of records.

### What to read on a wake
- A continuing session's ordinary wake reads only Now, the WAKE lines and the result section of each changed id (a
  report's verdict lines, a call's answer block). The full Resume is for a session start, a compaction or missing
  state.
- Look at files with `head` / `grep` on the lines needed, never `cat` of a whole file or log.
- Packets: a fact goes into a packet once (never the same facts through HISTORY.md, an index and a PI summary); a
  call reads each file once and greps large records (the call helpers' prompt says so).

### On every wake; Hourly check
1. Read the hook / RESEARCH.md Now. **Run the GPU checker on every wake** (below) and put its idle / busy line in
   Now, whatever the wake is about; then look at what the wake is about. **Handle it in this wake**, never at a later
   check, when it is a failure, a stall, a freed lane or a completion other work waits on:
   - a call that ended -> read it (below), act on its status;
   - a stalled call or run -> confirm with one look at its last output lines, end it by its exact pid / job id, record
     it, and start the fix round or the retry;
   - a run gone without an end line -> `python3 scripts/watch.py --reconcile`;
   - an idle lane -> the idle order (below);
   - a call that ended with nothing waiting on it (one gate of a round still running, a reader whose merge needs the
     other) -> one line in Now and `--ok` for that call only; it is read with its round, at the latest by the next
     hourly check.
2. **Hourly check** (also on any wake that has time). It is driven by one recurring scheduled job of the session,
   created at every session start with the fixed text in templates/CLAUDE.md "Hourly check and kit update"; the PI
   never writes its own version. Watch first; the rest:
   - **watch first**: when `--lanes` printed `UNARMED`, the check's first act is to start `python3 scripts/watch.py
     --until <next check>` as a background task (a turn started by cron or a scheduled prompt included).
   - **deliverables**: each open user request or deliverable in RESEARCH.md Queue (its completion condition, last
     substantive progress and time, the locked decisive test or the one blocker). A request the user repeated, 24 h
     of active work with no substantive progress, or a design review at the round cap on one question gets an answer and its
     next permitted action in this check, before any discretionary batch; user pauses and external waits are
     recorded as such.
   - **follow-ups**: every `FOLLOW-UP` line `--lanes` prints (it names the case) is acted on in this check by the
     step-1 rules: re-gate, apply, assign the check, or record why it stops.
   - **jobs**: ended runs get their end lines ("Jobs" below).
   - **pausing** (the user stops GPU work, or a lane is taken back): first copy the partial results of each stopped
     run home, then its end line with `"paused": true`; report.md keeps `status: running` (or `blocked` with the
     reason) and Now says what resumes it. A paused experiment is open: cleanup never touches its copies or results.
   - **calls that ended**: Claude calls -> `cresult` their JSON receipt; Codex calls -> the `--output-last-message`
     .md (missing or empty = failed). Read only the produced .md.
   - **Never end a wake unarmed**: with any gate, call, run or freed lane pending, the wake ends only after a
     `watch.py --until` wait is running in the background and Now names the next event and what follows it. A
     scheduled prompt (cron, /loop) is a fallback, never the wait: its text must say "re-arm watch.py" (`--lanes`
     prints `UNARMED`).
   - **GPU checker**: `python3 scripts/watch.py --lanes` at every wake and check and before ending any wake, its
     output in the check line (idle lanes first). A project with GPUs and no probe (`NO GPU PROBE`) writes
     process/site_status.sh before anything else; "no idle lane" is never assumed without this output.
   - **ready buffer**, **where GPU work runs**, **our idle GPUs**: see "GPU lanes" below.
   - **processes**: `python3 scripts/slots.py status` in the check line; every `stray` line of the wake handled
     (ended, or restarted with `bg`); helpers.txt holds only helpers whose purpose is still open.
   - **cleanup**: `bash process/site_cleanup.sh` when the project has one (templates/site_cleanup.example.sh: our
     temporary files, caches, copies of closed experiments on other servers, task-only downloads); record the freed
     space in the check line. Storage over 90% of a disk or quota is handled before anything else is started.
   - `python scripts/issue.py list`; `git -C <template clone> pull && python3 <template clone>/scripts/install_hook.py --no-push-only` (user
     notification settings off, applied without a restart) -> newer than `Kit:`? follow the clone's UPGRADING.md
     ("Keeping up with the kit").
   - `python scripts/history.py`: it also prints the model spend of the last 24 h from scripts/cost.py (Claude calls
     by role, the PI session's own spend, Codex fresh / cached tokens by role and the Codex plan window with its rise
     per hour, $ per claim adopted and per experiment closed) and appends it to process/spend.jsonl. Put it in the
     check line; a role whose spend bought nothing for a day is the next thing to change; a Codex window that would
     fill before it resets is reported to the user.
   - Then commit and push the records (`git add -A; git diff --cached
     --quiet || git commit -qm "records <time>"; git push -q` — pushes an earlier commit whose push failed too). Also
     right after a decision or a user instruction you would not want to lose with the session.
3. Act (below), update the records, re-arm the wait, end the turn.

### Jobs: fill end lines
- The last line per run_id counts. For each run still `running`:
  - SLURM still in `squeue -h -j <id>` -> running; if squeue itself fails, record nothing and look again next hour.
  - Gone from squeue -> ended: rc / run time from `sacct -j <id> -X -n -P -o State,ExitCode,ElapsedRaw,AllocTRES`
    where sacct works, else from the log stamps (`START <epoch> <host> GPUS=..`, `EXIT <rc> <epoch>`).
  - ssh / local: `kill -0` on the host, else the log.
- `python3 scripts/watch.py --reconcile` does this for every ended Slurm / local run (and any run whose local log has
  its EXIT stamp) and prints what it wrote; ssh runs with remote logs come from site_status.sh "end" lines.
- By hand otherwise: append the end line with `"by": "PI check"` and the evidence (`"from": "sacct"` / `"log"`);
  nothing anywhere -> `"status": "unknown"`. An unknown run stays on the hook's list until you confirm the job /
  process is gone (then an end line `"status": "abandoned"`).
- gpu_h = gpus × (end - start) / 3600.
- **When results come** (user 12-14): every run carries an `eta` (the local time its result is expected) in its launch
  line, revised by an `{"run_id": ..., "event": "eta", "eta": ..., "why": ...}` line; an experiment-level line
  `{"exp": ..., "event": "eta", ...}` covers the steps after the runs (finalize, score). `--lanes` prints one `RESULT`
  line per experiment with open runs: its eta, `OVERDUE` or a missing eta; each is handled in that check (read the
  log, then an end line or a new eta with the reason). RESEARCH.md Now's Running line carries the same etas.

### GPU lanes: ready buffer, where GPU work runs, the idle order
**ready buffer**
- Keep several preregs written ahead (about one per lane of ours) and run their reviews in parallel, never one after
  another, so a lane that frees takes a locked experiment at once.
- Scouting is paced by **distinct untested new questions or mechanisms with a viable first test** (qualified PARK
  checks included). Locked comparisons, continuations, added arms and milestone work do not count toward it.
- When that count falls below our research lanes, start **one larger batch** (after "Before another batch", step 1)
  with the PI's leads and candidates, even if comparisons are ready: several fresh areas, the gate on all its
  candidates at once, rather than several small ones (batches of
  1-3 candidates cost the most per adoption).
- Before a batch, write in Now the count it is paced by: distinct first tests ready or adopted, each assignable to its
  own lane, vs our idle lanes; one question counts once, whatever lanes it holds; report adopted-awaiting-a-fact, in
  review, locked and launch-checked separately. A batch started while that count covers the lanes is the waste this
  rule stops.

**where GPU work runs** (user 12-11): two kinds of compute.
- **Dedicated** (servers or GPUs held for us: ssh servers, local GPUs) is used first: a ready run goes to a free
  dedicated lane before anything else.
- **Shared** (a queue others use too: Slurm and the like) is used as fully as its limits allow, at the same time: keep
  our jobs queued there up to the per-user / partition limit in sites.md (`Shared queue:`), so the queue wait runs in
  parallel with the dedicated lanes.
- A queue slot of ours with no job queued or running is an idle lane (`--lanes` prints `idle shared:<queue> (k of N)`).
- A run that has waited in the queue longer than it would take on a dedicated lane soon to free may move there
  (cancel the queued job first, one end line).
- Both kinds take only gated work (the order below); never filler to hold a queue place.

**our idle GPUs** (any lane idle in `--lanes`): an idle lane is never an accepted state, and filling it never means
filler.
- "Keep the GPUs busy" (from the user or this rule) asks for **more important questions taken through the process**
  (scouts, value gate, prereg, review) to their first tests; never runs picked because they fit the lane (sweeps,
  extra settings, re-measurements, tooling or measurement fixes with no claim behind them, tests the gate would rate
  incremental).
- Before starting a run on an idle lane, name in Now the claim or thesis it moves; a run that moves none is not
  started.
- Before assigning a lane (a probe or an already-locked run too), record in Now: the experiment, its priority letter
  below, the current goal source and deliverable component (CHARTER 1.1), the nearest tested parent, what remains
  unknown, and the different actions its outcomes would cause; check existing results first. A lock establishes
  readiness only, not priority.

The idle order:
- (a) An explicit current user assignment, or a necessary next step of a user-approved unlocked milestone ("Project
  track").
- (b) The cheapest informative **first test of a new important question or mechanism** that passed the value gate
  (prefer distinct questions before giving one several lanes), qualified PARK checks included (step 1, "Continuations
  and PARK").
- (c) If first tests do not fill the lanes: **propose many** at once, in parallel with preparing ready experiments: a
  scout batch aimed at an open deliverable component or a field-level question it depends on, on areas not scouted in
  the last three batches, plus the PI's leads and candidates (step 1), several per idle lane, through the gate to
  their cheapest first test. When a search dries up, rotate to
  another authorized open question.
- (d) A comparison or continuation only when it resolves a specific outstanding acceptance decision of a component or
  clears the continuation rule; never the last free lane for a long comparison while a first test is being prepared.

Rules around the order:
- If no eligible work exists, record the blocker, the active search or design work and the next wake. GPU utilization
  never relaxes eligibility.
- A family the gate rejected (the same parent or mechanism) goes back only with something new named in the
  candidate: an observation, a contradicting paper or a different intervention. An idle lane alone never reopens it,
  nor a parked one. This holds for every batch, not only idle-lane ones: a scout area or PI candidate that is a
  rejected family with nothing new is not sent to the gate.
- Never more seeds or units of a test that ran, never a candidate the gate did not pass.
- While a lane is idle, the next (c) starts in the same wake, on different areas (a new area needs no new
  observation, but every candidate is still screened by parent and mechanism, whatever the area) or with a different
  source (field-level questions from the charter, recent papers of the last weeks, our unexplained observations).
  While a gate runs the PI works on what does not wait on it (designs, review answers, analyses, the next batch's
  candidates); it never waits idle on one gate.
- "Blocked on: no gated candidate" is not a state to wait in. When a lane still cannot be filled, write in Now what
  blocks it and what (d) produced.
- Waiting for a user answer never idles the lanes: only the work that answer decides waits.

## One idea, end to end

### 1. Questions
The step that decides the project's quality; most of a batch should not pass. Sub-sections: theses and user directions;
frontier and areas; when to run a batch; inputs; scout batch; value gate; pre-gate attack; verdicts and adoption;
repair and re-gate; recording; continuations and PARK; PI leads and candidates; calibration. Each states its own order.

### Step 1: Theses and user directions
Theses say what every adopted claim must move; user directions change them and the areas.
- **Theses first.** `process/theses.md` (templates/theses.md) holds 1-4 directions: the field-level question a paper
  would answer, the competing accounts, the strongest prior result, the contribution if resolved, the retire
  condition.
  - Every adopted claim moves one of them; with none yet, the first batch's job is to propose them.
  - Opening or retiring a thesis: a decisions.jsonl row for the user, not blocking.
  - A thesis still `proposed` may get feasibility work; a decisive prereg under it is locked only after the user's
    activation (cite the decision row in the prereg).
- **A direction the user added** (CHARTER.md section 1; verbatim in process/goal_sources.md) is recorded at once and
  taken up at once, never parked.
  - Quote it and record its scope: adds an area, raises a priority, asks for a bounded sequence (its end event), or
    suspends a named goal. "First", "also" or "one more comparison" keep every other active goal; only an explicit
    "only X" / "stop Y" suspends one; a bounded sequence restores the previous portfolio when it ends.
  - Then, by kind:

    | The direction is | It becomes |
    |---|---|
    | a field-level question | a thesis (the user asked for it; the row records it) |
    | a topic or area | the next batch's areas and a RESEARCH.md Queue item |
    | **a request to find gaps, propose a method or model, or say where things stand** (to the PI or the kit) | answered in the same turn from the records (12-14: a user asked about twelve times for a gap or a model and got another batch each time): the current gap -> hypothesis -> design (equation or algorithm, the principle it follows from, its assumptions, the prediction that differs from the strongest alternative) or the one named obstacle; for status, the result so far and what remains. Then a Queue item `R: <goal_sources id> <words>` with its completion condition (the design delivered; a test result only when the user asked for one). A worked design goes to the gate as a PI candidate ("PI leads and candidates"); a batch follows only for ideas still missing ("Before another batch"); never a notes file or a project-made script |
    | a literature survey | every reader's PROMPT ends with the literature_reader.md searches-block instruction; `literature.py add` files each answer; the merged result (papers, equations, numbers, gaps, disagreements) goes to `knowledge/surveys/<date>-<topic>.md` with a link from its process/goal_sources.md entry; the frontier rows it changes are updated (not left in its scout folder) |
    | a new goal or criterion | what it changes (theses, baselines, what counts) |

  - The experiments it leads to pass the ordinary rules before launch: the value gate for a new question, the
    prereg's `Parent` and `Strongest comparator` for a follow-up.
  - When the user asks for a specific run the gate would reject, say so once in a decisions row (the gate's reason)
    and run it if the user keeps it; the row is the record.

### Step 1: Frontier and choosing a batch's areas
A batch's areas come from a current map of the best methods; never pick a target first.
- **Frontier first, then gaps.** Never pick a target or component first and then look for gaps in it.
- Before choosing a batch's areas, `process/frontier.md` (templates/frontier.md) must be current: for each charter
  goal, the methods that work best now on its metric at matched cost, with numbers, what limits each, and what no
  method does yet.
- Refresh it when it is older than about two weeks, when the user asks for the latest work, or when a scout, gate or
  the user names a method that beats a row:
  - two independent literature readers in frontier mode, Codex and Claude, each blind to the other: one packet =
    CHARTER.md + process/frontier.md when present + templates/frontier.md, the PROMPT ending in "frontier";
  - `cxs <dir> <dir>/codex.md <dir>/codex.jsonl` and `cls <dir> <dir>/claude.md <dir>/claude.json` in parallel;
  - the PI merges the two ```frontier blocks into process/frontier.md: a row either reader supports with a cited
    number stays; where they disagree on a rank-1 method, a number or a limit, the row lists both with their sources
    under "Disagreements" and the PI checks the cited passage before choosing areas from it;
  - `literature.py add <answer> --batch <dir> --by codex|claude` files each reader's papers;
  - `python3 scripts/frontier_check.py` must pass.
- A batch's areas are chosen from frontier rows. Before starting the batch, write in `$B/areas.md` the goal, row
  (paper id) and open point each area comes from, and per area **the measured baseline record** copied from our
  records: the strongest eligible recipe, its matched cost, its executed outcome on our units, the residual damage it
  leaves and where the damaged units are (experiment id, results path). Both scouts get it.
  - **Standard families first** (user 12-14: a standard recipe first measured after weeks of candidates beat the
    incumbent they were gated against by ~30 points; method batches started from 12-14 on). Before a method batch,
    list in frontier.md up to three distinct eligible recipe families most likely to change this decision (a family
    differs in how it works, not in a tuning choice; simple combinations of existing methods count), citing published
    comparisons or established practice, with the strongest supported representative of each and why others are
    excluded, and copy them with their measured rows into areas.md as a `- Families:` line (scout_batch.sh warns
    when it is missing). Reuse matched measurements; run the cheapest missing comparison before scouting that area. Reopen the
    list only on new evidence. For deficit repair, areas.md gives the residual headroom over the best family, its
    uncertainty, the meaningful gain and the attainable precision (a noisy gap alone never proves impossibility).
  - areas.md separates the user's constraints from the PI's optional hypotheses and leaves the intervention open
    unless the user fixed it.
  - Same areas again (the same decision, incumbent and eligible units as an earlier batch, under any area keys; reuse
    the earlier keys for them): stage 2 gets the last two batches' dispositions, and
    after two batches on them that adopted nothing, scout_batch.sh stops (exit 5) until `$B/areas.md` has a `- New
    fact:` line (a measured result or fact new since those batches); otherwise name other areas. A seat that
    proposed nothing after both stages is marked `<seat>.EMPTY` and named in batch.done: read why before the next
    batch.
  - Required before adopting a method whose value is repairing a deficit (a question from papers or a prediction may
    be scouted before it).
  - For a claimed contradiction of a paper, the record includes a reproduction of its closest row within a tolerance;
    for a new setting, why the setting matters.
  - A method area with no such measurement gets the baseline run first (a prereg of type baseline: the strongest
    recipe on our units at matched cost, its failures itemized), before method candidates.
- Rotate among the eligible open points; scouts and gates get frontier.md and judge every gap against it.
- Coverage: a row counts as covered only by a candidate whose first test could change that row's ranking or best
  explanation (a batch named for a row that returns a question on another row leaves it uncovered). Before choosing
  areas, list per row assigned / proposed / adopted / first-tested from the batch records, and give rows with no first
  test priority over rows already tested.
- A PI lead or candidate passes the same check and names its row.
- A user direction, an underserved thesis or an observation the best account cannot explain extends the frontier
  survey to it (refresh with that goal) rather than being dropped; milestone blockers keep their direct path to a
  prereg.
- A rejected family still needs something new (idle order), whatever row it is filed under.
- scout_batch.sh exit 4 = refresh the frontier, then choose areas; exit 3 = refresh the chosen area's literature slice.

### Step 1: When to run a batch; budget and cycle time
Batches cost the most model spend; these rules say when one is due and what bounds the tests it leads to.
- **Before another batch** (12-14: projects answered every request, precision shortfall and design defect with a
  new batch): name in Now the open deliverable it would advance and the missing idea it must supply. If the records
  already support the requested answer, a design, a pending gate decision, an authorized feasibility check or a
  review correction, do that first; scout only for a remaining gap in ideas. Independent work goes on in parallel.
- **Run a batch only on a new input**: an experiment closed, `process/observations.md` changed, areas not scouted in
  the last three batches, or idle lanes with nothing ready (the idle order's (c)), each after "Before another batch".
  - Never on a timer; idle GPUs never lower the bar.
  - `roles.txt` names the new input. The same observations and areas as a batch that adopted nothing are not a new
    input.
  - Project-made batch scripts go through the same `cx` / `cl` (the `slot` gate) and this rule.
- **Dry batches.** After two consecutive batches on one component yield neither an adoption nor an actionable PARK,
  stop repeating that search:
  - in the same wake move the scouts to another authorized component or field-level question;
  - the PI diagnoses the failed search and resumes it only with a substantively different question, intervention,
    derivation or new evidence; if none exists, report the missing input to the user (decision row);
  - independent work goes on; do not raise effort or rerun the same scouts.
- Read the gates' reasons and act on the reason:
  - descendants of one parent -> new areas;
  - rival predictions that coincide -> keep the question, change the observable or the intervention;
  - a feasibility obstacle shared by several candidates (the same missing fact, the same precision bound) comes
    before any scouting that depends on it: record the bound, its source and the comparisons it applies to in
    process/frontier.md and reuse it until an assumption changes; an unknown fact takes the PARK rule once; a known
    shortfall takes a feasible redesign (a better evaluation set, a paired design) or a decision row with the
    resource or scope it needs;
  - one pattern rejects most candidates -> the directions are spent, not the field: say so in a decision row for the
    user (name what the scope excludes that the rejections point to, e.g. methods in an explanation-only charter).
    The row pauses only the spent directions: other authorized work and the idle-lane order go on.
- **No total budget** (user 12-11): no charter-wide GPU-hour or $ total, no "x % of the budget spent" stop; a charter
  line of that kind (left from the old engine) is removed.
- **Per-experiment cap** is the user's number in the charter; never invent or tighten it (a quote like "not much GPU"
  is not a number: ask once). A strong question whose decisive test exceeds the cap is a decision row with its cost,
  never closed as infeasible.
- **Cycle time** (user 12-13): every run is designed to return a readable result within a few hours of wall clock
  (default 4 h from submission to scored rows; the charter's `Cycle:` line overrides with a reason).
  - A larger study is a sequence of such runs, each with its own decision (go on, change, stop) written in the prereg
    before it starts.
  - Smallest decisive slice first (fewest units, tasks, arms and shortest cap that still resolve the margin), then
    extensions only if it says so.
  - Parallel lanes count: the wall clock, not the GPU-hours, is what the cycle bounds.

### Step 1: Inputs the scouts get
What the scouts read; kept by the PI, no extra model call.
- **What the PI gives the scouts is facts, not a picture** (user 12-14): `$B/areas.md` and the batch's observations
  carry scope, measured facts (source, status), baselines and the user's words verbatim. No reading of results,
  example hypothesis or PI model: those go to `$B/leads.md` (stage 2 only, after the blind first pass), a PI
  candidate (`--add`) or a decisions row. The form of answer the user asked for (a design, a model) is scope: it goes
  into areas.md verbatim.
- `process/observations.md` (templates/observations.md): at every close (step 8) the PI adds what was measured
  (number, interval, audit status, failed tests) **without the project's explanation**, and removes lines a claim
  now explains. This is how the history reaches the scouts.
- `knowledge/literature/map.jsonl`: one row per paper (result, assumption, endpoint, open, contradicts), filled by
  `python scripts/literature.py add` from every scout and reader answer. `literature.py slice` writes the rows of a
  batch's areas into the packet. When it prints few papers (< 10) or a newest month older than about two months,
  refresh that area first with one **Codex** literature reader (prompts/literature_reader.md; packet = charter + the
  slice; `cxs`: sol, low, live search), then file its answer with `literature.py add`.

### Step 1: Run the scout batch
Two scouts, blind to each other and to you, propose the candidates.
- **Scouts** run in **two stages** (prompts/scout.md, then prompts/scout_stage2.md by resuming the same session): one
  starts from the literature slice of its areas, the other from the observations; each commits its first pass before
  stage 2 hands it the other source.
- Neither ever gets the claims or theses; the gate uses them for duplicates.
- Rotate which model starts from which source, and the areas, every batch; `roles.txt` records it.

```
B=$(mktemp -d scouts/$(date +%y%m%d-%H%M)-XXXX)
A="areas of this batch, from process/frontier.md (limits / open points of the best methods)"   # rotate every batch; include the active thesis with the fewest adoptions in the last two batches
# a batch scoped to one goal (Portfolio) gets only that goal's frontier rows, literature slice and observations
# (none -> say so; scouts start from literature): one prolific topic's observations otherwise pull both scouts to it
# $B/observations.md: process/observations.md newest first; lines of families the last two batches proposed or
# adopted move to the end (a fresh contradiction of them stays on top); never drop a line
source scripts/kit.sh; spawn $B/batch.out $B/batch.err bash scripts/scout_batch.sh $B "$A"
```
- scripts/scout_batch.sh does the mechanics and decides nothing (seats, literature slice, packets, both stages,
  filing the searches, `$B/batch.done`: see its header). Every reader's `searches` block is filed the same way
  (`literature.py add`).
- A failed role (`$B/<seat>.FAILED`) is retried as a new attempt file. Each scout completes both stages, an empty
  first pass included; an empty final answer carries its documented repair and alternative attempts.
- `candidates.py` writes `$B/counts.json` (candidates per seat and added, outside the blind packet); no acceptance
  quota applies.

### Step 1: Value gate
Fresh calls, blind to each other, try to retire each candidate: Codex on **every** candidate, Claude as below.
- Input: both lists, and any candidate the PI adds (an own idea, an idea-board claim or a graveyard entry it takes up;
  **PI leads and candidates**, below).
- `python3 scripts/candidates.py $B [--add pi.md]` writes `$B/candidates.md` (each candidate as `## K<n>` with its gaps
  fields, random order, no scout name or rank) and the K -> source map `$B/keys.md`, outside the packet; `--add` takes
  the PI's own `## <source>` sections.
- Novelty evidence: a PI or methods.md candidate carries its own (a dated search on the component and the operation
  under other names, the closest paper's method passage, our graveyard by mechanism): reuse a dated search that covers
  it, or search first; when the user asks for the latest work, search through today. Scout candidates carry theirs in
  the searches block.

Codex gate:
```
touch knowledge/graveyard.jsonl knowledge/outcomes.jsonl; mkdir -p knowledge/literature
python scripts/packet.py $B/gate_codex CHARTER.md process/frontier.md HISTORY.md process/theses.md knowledge/claims_index.md experiments/index.md \
  knowledge/graveyard.jsonl knowledge/outcomes.jsonl knowledge/literature
cp $B/candidates.md $B/gate_codex/; cp prompts/value_gate.md $B/gate_codex/PROMPT.md
python3 scripts/directives.py gate > $B/gate_codex/directives.md   # the user's rules for gates, whole entries
cx "$PWD/$B/gate_codex" "$PWD/$B/gate_codex.md" "$PWD/$B/gate_codex.jsonl"
```
Then the Claude gate, blind to Codex's answer:
- It judges the candidates Codex rated strong or moderate with a verdict other than REJECT (adoption needs both) and
  every candidate Codex called MERGE (a MERGE is a factual claim about a parent; a second reader checks what the
  parent tested and whether it is open).
- `python3 scripts/candidates.py $B --claude` copies those `## K<n>` sections, ids unchanged, into
  `$B/candidates_claude.md`; none -> no Claude call.
- A Codex REJECT is not sent: it goes to repair (below) or ends as settled.
- On calibration batches (below) it judges every candidate (copy `$B/candidates.md` into its packet instead).
```
python scripts/packet.py $B/gate_claude CHARTER.md process/frontier.md HISTORY.md process/theses.md knowledge/claims_index.md experiments/index.md \
  knowledge/graveyard.jsonl knowledge/outcomes.jsonl knowledge/literature
cp $B/candidates_claude.md $B/gate_claude/candidates.md; cp prompts/value_gate.md $B/gate_claude/PROMPT.md
python3 scripts/directives.py gate > $B/gate_claude/directives.md
cl "$PWD/$B/gate_claude" "$PWD/$B/gate_claude.md" "$PWD/$B/gate_claude.json"
```
### Step 1: Pre-gate attack
**Pre-gate attack**, for causal candidates only (a WIN or hypothesis that turns on which cause acts): before the gate,
the other scout seat's thread (`cxr` / `clr`, prompts/scout_repair.md with `objections.md` = "give one concrete case
where the rival cause produces the same result on these units") attacks once; the author answers with a separating
intervention or drops it. First passes stay independent.
**Method attack** (batches started from 12-14 on): after both stage-2 answers, the other seat's thread attacks each
surviving method candidate once (`objections.md` = "name the strongest omitted eligible recipe or uncharged cost and
an outcome under which it would be selected, or say none found"); the author answers once or drops it. The gates
decide as usual.

### Step 1: Apply the gate verdicts (adopt / repair)
The gates' verdicts are applied by rule.
- **The gates decide; the PI applies the rule and records it** (user 12-12: no PI judgment between a gap and its
  verdict; no overrides).

| Gate result | What happens |
|---|---|
| both gates strong or moderate, verdict other than REJECT | **Adopt** (0-3 per batch; zero is normal) |
| gate line says `repair: settled` (cited evidence answers it, or a cited bound shows it unresolvable under every permitted design) | not adopted, at once |
| `dropped` from the author | not adopted, at once |
| both gates rate the question strong or moderate and every remaining objection is about the test (a rival, a comparator, precision, a design defect; no `repair: settled`) | **First test** (below), no repair round (candidates gated after the commit that added it, 12-14) |
| anything else: incremental, superficial, a split between the gates, a REJECT for design or comparator, a PARK without its `missing` fact | **Repair** (next sub-section), except the special cases below the table, which come first |
| after the last repair, still not adoptable | the verdict stands, not adopted, unless the **Design route** or `accept_if` applies (next sub-section) |

**First test** (user 12-14 review analysis: valuable questions died on test design, and repairs narrowed them into
trivial comparisons; unreviewed probes produced the results that changed decisions):
- the author writes the brief from both gates' `design` lines: the cheapest contrast on development units, every rival
  or comparator the gates named as a control arm, its cost (within the PARK budget unless both lines price it higher,
  at most 8 GPU-h), and before any run the result that goes on and the one that retires it;
- it runs as an exploratory probe: no design review, no lock; every comparison and the units looked at are recorded;
- the result is applied as the brief said: go -> a confirmatory prereg on untouched units (claim, review, lock and
  audit as usual); retire -> closed with its result and `finding` line.

**Special cases, before an ordinary repair:**

**Design repair with data**: when both gates rate the question strong or moderate and the only remaining objection is
a design one a look at our units could settle (do the rival causes separate on some units, is there headroom):
- the next repair slot goes to an executor (Sonnet, read-only on archived results, no new runs) that returns a
  unit-level contrast or the documented reason to retire;
- a fresh measurement only through the split-PARK rule (the PARK budget, "Continuations and PARK");
- every result logged, and the later prereg uses units the screen did not touch.

**Value split** (one gate strong / moderate, the other incremental): first both gates' threads re-gate it with
value_gate_revise.md and the other gate's deciding citation in `objections.md`. A shown duplicate retires it; a
decision left open clears value, and the candidate goes on by its design verdicts.

**Split PARK**: one gate says PARK and the other REJECT, but both rate the question strong or moderate and both name
the same result that would clear every remaining objection and the one that would retire it -> run that cheapest
check (records or derivation first; then a probe) and apply its result as they named it. Otherwise the split goes to
repair.

**Verdicts** (when they differ, take the more cautious):
- PASS -> a new claim.
- MERGE -> an arm or revision of the named parent claim, only while the parent is open (hypothesized / running). A
  MERGE onto a closed or parked parent is judged as its own claim (the parent's result is its context).
- PARK -> first a feasibility check, assigned at once (ready buffer, idle order) when the gate's `missing` names the
  one fact, its cheapest measurement and the two different decisions its values would trigger (quote them in
  dispositions.md; a PARK without them goes to repair).
  - Its result applies the decision the gate named for that value, as written (an executor call that counts eligible
    units and measures attainable precision on development data, no result on the question), then a prereg if it
    holds.
  - A later prereg that rests on an unchecked feasibility number lists it under `Premises`, and its review checks how
    it was produced (records cannot establish it -> test it first).
  - A feasibility check that fails on our own tooling (a crash, a NaN, a too-coarse implementation) records the failed
    configuration and the redesign or resource it needs, and an executor fixes the tooling in the next round; the
    question stays open, the claim is not parked for it.

### Step 1: Repair by the author
A candidate that is not adopted and not settled is repaired by its author, then re-gated on the same thread.
- **Author repairs**, not the PI: `keys.md` names the source.
  - Write `$B/pk_<author>/repair_N/candidate.md` (the `## K<n>` section) and `objections.md` (every gate reason so far,
    all rounds, both gates, quoted); `cp prompts/scout_repair.md $B/pk_<author>/repair_N/PROMPT.md`.
  - Codex scout: `cxmr "$PWD/$B/pk_codex" "$PWD/$B/repair_N_codex.md" "$PWD/$B/repair_N_codex.jsonl" "$PWD/$B/<last
    codex jsonl of that thread>" repair_N/PROMPT.md`.
  - Claude scout: `clsr` on its thread, with its last .json.
  - A PI or methods.md candidate: a fresh `cls` on a packet of CHARTER.md, process/frontier.md and the repair_N folder.
  - Repairs run on Sonnet (Claude) / sol (Codex); the author's thread keeps its context.
- Repairs run in the same wake as the gate answer, all candidates of a batch in parallel.
- **One repair per candidate**; a second only when the author brings new evidence (an observation, a measurement or a
  paper the first round lacked).
- A repair counts only when the gate received it: before the re-gate, check that the packet's `## K<n>` carries the
  author's estimand and WIN / KILL (a summary only -> resend the section, same round).
- The repaired section goes to the re-gate: both gates that judged it; Claude also when Codex now rates it strong or
  moderate.

### Step 1: Re-gate after a repair
**Re-gate of a revised candidate: continue the gate call that judged it, not a fresh batch.**
- Applies to a candidate revised for a gate's REJECT or `missing` (a design N+1, a recast, a narrowed claim). The same
  gate thread already holds the records it grepped and the papers it searched.
- Write `$B/gate_codex/revise_N/candidate.md` (the revised `## K<n>` section, the old one's id, and a 3-line diff:
  what changed, which reason it answers; after a repair, also `objections.md`) and `cp prompts/value_gate_revise.md
  $B/gate_codex/revise_N/PROMPT.md`, then `cxr "$PWD/$B/gate_codex" "$PWD/$B/regate_N.md" "$PWD/$B/regate_N.jsonl"
  "$PWD/$B/<last jsonl of this thread>" revise_N/PROMPT.md`.
- The Claude gate, when it judged the candidate, the same way with `clr ... revise_N/PROMPT.md`. Each stays blind to
  the other.
- Record it in the original batch's dispositions.md.
- A fresh batch only for a new question or when the thread's batch is older than 7 days.
- The last re-gate packet says `last repair`.

### Step 1: After the last repair: accept_if, Design route
**After the last repair** the verdict stands and the candidate is not adopted, unless:
- the **Design route** (below) applies, or
- **`accept_if`**: both gates rate the question strong or moderate and write `accept_if` (a correction that preserves
  the field decision and its decisive rival on the same arms, units, endpoint and budget, verified by both gates
  including any confirmation; a surviving choice among existing configurations is incremental). The gate rates the
  accept_if or `design` text itself against the candidate's original `root_question`: a knob, a choice among existing
  configurations or a question the root question does not need is incremental -> not adopted. A mechanism the gates
  object to is split off as its own diagnostic (a First test), never deleted to make the rest pass. When both texts
  agree, or one gate confirms the other's in one sol / Sonnet call, it is adopted with that text carried verbatim into
  the prereg; otherwise the open question is recorded and it stops.

**Design route** (user 12-13: valuable questions died on design defects the prereg stage exists to fix):
- After one repair, a re-gate may fill `design` when every remaining objection is about the test, not the question
  (no cited result, derivation or unit-level record shows it settled or unresolvable).
- It goes to a prereg only when both gates rate the surviving question strong or moderate and both `design` lines name
  the same field decision, decisive rival, estimand and a contrast within budget (one gate confirming the other's line
  in one sol / Sonnet call counts). A gate whose answer changed the question or rates it incremental blocks it.
- Then it is adopted as a provisional claim (kind as usual, `- Design route: <batch> K<n>` in the claim and the
  prereg):
  - the prereg quotes every open gate objection verbatim under `Gate objections`, each mapped to its correction or
    the existing measurement that answers it, before review 1;
  - review 1 checks each and blocks on any left open;
  - no lock, probe beyond the step-3 rule or run before all are closed, within the same round cap (never reset
    for this design).
- A question or intervention that changes materially goes back to the value gate.

### Step 1: Record dispositions and adopted claims
- Write `$B/dispositions.md`: K, source, both gates' verdict and class, repair rounds, the rule that applied, and for
  every candidate that advances the gates' `shown` and `open` lines.
  - The claim carries them; `open` is the prereg's contribution, and the prereg quotes both lines with the batch id, so
    its review sees them.
  - A prereg whose question or intervention changed materially goes back to the value gate.
  - Papers the gates read go in with `literature.py add`.
  - A gate's "published" / "already shown" is never dropped from the disposition.
- Every adopted candidate -> claims.jsonl (next free `C-` id, kind hypothesis, status hypothesized, `thesis`,
  `root_question`, `value_class` and `gate` = the batch, its estimand, falsifier, source `scouts/<batch>`).
  - A `reuse:` of a claim updates that claim by id (keep its evidence and parents).
  - A `reuse:` of a graveyard entry G gets a new claim with `"revives": "G-.."` and the old claim ids as parents.
  - A new thesis -> theses.md + the decision row.
- An adopted method -> kind `solution` with the finding it uses in `parents`. It does not stop at the record:
  - a PASS gets its prereg (step 2: the strongest existing method as comparator at matched cost, win / kill rows) into
    the ready buffer now;
  - a PARK gets its feasibility check assigned now, and a pass queues the comparison;
  - it stays in RESEARCH.md Queue until it is tested, killed or a decisions row parks it.

### Step 1: Continuations and PARK
Further GPU work on an existing line needs the gates again; PARK checks have a fixed budget.
- A registered next step, an audit recommendation, a MERGE, an adopted parent, a prior lock or a general user
  direction confers no GPU time by itself.
- A probe that answers an existing gate condition applies the recorded decision at once; a new comparison it suggests
  goes to the gate as a PI candidate with that evidence, never to another search to rediscover it.
- For further GPU work, give both gates the nearest completed comparison and its result; both must rate the remaining
  contribution strong or moderate and name the decision existing evidence cannot settle.
- A MERGE that adds no GPU work needs no separate gate.
- Explicit bounded user assignments and user-approved milestone acceptance tests keep their exceptions.
- **PARK** (also split PARK and design repair with data):
  - check records and derivations first;
  - then one development measurement per distinct missing fact, at most 2 GPU-h on one lane, only when both gates
    agree on the fact and the two different actions; its result is reused wherever the same assumptions hold;
  - apply the recorded decision at once;
  - a further measurement needs new evidence and a fresh gate.
- Feasibility checks and other tests with WIN / KILL predictions that a claim will rest on are reviewed and audited
  like any experiment; First tests and exploratory probes are not (their result reaches a claim only through a
  confirmatory experiment on untouched units).

### Step 1: PI leads and candidates
A PI idea enters as a lead or as a candidate; neither reaches the scouts' blind first pass (user 12-14: the PI's
picture had taken the place of the scouts' proposals; the same day, a design the user asked for had no way in).
- **Lead** (a hunch, a question, an idea-board claim or graveyard entry to revive): the next batch's `$B/leads.md`, one
  `## L<n>` each: the source (paper passage, observation line, finding id) and the question, in a few lines.
  scout_batch.sh gives it to both scouts in stage 2 only; each develops it into its own candidate or drops it with a
  reason, and repairs it after a gate like any of its candidates.
- **Candidate** (a design the PI has worked out, a methods.md design): `candidates.py $B --add pi.md`, a full
  `## <source>` section with the gaps fields and its novelty evidence, about as many as a scout (0-3; user 12-14: no
  count is refused), joining a two-scout batch (the script refuses --add before a Codex attempt: `CODEX_ONLY=1` gives
  it one; `--repair` for already-gated candidates). The gate, repair and adoption rules apply as to a scout's.

### Step 1: Calibration and trial measure
- **Calibration**, every 4th batch (written with that batch's dispositions, not later): put 4 candidates of recent
  batches (2 adopted, 2 rejected, shuffled, verdicts hidden) in one decisions.jsonl row asking the user to rate them
  strong / moderate / incremental / superficial. It never blocks. Where the user and the gate disagree, add the
  pattern to CHARTER.md's "Weak for this project" (ask the user) and note it in process/CHANGELOG.md.
- **Trial measure (12-12, six batches from the kit commit that added it):** per batch cohort, followed to closure:
  reviewed experiments launched, results that changed a named choice or retired an option at matched cost, model
  spend and GPU-hours per such result (RESEARCH.md Recent); never the supported fraction.

### 2. New experiment
```
n=$(ls -d experiments/E-* 2>/dev/null | grep -E '/E-[0-9]+$' | sed 's/.*E-//' | sort -n | tail -1); E=$(printf 'E-%04d' $((10#${n:-0}+1)))
D=experiments/$E; mkdir "$D" && mkdir -p "$D/calls" "$D/code" "$D/results" && sed -e "s/{id}/$E/" -e "s/{title}/<short title>/" templates/prereg.md > "$D/prereg.md"
```
- `mkdir "$D"` fails if the id is taken: take the next.
- Fill every line of the prereg, including `Where`: the GPUs you assign (dedicated first, the shared queue in
  parallel: "where GPU work runs"; ssh GPUs never shared by two running experiments; SLURM allocates its own). Write
  the same assignment and its release condition in RESEARCH.md Now.
- Link the claim ids (`planned`, not evidence). One experiment carries several claims only when each keeps its own
  decision rule and outcome line (12-14: six claims merged into one prereg ended with one tested, five unresolved).

**Author** (user 12-13: both models design, as both propose):
- The model whose scout proposed the candidate (`keys.md` of its batch); a PI, methods.md or user candidate: Codex for
  odd E numbers, Claude for even. Write `- Author: codex | claude` in the prereg.
- Claude author = the PI, as below.
- Codex author: the PI writes `$D/gate.md` (the claim, both gates' shown / open / design lines, every open objection),
  then `python scripts/packet.py $D/calls/author $D/gate.md $D/related.md templates/prereg.md CHARTER.md
  process/frontier.md process/theses.md experiments/index.md <records the claim cites>`, `sed "s/{E}/$E/g"
  prompts/prereg_author.md > $D/calls/author/PROMPT.md`, `cxm "$PWD/$D/calls/author" "$PWD/$D/calls/author_0.md"
  "$PWD/$D/calls/author_0.jsonl"`; save the ```prereg block verbatim as `$D/prereg.md` and fill only `Where` and the
  claim link.
- Codex revisions continue that thread: copy `review_N.md` (and any new `results/probes/pN.md`) into
  `$D/calls/author/rev_N/`, `sed "s/{E}/$E/g" prompts/prereg_author.md > $D/calls/author/rev_N/PROMPT.md`, `cxmr
  "$PWD/$D/calls/author" "$PWD/$D/calls/author_N.md" "$PWD/$D/calls/author_N.jsonl"
  "$PWD/$D/calls/author_<last>.jsonl" rev_N/PROMPT.md`, save the block again.
- The PI does not edit a Codex author's design; it runs the probes the author names (executor, step 3) and the
  mechanics.

### 3. Review
The model that did not author the prereg reviews it; the author finishes the design first. Design review is for
experiments whose result becomes a claim or a reference later comparisons rely on; baselines, feasibility checks,
probes and First tests run from a brief without it, and nothing rests on their numbers until confirmed or audited.

### Step 3: Before review 1 (decision table, sample size)
- The author fills the prereg's decision table itself (every outcome region -> its action, the boundary cases, the
  reachable outcome under the rival) and checks it against its own rules: a review is not where the design is
  finished.
- If every reachable outcome leads to the same next experiment or action, do not run it (unless the measurement
  itself is a required deliverable); check first whether existing evidence already determines the action.
- **Sample size first.** The prereg's `Sample size` line states, from the records or a probe, the noise of the
  registered estimand at `Units per arm` (paired SD of the difference, or the binomial SD) and the smallest difference
  the run can detect with the registered test; it must be smaller than the gap between the win and kill thresholds.
  If it is not, change the design (a paired or more direct estimand, more units the budget allows, a narrower claim)
  before review, not over rounds. Use a standard test from the menu in templates/prereg.md rather than a custom one.

### Step 3: Run a review
- First `python3 scripts/literature.py slice --areas "<comparator and rival paper ids / names>" --out $D/related.md`
  (the literature rows the comparison rests on; reused by the audit).
- Then `python scripts/packet.py $D/calls/review_N $D/prereg.md $D/related.md $D/code CHARTER.md process/frontier.md process/theses.md experiments/index.md`
  (+ `$D/results/probes` when probes ran, + any scorer or input the prereg names), `sed "s/{E}/$E/g" prompts/reviewer.md > $D/calls/review_N/PROMPT.md`.
- Claude author: `cxm "$PWD/$D/calls/review_N" "$PWD/$D/review_N.md" "$PWD/$D/calls/review_N.jsonl"` (sol medium).
- Codex author: the same packet to `cls "$PWD/$D/calls/review_N" "$PWD/$D/review_N.md" "$PWD/$D/calls/review_N.json"`
  (Sonnet).
- Before each Codex call, check the packet and the markers already due yourself; add an approval marker only after its
  pass.

### Step 3: Answer a review
- The author decides each issue before any edit (rejected with evidence, measure (a probe), redesign, or drop), and
  only then edits (`packet.py` refuses the next review packet otherwise: its header).
- Record each issue's disposition in the prereg: `- Review N issue k: accepted — <the body clause that closes it> |
  removed — <the rule / branch / arm deleted> | partial — <what remains> | rejected — why`.
- **Answer, do not just patch.** For each issue first ask whether the procedure on these units can reach its flip:
  - if not, reject it with evidence that applies to the registered units and setup (the next review confirms or
    reopens it);
  - if a cheap measurement settles it, probe;
  - if it can, prefer deleting the rule, branch, stage or arm it exploits over adding one, as long as the design keeps
    the comparator, arms, endpoints and staging needed to separate the rival, reach both WIN and KILL and meet Cycle.
- Judge each issue by its flip and bound, not by the count of issues. An issue without a flip and a bound, or one
  asking for more seeds, samples or units, is rejected without a fix (size counts only when the registered precision
  cannot separate win and kill, and then the design changes, not the size). A review with no issues is a valid pass.
- **Fix in the body**: edit the equation, threshold, comparator and action where the executor and scorer read them,
  and move the superseded wording to the revision history; never a note that says "where the text below differs, this
  rules".
- **Any change to the arms, baselines, estimand, verdict rule, thresholds or action after a review, including a fix
  the reviewer proposed, is reviewed again** (N+1, with the reviewed version as `prereg.prev.md` in the packet). The next round checks the change, and the
  version you lock is the one a review saw (`- Reviewed: review_N, sha256 <hash>` in the prereg).
- **Redesign, not fallback branches.** When a review breaks a design, change the design; do not add conditional
  fallback branches (`if X fails, then ...`) to keep it alive.

### Step 3: Probe
- **Probe** (a review question that needs a fact only running code can give, not argument): when a review issue or
  your own doubt turns on a measurable fact (eligible units, whether a needed tier / combination exists and how many,
  a stored dtype, time or memory per unit, a quantity that may be empty or constant), do not argue it over rounds:
  start a cheap probe call, `ex $E pN sonnet 3` (brief in `calls/exec_pN.PROMPT.md`: the executor prompt, built as in
  step 5, plus the one fact and how to measure it, development units only).
- It writes `results/probes/pN.md`; the next review round gets it in its packet (the PI checks the receipt and that
  file; no file = the probe failed).
- **Exploratory results.** Record every exploratory comparison, the failed ones and the units looked at included. A
  promising one goes first to the next gate or prereg, citing the result and how it was selected; its confirmation
  uses untouched units, and review, lock and audit rules stay.
- **Requested measurements come back as results.** When a review asks for a probe or a measurement, the next round
  starts only with its result in the packet (`results/probes/pN.md`); never resubmit with the measurement promised or
  argued.

### Step 3: Round cap
- **Round cap**: two design reviews per question (the same decision and intervention), counted across revisions,
  `Revises` and redesigns, and counting a fix check whose closure needed a new design choice (12-14: one prereg went
  through 23 rounds; four for preregs started 12-14 before the commit that set two, two after it, as a trial).
  Blocking means an error shown to change the decision (statistical ones included); anything else is advisory.
- Before it, cut the prereg to the smallest decisive design with a standard test, with every outstanding probe's
  result in the packet. A question or intervention that changes materially goes back to the value gate.
- If the last review leaves a blocker or asks for a probe, or the design later needs another substantive edit: drop the
  prereg or return the question to its scout for redesign. A fix check cannot waive this.
- **Return with the measurement** (user 12-13): when the only blocker left at the cap is a fact a probe measures, run
  the probe at once (an `ex` probe call, or a feasibility experiment within the split-PARK budget). Its result reopens
  the question once as a new prereg (new E, `- Revises: E-old`, the probe in its packet, one review; a blocker it
  leaves ends the question) without a new value gate, unless the result itself retires it as the prereg's decision
  table said. Once per
  question; a second drop at the cap ends it.

### Step 3: Cross-review
- **Cross-review** (when you want the other model's read of a scout list, a design or an analysis): packet with the
  answer as `other.md` and the records it relies on, `cp prompts/cross_review.md <packet>/PROMPT.md`, `cx`; same
  disposition rule.

### 4. Fix check, then Lock
- The fix check verifies that the last review's issues are closed by the edits that review asked for. Any other
  substantive edit (arm, estimand, verdict rule, threshold, action, a deletion) goes to the next design review (N+1)
  within the cap.
- When the version to lock is not the one the last review passed (`ok_to_lock: true`), run the fix check first:
  `mkdir -p $D/calls/fixcheck_N && cp $D/review_N.md $D/calls/fixcheck_N/ && cp
  $D/prereg.md $D/calls/fixcheck_N/ && cp <the version review_N saw> $D/calls/fixcheck_N/prereg.prev.md && sed
  "s/{E}/$E/g" prompts/fix_check.md > $D/calls/fixcheck_N/PROMPT.md`, `cxl "$PWD/$D/calls/fixcheck_N"
  "$PWD/$D/fixcheck_N.md" "$PWD/$D/calls/fixcheck_N.jsonl"` (Codex, effort low, no search; a Codex author's prereg:
  `cls "$PWD/$D/calls/fixcheck_N" "$PWD/$D/fixcheck_N.md" "$PWD/$D/calls/fixcheck_N.json"`). It checks each issue's
  counterexample against the body clause, not the design again.
- Any `partial`, `log-only`, `missing` or `conflict`: fix the body (or reject with a reason) and run it once more; a
  second failure, or a fix that needs a new design choice, goes to the next design review within the round cap.
  Then add
  `- Fix-checked: fixcheck_N, sha256 <hash>` and lock.
- **Lock**: `(cd $D && sha256sum prereg.md > prereg.lock)`, only after `- Reviewed:` or `- Fix-checked:` names a file
  with `ok_to_lock: true` (`ex` refuses every call but a probe `pN` until then).
- A locked prereg is never edited.
- A change **before any data**: `(cd $D && cp prereg.md prereg.rN.md && mv prereg.lock prereg.rN.lock)`, edit, add
  `- Revision N: date, what, why`, review again, lock again.
- A change **after data**: a new experiment with `- Revises: E-old`.

### 5. Execute

### Step 5: Who executes
- **You, directly**, only for work that changes no code and no data: submitting registered jobs whose code exists and
  passed its smoke, re-running `finalize.sh` / `score.py`, `scancel`, filling end lines. You still append the
  jobs.jsonl lines and never read raw logs.
- **Reuse before new code.** Experiments of one family (same arms or scorer, another setting) run one shared,
  versioned launcher / analyzer (`code/` of the first, or a shared folder the prereg names by commit): a new
  experiment passes parameters, not a re-written analyzer. Submit / collect / re-score / report of such runs are
  scripts; an executor is called only for new logic or a failure.
- **An executor** for everything that writes or fixes code, data, data loaders or shared helpers, and for every
  failure diagnosis. If you find a bug yourself, you do not fix it: it goes into a fix-round brief, or a prereg
  revision when the registered procedure itself must change.

### Step 5: Executor model tier
Three tiers by importance (user 12-12); the brief's line `Executor: sonnet-low | sonnet | opus — <reason>` decides:

| Tier | For | Call |
|---|---|---|
| **Sonnet / low** | calls that write no code: submit a smoked job, collect finished results, re-score, fill report.md from results, cleanup | `ex $E N sonnet <cap> low` |
| **Sonnet** / medium | probes, settings / memory fixes, a crash with a traceback, `small` code and new code whose correctness a smoke or known-answer test checks | `ex $E N sonnet <cap>` |
| **Opus** / medium | only with one of three reasons written after the dash: `untestable:` new code that no smoke, known-answer, oracle or identity test can check (say why: a new estimator, numerics, concurrency, a shared helper other experiments read), `same failure` (a Sonnet fix round already failed on it once), or `audit finding` (a logic finding of an audit) | `ex $E N opus <cap>` with the brief's reason line |

`ex` runs Sonnet unless the brief's Opus line starts with `untestable:`, `same failure` or `audit finding` (12-14: 83% of one project's executor spend was Opus on code "a test must certify", which is the Sonnet row).

### Step 5: Write the brief and start the executor
- The brief is the executor prompt plus what this call needs. Point it at exact files instead of letting it search:
  name the files to read or change (prereg lines, code paths, the helper that failed); for a fix round quote the
  previous report's status line and the failing step.
```
{ sed "s/{E}/$E/g" prompts/executor.md; echo; echo "## Site notes"; python3 scripts/sites.py notes;
  echo "## Charter limits"; awk '/^## /{f=(tolower($0) ~ /scope|weak|resource|limit/)} f' CHARTER.md;
  echo "## Directives for executors"; python3 scripts/directives.py exec;
  echo "## GPUs: <assigned>"; echo "## This call"; echo "<files to read / change; for a fix round: previous status line and failing step>"; } > $D/calls/exec_1.PROMPT.md
source scripts/kit.sh; ex $E 1 sonnet 10      # background, streams to calls/exec_1.jsonl, registered for the wait
```
- When it ends: `cresult $D/calls/exec_N.jsonl /dev/null` (exit 1 = an error or a budget stop: record it in Now) and
  read only `report.md`; no report.md -> the call ended early: the next brief says so.
- A call that stops writing to its stream for 20 minutes wakes you as stalled: one look at the last lines of the
  stream, then end it by pid and start the next call with what it was doing.
- Every brief and receipt stays in `calls/`, numbered.

### Step 5: Act on report status; pre-launch check
| report.md status | Do |
|---|---|
| `running` | the jobs come in through the check |
| `smoke_pending` | when the smoke job's end line is there, `exec_2` with "continue after the smoke" |
| `ready` (smoke passed, `code/launch.sh` written) | the pre-launch check (below) |
| `failed` / `blocked` / `infeasible` / smoke failed, or the call ended without a report | decide in the same wake: a fix round (`exec_N+1`, a short brief of what to fix, the cap you choose), a prereg revision (step 4, only before data), or abandon (step 8) |

### Step 5: Pre-launch check
**Pre-launch check** (Codex, read-only):
- `python scripts/packet.py $D/calls/launch_N $D/prereg.md $D/code $D/results/smoke scripts/score.py CHARTER.md`,
  `sed "s/{E}/$E/g" prompts/launch_check.md > $D/calls/launch_N/PROMPT.md`, `cxl` (light: effort low, no search) to
  `$D/launch_N.md`. The packet carries `results/smoke/manifest.md`, the executor's map of where each registered
  quantity is computed; the checker verifies it and still opens the files. It traces each registered quantity, sign
  and operand order through the code to the smoke rows.
- After a failed check, check again once the fix (code, smoke, configuration or prereg) is in, by continuing the same
  call: write `$D/calls/launch_1/recheck_N/PROMPT.md` (the `diff` of code/ and prereg since that check, the new smoke
  lines, the issues the last check raised; "check each raised issue and every changed function; do not re-trace
  unchanged code"), copy the changed files into `$D/calls/launch_1/` and `cxlr "$PWD/$D/calls/launch_1"
  "$PWD/$D/launch_N.md" "$PWD/$D/calls/launch_N.jsonl" "$PWD/$D/calls/<last jsonl of this thread>"
  recheck_N/PROMPT.md`. An unchanged passing check is not repeated. The resume functions refuse a thread whose last
  call read over 1.5M input tokens: then a fresh `cxl` on a new packet (what changed, the open issues).
- `ok_to_launch: true` for the hash in smoke.md -> you run `bash experiments/<E>/code/launch.sh`, the path written out
  (hooks/launch-guard.py refuses it without a passing lock and a passing check newer than code/) (registered jobs whose code passed
  its smoke) and set `status: running`; false -> a fix round, smoke again, check again.

### 6. Score
- When every run of E has an end line: retried shards count by their latest successful run (a retry has its own
  run_id and `"supersedes": "<old run_id>"`; failed attempts stay).
- Then `bash $D/code/finalize.sh` unless `results/finalize.done` names the current set of end lines (finalize.sh
  writes it when it succeeds), and `python scripts/score.py $D --out $D/verdict.json`.
- A verdict rule score.py rows cannot express (per-subgroup regions, adjusted bounds, an ordered action over several
  regions) is named in the prereg as such: the locked analyzer in `$D/code` writes `results/verdict_record.json` (each
  input number, each gate met or not, the action) and is the verdict of record; score.py still runs on the rows it can
  express and its `hold` there is not a finding; the auditor recomputes the analyzer's verdict from the retained
  inputs. The reviewer rejects a prereg that leaves this unsaid.
- A `problems` list means the result is not decisive: data problems go to an executor fix round; `"lock_ok": false` is
  yours (was the prereg edited? restore it or revise as in step 4).
- For detached runs, you set report.md `status: done` with the score line.

### 7. Audit
Codex, blind.
```
P=$D/calls/audit_N   # $D/related.md as in step 3 if the experiment had no review
python scripts/packet.py $P CHARTER.md process/frontier.md $D/related.md $D/prereg.md $D/prereg.lock $D/code $D/results $D/jobs.jsonl scripts/score.py \
  --exclude 'verdict*.json' --blind
sed "s/{E}/$E/g" prompts/auditor.md > $P/PROMPT.md; cp templates/audit.md $P/audit_template.md
python3 scripts/directives.py audit > $P/directives.md
cx "$PWD/$P" "$PWD/$D/audit_N.md" "$PWD/$P.jsonl"    # the full-run audit of a scored verdict with new analysis code (astra); same audited analyzer, other audits, re-audits: cxm (sol)
```
- Audit what a decision rests on: an experiment with win / kill rows, or a number a later prereg, a claim or a
  deployment choice will cite; once, before the first reliance, including whether it reproduces under the conditions
  it will be used in (machine type, build, engine).
- A run with neither (a build, a probe, a feasibility count nobody cites yet) gets `"audit": "not run: nothing rests on
  it"` and closes as unscored (no verdict); before something first relies on its number, verify the number from its
  retained inputs and procedure (an audit of that count).
- Every scored verdict still needs a passing full-run audit.
- A re-audit after a fix gets the previous audit in the packet and checks its findings and what the fix changed, not
  everything again.
- Never in the packet: report.md, the PI's notes, RESEARCH.md, earlier verdicts or audits (a re-audit gets only its
  own previous audit). `--blind` also blanks verdict values printed inside logs and nested results (check its
  `redacted` counts).
- A failed audit: fix (executor), re-score, re-audit (N+1). An outcome keeps a failed validity audit visible
  (`"audit": "fail: <why>"`) wherever it is cited.
- report.md answers every finding of every audit by number: `- Audit N finding k: rerun | corrected estimate <old ->
  new> | scope narrowed <how> | caveat <the sensitivity, with its number> | rejected — why`; a finding that moves an
  estimate keeps that number next to the verdict.

### 7b. Setup correction
(a suite version bump, a fixed scorer, harness, arm or baseline)
- List the queued runs, archived rows and claims that used the old setting, and record for each retain / relabel /
  rescore / regenerate / retire with the reason (process/observations.md).
- A study importing rows checks their suite version.
- When the defect is in a shared harness or a kind another project could repeat, report it to the kit (`issue.py
  report`).

### 8. Close
Checklist from the records.
- A scored experiment is closed only with a passing audit, a final report.md status (done / failed / infeasible), its
  "Breakdown and outputs" filled for every registered level and "Against published work" filled from the audit's
  `published` lines (its scope carried into the claim and methods.md). Until then RESEARCH.md and every summary call
  its verdict "not final (audit / breakdown pending)".
- Abandoned work is closed with its reason.

Checklist:
- **processes**: no helper, loop or driver of E is left (watch.py ends `bg` helpers of E; end any other by pid).
- **cleanup**: every file E created that nothing will read again is deleted: temporary files, caches, smoke leftovers
  not cited, copies on other servers, task-only models / datasets / checkpoints (keep what the audit and the report
  cite: code/, results/, logs, jobs.jsonl). The executors' report.md "Cleanup" lists are checked; anything they left
  without a reason is removed now. The outcome line records `"cleanup": "<freed, kept: why>"`.
- No run of E whose last jobs.jsonl line is `running` (else wait, or end it: confirm the process / job is gone, then an
  end line `"status": "abandoned"`).
- A rerun, void or supersession for a setup reason adds to the outcome line `"rerun": {"trigger", "caught_by",
  "stage", "jobs", "gpu_h_spent", "gpu_h_extra", "reusable"}` (unknown stays "unknown").
- The outcome line carries `"finding"`: one sentence on what the run changed beyond its registered verdict (a better
  rival found, an explanation eliminated, a new direction), with its evidence path, or "none"; the verdict is never
  edited for it.
- The outcome line has every field of templates/outcomes.example.jsonl (computed and auditor verdict, audit pass,
  evidence paths; `"audit": "not run: <why>"` when nothing was scored).
- A claim becomes supported / refuted only when the evidence supports that claim in that direction and is an
  experiment whose last audit says `pass: true` (legacy: audit.json), or a citation in refs.jsonl with
  `verified: true`; otherwise it stays hypothesized.
- Claims link the experiment as evidence; kill -> graveyard (next free `G-` id, with `revive_if`).
- The result is read per level (verdict.json `checks[].by`, report.md "Breakdown and outputs"): the outcome note says
  where the claim holds and where it fails (task, model, setting, constraint) and what the outputs and signals show; a
  win carried by one level is recorded as that level's result.
- A thesis whose retire condition the audited evidence now meets (or that its last results put at noise level on
  every route) -> a decisions row quoting the condition and the evidence, for the user.
- RESEARCH.md: Now no longer lists E, its GPUs or its answered decisions (decisions.jsonl rows closed by id); Recent
  gets one line, with the audit's `scope` (never broader).
- `process/observations.md` gets what E measured (number, interval and the levels where it differs, audit status,
  failed tests, without our explanation) unless a claim now explains it; then `python scripts/history.py`.
- **what method does it enable**: for every claim this close makes supported (or an audited finding the charter calls
  a mechanism), write in `process/methods.md` (templates/methods.md) one entry: the finding id, its evidence and
  limits, and either a method design (the intervention, how it uses the finding, where it should win and fail, the
  strongest existing method at the charter's matched cost) or the specific reason none follows (outside the scope ->
  a decisions row for the user).
  - Each worked design goes to the gate as a PI candidate, an unworked idea to the next batch as a lead (step 1,
    **PI leads and candidates**).
  - A design attempt per finding is required; an experiment per finding is not.
  - The entry is written at this close by the PI, a few lines; "none: <reason>" completes the method field (the
    finding id, evidence and limits stay, and an out-of-scope reason still gets its decisions row); no separate design
    calls or campaigns over old findings.
  - An old "none" is reopened only when its recorded reason changes.

### Step 8: Portfolio
**Portfolio** (at every close and before choosing areas):
- List in Now the topic of each of the last six first tests, and per active charter goal its last first test and the
  last decision it changed.
- Before a fourth discretionary start on one topic within six, the next start goes to a qualified first test of the
  longest-waiting goal (the user's parallel goals first); if none qualifies, the next batch is scoped to that goal and
  Now records its blocker.
- After two follow-ups on one object (design turns at the gate count too), the next discretionary GPU start goes to
  another topic. The question is not dropped: a candidate the gate rates strong or moderate goes on by the step-1
  repair, Design route and PARK rules and takes the next start after the outside test. The limit stops re-explaining
  one weak pattern, never a strong question with a fixable design.
- A registered decisive step, a validity repair or a run the user asked for is finished first, with its basis quoted.
- Never a quota of GPU-hours, never seeds, model swaps or renamed arms as "another topic", never a lower bar for the
  outside test.

### Step 8: Decision review
**Decision review** (Codex reviews what the PI chooses next; the PI still decides):
- At four points only: choosing a batch's areas; choosing the next start for a free lane when more than one qualified
  option exists; continuing a line after a HOLD / KILL or past the Portfolio follow-up limit; recording the scope of a
  user direction.
- Write `process/decisions_calls/<id>/decision.md`: the decision, 2-4 options (one of them the best option on another
  goal or topic), each with the decision it would change, readiness and cost, and the Portfolio lines; **not** the
  PI's choice. Copy CHARTER.md, process/frontier.md, RESEARCH.md, process/directives.md there,
  `cp prompts/decision_review.md <dir>/PROMPT.md`, `cxl <dir> <dir>/review.md <dir>/review.jsonl` (effort low, no
  search: the records are in the packet).
- Compare with the PI's choice: same first -> go; different -> a decisions.jsonl row with both reasons, the PI
  decides; a `violations` line is fixed or overridden with the quoted basis.
- A free lane waits for the review at most 15 min: past that the PI starts its choice and reads the review before the
  next decision.
- Once a week (a Now line), count the disagreements and which side later results supported.

After a hold or kill: the same test is not repeated at a larger size or with more seeds; any follow-up is a new
candidate for the value gate, with the unresolved decision it settles.

Abandoning an experiment: same checklist with outcome `abandoned`, the reason, null verdicts, and the resources it
held released in Now.

## Project track (advancing the project, not only finding gaps)
When the charter has a project to finish (a method to deliver, a system to improve), `process/milestones.md`
(templates/milestones.md) lists the milestones (goal, acceptance, incumbent, depends_on, status) and their blockers
(the milestone, the stuck question, its evidence, the decision it blocks); the user sets or approves them (a
decisions row). Without the file the loop only looks for gaps. Gap scouting runs alongside, never instead.
- **Blockers first.** A blocker of an unlocked milestone (every depends_on done) is worked on without a scout batch or
  value gate: the user already put it there. The PI writes its prereg (step 2) at once, with alternatives that answer
  it; the review asks whether every outcome changes the milestone decision (one that changes none is rewritten, not
  run). Methods from findings (step 8) that bear on a blocker are tried on it first.
- **From a win to a milestone.** A supported method is integrated into the project's codebase (a commit, its
  regression tests passing, the diff reviewed by Codex against the experiment), then evaluated with one locked prereg
  over the milestone's full matrix: arms = the method, the incumbent, the baselines and ablations; the grid of
  settings the acceptance names; the acceptance as its win / kill rows. The milestone is done only when that
  evaluation's audit passes and the acceptance holds: milestones.md records the commit, the experiment and the
  evaluation, a decisions row tells the user, and the milestones that depended on it unlock.
- An attempt that fails returns the blocker with what it ruled out; the blocker stays open until a test settles the
  decision or the user changes the milestone. RESEARCH.md Now names each unlocked milestone and its next step.

## Moving to another site (machine, container, or a session elsewhere)
The research (history, ideas, context, memory, decisions) is in the committed files; the move carries only them and
rewrites the machine facts. A fresh session on the same machine needs none of this: the hook's Resume is enough.
- **Leaving** (in the old session, before it ends):
  - runs that cannot keep going -> the pausing rule; what the next site needs to resume them (partial results,
    checkpoints) goes to storage the next site can read (a shared disk, or copied there), its paths in Now, and you
    check from the next site that it opens before this session ends;
  - runs that keep going (Slurm, another server) stay open; Now names, per run, where to check it and how to bring its
    end line and results to the new checkout (their jobs line carries the submitting `host`);
  - end every call and `bg` helper of this machine by its pid and remove their lines; `python3 scripts/watch.py
    --reconcile`; lessons not yet written -> process/memory.md; Now: "moving to <site>; next action ...";
  - `git add -A && git commit && git push`. The old site's block stays in sites.md.
- **Arriving** (every move, also to a site used before):
  - pull the repository and the template clone, then `bash hooks/session-start.sh .` (the Resume printed at startup
    predates the pull);
  - no Resume at startup in this very container or machine -> `python3 <template clone>/scripts/install_hook.py` once
    there, then reopen;
  - a `NEW SITE` line -> write this machine's block in process/sites.md from the values it found (KIT_SITE or the host
    name as the first name; a container: add its id or set KIT_SITE; `- Download:` how models and datasets are fetched
    here: on a login node with a per-user memory cap, a CPU Slurm job, never the login node) and its `## <site>` section
    in site_notes.md (our GPUs here, scratch disks, what must not be written to a shared network disk), and
    process/site_status.<site>.sh
    when runs here need a probe;
  - `pip install -r <template clone>/requirements.txt`; commit; then continue Now;
  - `away` wakes name runs and calls of the old machine: bring each one's end line and results over as Now says, then
    `--ok` it.
- Containers the project creates (for a session or for runs) get `-e IS_SANDBOX=1`, so the Claude CLI accepts
  bypassPermissions as root there; a container made without it gets it per call (`docker exec -e IS_SANDBOX=1 ...`).
  They also get `--init --security-opt seccomp=unconfined --security-opt apparmor=unconfined`: `--init` reaps ended
  processes (no zombie calls or runs), and the two security options let Codex build its read-only sandbox (bwrap needs
  user namespaces). A container made without them runs Codex only through a wrapper that drops `--sandbox`; read-only
  is then a prompt instruction, not enforced: record that in sites.md and recreate the container when convenient.
  Write the create line in that site's block.
- watch.py judges only this machine's pids and Slurm jobs (`pid@host` lines, jobs' `host`); another machine's, and
  Slurm when it is not reachable here, wake as `away` lines. Codex / Claude session ids (`cxr`, `clr`) do not resume on
  another machine: start a new call from the brief.
- One PI at a time per project: the leaving session ends before the arriving one acts. Two machines on one shared
  checkout (a network disk) are still one PI; the other machine runs jobs only.
- Nothing durable waits for the move: the hourly check commits and pushes the records, so a container that disappears
  loses at most an hour of records.

## Context
- Read short outputs only: report.md, review_N.md, audit_N.md, verdict.json, scout lists. Never tail logs or read code;
  send that to an executor (fix round) or the auditor.
- The PI cannot run `/compact`; the session compacts itself when the context is full. .claude/settings.json sets
  `CLAUDE_CODE_AUTO_COMPACT_WINDOW=400000` (user 12-10: compact at ~400k instead of up to 1M); it takes effect when the
  session next starts, and only for a session opened at the project root.
- So the records are current before every turn ends, and Now carries what a summary loses: the method in use (one
  line), what just finished, any reply owed to the user, the next action. The user may open a fresh session daily.
- After a compaction the hook brings back Now, the newest active directives (first line each), open runs and open
  decisions in under 9,000 characters (a longer hook output reaches the model only as a 2 KB preview); when it says
  more exist, or the preview note appears, run `bash hooks/session-start.sh .`.
- Numbers you report come from report.md / verdict.json, never from the summary.

## Keeping up with the kit
Nobody updates a project for you; the template only publishes.
- When the template clone has a commit newer than CLAUDE.md's `Kit:` line, open **UPGRADING.md in the template clone**
  (not a copy) and do what it says.
- Apply it in the same wake, before new scouting or launches: every row after `Kit:` in order (copy the named files,
  do what the row asks), then set `Kit:` to the clone's HEAD.
- `watch.py --lanes` prints `KIT BEHIND` on every wake until this is done.

## Problems with the kit itself
Report every kit gap, at once: a kit file that misbehaves, and any helper script, workaround or standing rule you are
about to add because the kit lacks it:
`python scripts/issue.py report "title" --body-file f.md` with what happened, the evidence and the smallest fix; then
work around it locally. The template session answers with `fixed`; adopt it, then `python scripts/issue.py done <id>`.
