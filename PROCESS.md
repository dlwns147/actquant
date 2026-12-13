# Research process (session mode)

One Claude session — the **PI** — runs a project. Fresh model calls do the work around it: Claude executors implement
and run experiments, two scouts (both start from the recent literature, on rotating areas)
propose questions blind to each other, both models run the value gate that tries to retire each one before it gets
an id, the two models take turns as the author of preregs (the other reviews them), and read-only reviews and
audits go to the model that did not write what is judged.
There is no engine and no orchestration code: the flow is carried by this procedure and by the records below. The
only scripts are helpers that make no decision: `scripts/score.py`, `scripts/packet.py`, `scripts/history.py`,
`scripts/literature.py`, `scripts/issue.py`. The old engine is in the template's `reference/engine/`, for reference only.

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
| Scouts | `cx` and `cl` (below), read-only, two stages (the second resumes the first); sources and areas rotate every batch | Codex stage 1 gpt-6.2-sol / medium (`cxm`), stage 2 also sol / medium (`cxmr`; user 12-13: astra in stage 2 plus the gates would fill the Codex window in about 3 days); Opus / medium, $5 cap (repairs: sol / Sonnet medium) | stage 1: the charter + one source (literature slice or observations); stage 2: the other source; never the claims or theses | `scouts/<batch>/codex.md`, `claude.md`, `roles.txt` |
| Value gate | both, `cx` and `cl`, fresh calls, blind to each other | as the scouts | anonymous candidates + theses + records | `scouts/<batch>/gate_codex.md`, `gate_claude.md` |
| Prereg author | the model whose scout proposed the candidate (`keys.md`); PI, methods.md or user candidates: Codex for odd E numbers, Claude for even (user 12-13: both models design, as both propose). Claude = the PI; Codex = `cxm` / `cxmr` on its own author thread, the PI saves its block verbatim | Codex gpt-6.2-sol / medium | the claim, gate lines, records | `experiments/E/prereg.md` (via the PI) |
| Reviewer, fix check | the model that did not author the prereg, read-only | Codex: sol medium (`cxm`), fix check sol low (`cxl`); Claude: Sonnet (`cls`) | a review packet | `experiments/E/review_N.md`, `fixcheck_N.md` |
| Executor | `claude -p`, a fresh call per brief | Sonnet / low for no-code calls (submit, collect, re-score, report); Sonnet / medium otherwise; Opus / medium only with the brief's reason line (step 5: untestable new code, the same failure twice, an audit logic finding); $ cap per call (PI sets) | its brief, the prereg and the code it names | code/, results/, jobs.jsonl, report.md |
| Auditor | `codex exec`, read-only, blind (the executor is a Claude) | gpt-6.3-astra / medium for the full-run audit of a scored verdict whose analysis code is new; gpt-6.2-sol / medium (`cxm`) for a verdict from an analyzer an astra audit already passed (same commit, other setting), other audits and re-audits (user 12-13) | an audit packet (no report, no PI notes) | `experiments/E/audit_N.md` |

**Effort cap: medium.** Every Claude and Codex call runs at effort medium or lower, ad hoc ones included (a
user-requested survey, a one-off review or cross-review, a script that calls `codex exec` or `claude -p`); mechanical
calls (launch checks, decision reviews) run at low. Never high / xhigh / max. The PI session too: `effortLevel:
"medium"` in `.claude/settings.json` (templates/claude_settings.json). Codex never runs
code or experiments. Claude calls start with `--setting-sources user`: they never load the project's CLAUDE.md or its
hook, so everything they need (directives in their scope, site notes, GPUs) goes into their brief.

## Records

| File | Who writes, when | Size |
|---|---|---|
| `CHARTER.md` | the user; the PI folds research the user asks for later ("also consider X", a new goal, area, priority or criterion) into section 1 at once (organized: main goal / areas / how work is chosen / rules), the words verbatim and dated in `process/goal_sources.md`, with a Changes line | |
| `process/goal_sources.md` | PI: the user's research directions verbatim, dated, with ids (templates/goal_sources.md); never edited (a log); CHARTER section 1 is the one current version: each new direction is folded in at once; only the affected clauses are rewritten (not appended), each citing its governing ids (`G-n, replaces G-m`), with the date, old ids, new ids and the change in process/CHANGELOG.md; a PI inference is never written as a user requirement without the user's confirmation | |
| `CLAUDE.md` | built from `templates/CLAUDE.md` (kit sections + `project:` fields); rebuilt at every kit update | <= 4.5 KB (kit part ~3.8 KB) |
| `RESEARCH.md` | PI, rewritten after every decision: **Now** (the method in use, what runs with run ids and assigned GPUs, what to do when each ends, what just finished, any reply owed, what will wake you, next action) / Standing / Queue / Recent (last 10) | <= 5 KB |
| `process/directives.md` | PI, **before** acting on any user instruction about how to work (process, reporting, resources, call rules; research content goes to CHARTER.md): id, date, scope, the user's words verbatim; your reading of them as a separate `PI reading:` line (a reading that narrows scope beyond the words waits for the user's confirmation, as a decisions row); superseded ones under Retired. **One current set** (12-13: two projects held 37 and 49 active directives, 15-20 KB; the hook showed the newest half, and live rules sat under Retired). Every original entry is kept verbatim (id, date, scope, words), Active or Retired. A new directive is compared with every active one: a later instruction replaces only the clauses it explicitly changes; unaffected obligations, exceptions and scopes stay (rewrite the old entry's current reading, citing both ids, and move only a fully replaced entry to Retired with `superseded by D-n`). Where precedence is ambiguous, open a decisions row and meanwhile continue compatible work, assuming no new permission and dropping no restriction. Retire a clause as `kit <commit>` only when that commit covers its full scope for every affected role. Never drop a requirement to meet the size cap: merge overlapping readings instead, citing all ids. The hook prints `DIRECTIVES INCOMPLETE` when not all of Active fits: read the whole file before any decision, dispatch or launch, and consolidate in that wake. Every role gets its directives whole: `python3 scripts/directives.py <scope>` (scopes PI, exec, audit, scout, gate; `all` always included) builds the executor brief, the scout and gate packets | active <= 3 KB |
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

State lives in these files, never only in the conversation or on one machine. Templates: `templates/`. The project is
a git repository with a remote (templates/gitignore): everything above is committed except machine state
(calls_running.txt, helpers.txt) and large raw files, so any machine that clones it resumes from the same records.

## Setup (once per project)
Work from the project root (the folder with CHARTER.md); every command below assumes it as the shell's cwd.
1. `pip install -r <template clone>/requirements.txt` for the Python the session uses; `mkdir -p process experiments
   knowledge/literature scouts`; copy PROCESS.md, prompts/, scripts/, hooks/, templates/; then copy
   templates/CHARTER.md (fill it), templates/RESEARCH.md, templates/directives.md -> process/directives.md,
   templates/claude_settings.json -> .claude/settings.json (merged into an existing one; committed: the Resume hook
   travels with git to every machine and container), templates/theses.md -> process/theses.md, templates/observations.md -> process/observations.md, and write
   process/site_notes.md, templates/sites.md -> process/sites.md (this machine's block), templates/memory.md ->
   process/memory.md, templates/gitignore -> .gitignore (a git remote the next machine can clone); when runs go to
   servers the session cannot see, or the project owns fixed GPU lanes, write process/site_status.<site>.sh from
   templates/site_status.example.sh (watch.py runs this machine's probe, else process/site_status.sh).
   Before the first prereg, the PI fills CHARTER 3b (the evaluation suite) from the papers' own evaluation settings
   and the user's goals, and shows it to the user once; afterwards a user correction of a setting bumps its version.
2. Build CLAUDE.md from templates/CLAUDE.md (kit sections as they are, the `project:` fields filled).
3. The hook needs no per-project install: `python3 <template clone>/scripts/install_hook.py` once per machine adds
   the kit's user-level SessionStart hook (hooks/kit-hook.sh) and, where crontab exists, a cron line for
   scripts/wake.py: every 15 min, a project with no live watch whose session sat idle 45 min gets one PI turn
   (`claude -p --continue`: the hourly check, no background watch); `"wake": false` in kit.json turns it off. It finds the project from the session's folder (the
   root, one root up to three folders below, or the root named in a `.kit-root` file of the session folder) and
   prints its Resume at startup and after every compaction; it
   stays silent in `claude -p` calls and packet folders.
4. `python scripts/history.py`, then open a fresh session and check that "# Resume" appears.

Shell helpers used below live in `scripts/kit.sh` (no decisions): put `source scripts/kit.sh` at the start of each Bash
call that uses them (functions do not survive between calls or a compaction). It sets `CLAUDE` from CLAUDE.md's site
field and defines `cresult`, `track`, `cx`, `cl`, `clr`, `cxr` and `ex` (the executor launcher, step 5).
Every model call goes through `slot` (scripts/slots.py, used by `cx`, `cl`, `clr`, `cxr`, `ex`): it starts when the
machine can take it (this user's calls below cores/3, 4-24, and half of that per project; 1-min load below half the
cores; memory free) and waits otherwise, at low CPU and disk priority. There is no count limit per day or batch:
start what the situation needs; the gate spaces it. `python3 scripts/slots.py status` shows the state.
Background helpers that are not a call or a run (watch loops, queue drivers, pollers, syncs) start only with `bg <E|pi>
<name> <hours> <cmd...>` (kit.sh): registered in process/helpers.txt and ended by `timeout` after <hours>; watch.py
ends a helper when its experiment closes (an outcomes row, no live call naming it and no live run of it; a local
run lives while any process of its process group or session does) and wakes on an unregistered process of the project older than 2 h (end it,
or restart it with `bg`). Nobody leaves a loop running that no record owns.
Remote checks (GPU state, job alive, log tail) reuse one ssh connection per server: the hook adds ControlMaster /
ControlPersist to ~/.ssh/config and every ~/.ssh/*.conf with hosts (configs passed with `ssh -F`); a config kept
elsewhere needs the same block (templates/site_status.example.sh shows the options inline). A fresh connection per
poll through jump hosts costs far more than the poll (12-07: load 18 -> 3.5 on the login node with the same pollers).
A call started in the background is registered for the wait: `cx ... & track "<E or batch>/<role>" <out.md>`
(`ex` does it itself); the line leaves `process/calls_running.txt` when you have read the call's output.
`FORCE_PROMPT_CACHING_5M=1` (read-only calls only): a one-shot call never reuses its cache after 5 minutes, and the
default 1-hour cache write costs 2x the input price against 1.25x (measured 12-06: $10 vs $6.25 per M tokens on
Opus; cache writes were 61% of scout and gate spend). Executors keep the default: they wait on jobs between turns.
`cx <packet> <out.md> <log>` is a read-only Codex call, `cl <packet> <out.md> <receipt.json>` the same for Claude:
any read-only role (scout, gate, review, audit, cross-review) can go to either. Who judges: the model that did not
write the thing judged (executors are Claude, so audits go to Codex; a prereg goes to the model that did not author it; a cross-review
goes to the other model); where the author is hidden or both wrote (scout lists), both judge.
`cresult receipt.json out.md` fails (exit 1) on an error or an empty answer: then the call did not deliver; record
it and decide whether to retry (a new numbered attempt).

## The loop
Exactly one background wait is armed at any time, and none lasts longer than **30 minutes**:
`python3 scripts/watch.py --until <next check HH:MM>` (run in the background). It reads the records (calls in
`process/calls_running.txt`, open runs in jobs.jsonl, the optional `process/site_status.sh` probe of remote servers
and our GPU lanes, templates/site_status.example.sh) and wakes you when a call ends, a run ends or leaves the queue
without an end line, a call's streamed output (`ex`, `cx` logs; never a json receipt) or a run's log stops changing (stalled:
20 / 30 min; runs of an experiment whose executor is alive are left to it), a lane of ours stays idle
(10 min), or at the check time; kit.json `"watch"` changes the minutes. An end or stall that already holds when the
wait starts wakes at once, so nothing is slept through: handle it, or pass `--ok "<text>"` (a piece of the printed line) once its reason is in Now.
A wake whose conditions are all already explained in Now (`--ok`) and nothing else changed is one short turn: the
GPU checker, re-arm, end — no re-reading of records; an explained idle or stall stays `--ok` until the dependency
Now names for it changes (12-10 cost audit: the PI session is ~41% of Claude spend, every turn re-reads ~250-300k
tokens of context, so a turn that decides nothing is pure cost).
Packets: a fact goes into a packet once (never the same facts through HISTORY.md, an index and a PI summary);
a call reads each file once and greps large records (the call helpers' prompt says so).
A continuing session's ordinary wake reads only Now, the WAKE lines and the result section of each changed id (a
report's verdict lines, a call's answer block); the full Resume is for a session start, a compaction or missing
state. Look at files with `head` / `grep` on the lines needed, never `cat` of a whole file or log.
Write in RESEARCH.md Now what the armed wait is. On every wake:
1. Read the hook / RESEARCH.md Now. **Run the GPU checker on every wake** (`python3 scripts/watch.py --lanes`) and
   put its idle / busy line in Now, whatever the wake is about; then look at what the wake is about. **Handle it in this wake**, never at a later
   check: a call that ended -> read it (below), act on its status; a stalled call or run -> confirm with one look at
   its last output lines, end it by its exact pid / job id, record it, and start the fix round or the retry; a run
   gone without an end line -> `python3 scripts/watch.py --reconcile`; an idle lane -> the idle order below.
2. **Hourly check** (also on any wake that has time). It is driven by one recurring scheduled job of the session,
   created at every session start with the fixed text in templates/CLAUDE.md "Hourly check and kit update"; the PI never
   writes its own version (12-13: a self-written hourly prompt dropped the watch, so each step waited an hour):
   - **watch first**: when `--lanes` printed `UNARMED`, the check's first act is to start `python3 scripts/watch.py
     --until <next check>` as a background task (a turn started by cron or a scheduled prompt included), so every
     later call or run end wakes the session at once instead of at the next check.
   - **follow-ups**: every `FOLLOW-UP` line `--lanes` prints (a batch of the last 3 days with no dispositions.md, a
     repair never re-gated, an `accept_if` not applied, a PARK both gates value with no measurement) is acted on in
     this check by the step-2 rules: re-gate, apply, assign the check, or record why it stops (12-13 audit: 8 of 17
     valuable candidates not adopted died on a fix or a cheap measurement already named, not on a verdict).
   - jobs: the last line per run_id counts. For each run still `running`:
     SLURM still in `squeue -h -j <id>` -> running; if squeue itself fails, record nothing and look again next hour.
     Gone from squeue -> ended: rc / run time from `sacct -j <id> -X -n -P -o State,ExitCode,ElapsedRaw,AllocTRES`
     where sacct works, else from the log stamps (`START <epoch> <host> GPUS=..`, `EXIT <rc> <epoch>`; engine-era
     `RLOOP_START_EPOCH` / `RLOOP_END_EPOCH <epoch> rc=<n>`). ssh / local: `kill -0` on the host, else the log.
     `python3 scripts/watch.py --reconcile` does this for every ended Slurm / local run (and any run whose local log
     has its EXIT stamp) and prints what it wrote; ssh runs with remote logs come from site_status.sh "end" lines.
     By hand otherwise: append the end line with `"by": "PI check"` and the evidence (`"from": "sacct"` / `"log"`); nothing
     anywhere -> `"status": "unknown"`; an unknown run stays on the hook's list until you confirm the job / process
     is gone (then an end line `"status": "abandoned"`). gpu_h = gpus × (end - start) / 3600.
   - **pausing** (the user stops GPU work, or a lane is taken back): first copy the partial results of each stopped
     run home, then its end line with `"paused": true`; report.md keeps `status: running` (or `blocked` with the
     reason) and Now says what resumes it. A paused experiment is open: cleanup never touches its copies or results.
   - calls that ended: Claude calls -> `cresult` their JSON receipt; Codex calls -> the `--output-last-message` .md
     (missing or empty = failed). Read only the produced .md.
   - **Never end a wake unarmed**: with any gate, call, run or freed lane pending, the wake ends only after a
     `watch.py --until` wait is running in the background and Now names the next event and what follows it (12-10:
     three lanes idled 2 h 18 min because no wait was armed). A scheduled prompt (cron, /loop) is a fallback, never
     the wait: its text must say "re-arm watch.py" (12-13: a PI driven only by an hourly prompt made every 2-30 min
     step wait up to an hour; `--lanes` now prints `UNARMED`).
   - **GPU checker**: `python3 scripts/watch.py --lanes` at every check and before ending any wake, its output in
     the check line (idle lanes first). A project with GPUs and no probe (`NO GPU PROBE`) writes
     process/site_status.sh before anything else; "no idle lane" is never assumed without this output.
   - **ready buffer**: keep several preregs written ahead (about one per lane of ours) and run their reviews in
     parallel, never one after another, so a lane that frees takes a locked experiment at once instead of waiting
     for a write-review round. Scouting is paced by **distinct untested new questions or mechanisms with a viable first test** (qualified PARK
     checks included); locked comparisons, continuations, added arms and milestone work do not count toward it. When
     that count falls below our research lanes, start **one larger batch** with the PI's leads, even
     if comparisons are ready; one larger batch (several
     fresh areas, the gate on all its candidates at once) rather than several small ones: every batch pays its
     packets again, and batches of 1-3 candidates cost the most per adoption (12-09 usage audit: one project ran 89
     batches in five days). Before a batch, write in Now the count it is paced by (distinct first tests ready or adopted, each assignable to
     its own lane, vs our idle lanes; one question counts once, whatever lanes it holds; report adopted-awaiting-a-fact, in review, locked and launch-checked separately); a batch started while that count covers the lanes is the waste this rule stops.
   - **where GPU work runs** (user 12-11): two kinds of compute. **Dedicated** (servers or GPUs held for us: ssh
     servers, local GPUs) is used first: a ready run goes to a free dedicated lane before anything else. **Shared**
     (a queue others use too: Slurm and the like) is used as fully as its limits allow, at the same time: keep our
     jobs queued there up to the per-user / partition limit in sites.md (`Shared queue:`), so the queue wait runs
     in parallel with the dedicated lanes instead of after them. A queue slot of ours with no job queued or running
     is an idle lane (`--lanes` prints `idle shared:<queue> (k of N)`). A run that has waited in the queue longer
     than it would take on a dedicated lane soon to free may move there (cancel the queued job first, one end line).
     Both kinds take only gated work (the order below); never filler to hold a queue place.
   - **our idle GPUs** (any lane idle in `--lanes`): an idle lane is never an accepted state, and filling it never
     means filler. "Keep the GPUs busy" (from the user or this rule) asks for **more important questions taken through
     the process** (scouts, value gate, prereg, review) to their first tests; never runs picked because they fit the
     lane (sweeps, extra settings, re-measurements, tooling or measurement fixes with no claim behind them, tests the
     gate would rate incremental). Before starting a run on an idle lane, name in Now the claim or thesis it moves;
     a run that moves none is not started. Before assigning a lane (a probe or an already-locked run too), record in
     Now: the experiment, its priority letter below, the current goal source and deliverable component (CHARTER 1.1),
     the nearest tested parent, what remains unknown, and the different actions its outcomes would cause; check
     existing results first. A lock establishes readiness only, not priority.
     (a) An explicit current user assignment, or a necessary next step of a user-approved unlocked milestone
     ("Project track").
     (b) The cheapest informative **first test of a new important question or mechanism** that passed the value gate
     (prefer distinct questions before giving one several lanes), qualified PARK checks included (value gate,
     "Continuations and PARK").
     (c) If first tests do not fill the lanes: **propose many** at once, in parallel with preparing ready experiments:
     a scout batch aimed at an open deliverable component or a field-level question it depends on, on areas not
     scouted in the last three batches, plus the PI's leads, several per idle lane, through the gate to
     their cheapest first test; the PI's ideas go to that batch's scouts as leads (below), not as candidates. When a
     search dries up, rotate to another authorized open question.
     (d) A comparison or continuation only when it resolves a specific outstanding acceptance decision of a
     component or clears the continuation rule; never the last free lane for a long comparison while a first test is
     being prepared.
     If no eligible work exists, record the blocker, the active search or design work and the next wake: GPU
     utilization never relaxes eligibility. A family the gate rejected (the same parent or mechanism) goes back only with something new
     named in the candidate: an observation, a contradicting paper or a different intervention; an idle lane alone
     never reopens it, nor a parked one (this holds for every batch, not only idle-lane ones: a scout area or PI
     candidate that is a rejected family with nothing new is not sent to the gate). Never more seeds or units of a test that ran, never a
     candidate the gate did not pass. While a lane is idle, the next (c) starts in the same wake, on different areas (a new area needs no new observation, but every
     candidate is still screened by parent and mechanism, whatever the area) or with a different source (field-level questions from the charter, recent papers of the last
     weeks, our unexplained observations), and the next batch's candidates are prepared while a gate runs; the PI never waits idle
     on one gate. "Blocked on: no gated candidate" is not a state to wait in. When a lane still cannot be filled,
     write in Now what blocks it and what (d) produced. Waiting for a user answer never idles the lanes: only the work that answer decides waits.
   - **processes**: `python3 scripts/slots.py status` in the check line; every `stray` line of the wake handled
     (ended, or restarted with `bg`); helpers.txt holds only helpers whose purpose is still open.
   - **cleanup**: `bash process/site_cleanup.sh` when the project has one (templates/site_cleanup.example.sh: our
     temporary files, caches, copies of closed experiments on other servers, task-only downloads); record the freed
     space in the check line. Storage over 90% of a disk or quota is handled before anything else is started.
   - `python scripts/issue.py list`; `git -C <template clone> pull && python3 <template clone>/scripts/install_hook.py --no-push-only` (user
     notification settings off, applied without a restart) -> newer than `Kit:`? follow the clone's UPGRADING.md.
   - `python scripts/history.py` (it also prints the model spend of the last 24 h from scripts/cost.py — Claude calls by role, the PI
     session's own spend, Codex fresh / cached tokens by role and the Codex plan window with its rise per hour, $ per
     claim adopted and per experiment closed — and appends it to process/spend.jsonl: put it in the check line; a role
     whose spend bought nothing for a day is the next thing to change; a Codex window that would fill before it resets
     is reported to the user); then commit and push the records (`git add -A; git diff --cached --quiet || git
     commit -qm "records <time>"; git push -q` — pushes an earlier commit whose push failed too). Also right after a
     decision or a user instruction you would not want to lose with the session.
3. Act (below), update the records, re-arm the wait, end the turn.

## One idea, end to end
1. **Questions** (the step that decides the project's quality; most of a batch should not pass).
   - **Theses first.** `process/theses.md` (templates/theses.md) holds 1-4 directions: the field-level question a
     paper would answer, the competing accounts, the strongest prior result, the contribution if resolved, the
     retire condition. Every adopted claim moves one of them; with none yet, the first batch's job is to propose
     them (opening or retiring a thesis: a decisions.jsonl row for the user, not blocking). A thesis still
     `proposed` may get feasibility work; a decisive prereg under it is locked only after the user's activation
     (cite the decision row in the prereg).
   - **A direction the user added** (CHARTER.md section 1; verbatim in process/goal_sources.md) is recorded at once and taken up at
     once, never parked. Quote it and record its scope: adds an area, raises a priority, asks for a bounded sequence
     (its end event), or suspends a named goal. "First", "also" or "one more comparison" keep every other active goal;
     only an explicit "only X" / "stop Y" suspends one, and a bounded sequence restores the previous portfolio when it
     ends (12-09: "why are these three areas thin" was turned into "every batch from these three", and a "parallel"
     track got no run for 12 h). Then: a field-level question -> a thesis (the user asked for it; the row records it); a topic
     or area -> the next batch's areas and a RESEARCH.md Queue item; **a request to find gaps or propose methods** (to
     the PI or the kit) -> a Queue item `R: <goal_sources id> <words>` that names its batch; it runs as the next
     ordinary batch (`$B/areas.md` names the request; its gaps go through the gate and repair below), never as a
     notes file, a project-made script or a one-off PI batch, and it closes only when every gap it produced is
     tested (an outcome) or finally not adopted after repair (12-12: three "why no method from these gaps" requests
     were recorded as readings, followed by one-off batches and a notes file, and came back); a literature survey the user asks for -> every
     reader's PROMPT ends with the literature_reader.md searches-block instruction, `literature.py add` files each
     answer, the merged result (papers, equations, numbers, gaps, disagreements) goes to `knowledge/surveys/<date>-<topic>.md`
     with a link from its process/goal_sources.md entry, and the frontier rows it changes are updated (12-10: a user-requested
     12-paper survey stayed only in its scout folder, so later scouts and gates could not find it); a new goal or criterion -> what it changes
     (theses, baselines, what counts). The experiments it leads to pass the ordinary rules before launch — the
     value gate for a new question, the prereg's `Parent` and `Strongest comparator` for a follow-up (12-09: one
     project ran 18 experiments on one method from step-by-step user requests, none gated, the strongest published
     method never run). When the user asks for a specific run the gate would reject, say so once in a decisions row
     (the gate's reason) and run it if the user keeps it; the row is the record.
   - **Frontier first, then gaps.** Never pick a target or component first and then look for gaps in it. Before
     choosing a batch's areas, `process/frontier.md` (templates/frontier.md) must be current: for each charter goal,
     the methods that work best now on its metric at matched cost, with numbers, what limits each, and what no method
     does yet. Refresh it (two independent literature readers in frontier mode, Codex and Claude, each blind to the other: one
     packet = CHARTER.md + process/frontier.md when present + templates/frontier.md, the PROMPT ending in "frontier";
     `cxs <dir> <dir>/codex.md <dir>/codex.jsonl` and `cls <dir> <dir>/claude.md <dir>/claude.json` in parallel; the PI
     merges the two ```frontier blocks into process/frontier.md — a row either reader supports with a cited number
     stays; where they disagree on a rank-1 method, a number or a limit, the row lists both with their sources under
     "Disagreements" and the PI checks the cited passage before choosing areas from it; `literature.py add <answer>
     --batch <dir> --by codex|claude` files each reader's papers; `python3 scripts/frontier_check.py` must pass) when it is older than about two weeks, when the user asks for the latest work, or when
     a scout, gate or the user names a method that beats a row. A batch's areas are chosen from frontier rows: write in `$B/areas.md` (before starting the batch) the goal, row (paper id) and open
     point each area comes from, and per area **the measured baseline record** copied from our records: the strongest
     eligible recipe, its matched cost, its executed outcome on our units, the residual damage it leaves and where the
     damaged units are (experiment id, results path); both scouts get it (12-12: all three adopted methods of a week died
     at feasibility because the damage they would fix was not there). Required before adopting a method whose value is repairing a deficit (a
     question from papers or a prediction may be scouted before it); for a claimed contradiction of a paper, the
     record includes a reproduction of its closest row within a tolerance; for a new setting, why the setting matters.
     A method area with no such measurement gets the
     baseline run first (a prereg of type baseline: the strongest recipe on our units at matched cost, its failures
     itemized), before method candidates; and rotate among the eligible open points; scouts and gates get frontier.md and judge every gap
     against it. A row counts as covered only by a candidate whose first test could change that row's ranking or
     best explanation (a batch named for a row that returns a question on another row leaves it uncovered); before
     choosing areas, list per row assigned / proposed / adopted / first-tested from the batch records, and give rows
     with no first test priority over rows already tested (12-10 review: a batch assigned dense W/KV search returned
     state-codec questions, and the dense joint search stayed untested). A PI lead or candidate passes the same check and names its row. A user direction, an underserved
     thesis or an observation the best account cannot explain extends the frontier survey to it (refresh with that
     goal) rather than being dropped; milestone blockers keep their direct path to a prereg. A rejected family still
     needs something new (above), whatever row it is filed under. scout_batch.sh exit 4 = refresh the frontier, then
     choose areas; exit 3 = refresh the chosen area's literature slice.
   - **Run a batch only on a new input**: an experiment closed, `process/observations.md` changed, areas not
     scouted in the last three batches, or idle lanes with nothing ready (the check's (d)). Never on a timer, and
     idle GPUs never lower the bar. `roles.txt` names the new input; the same observations and areas as a batch that
     adopted nothing are not a new input (12-09: ~25 of 60 batches in four days adopted nothing, half the model
     spend). Project-made batch scripts go through the same `cx` / `cl` (the `slot` gate) and this rule.
   - **Inputs** (kept by the PI, no extra model call):
     - `process/observations.md` (templates/observations.md): at every close (step 8) the PI adds what was measured
       — number, interval, audit status, failed tests — **without the project's explanation**, and removes lines a
       claim now explains. This is how the history reaches the scouts.
     - `knowledge/literature/map.jsonl`: one row per paper (result, assumption, endpoint, open, contradicts), filled
       by `python scripts/literature.py add` from every scout and reader answer. `literature.py slice` writes the
       rows of a batch's areas into the packet. When it prints few papers (< 10) or a newest month older than about
       two months, refresh that area first with one **Codex** literature reader (prompts/literature_reader.md;
       packet = charter + the slice; `cxs`: sol, low, live search), then file its answer with `literature.py add`.
   - **Scouts**, blind to each other and to you, in **two stages** (prompts/scout.md, then prompts/scout_stage2.md
     by resuming the same session): one scout starts from the literature slice of its areas, the other from the
     observations, and each commits its first pass before stage 2 hands it the other source. Neither ever gets the
     claims or theses (a record-fed scout proposes descendants of old work); the gate uses them for duplicates.
     Rotate which model starts from which source, and the areas, every batch; `roles.txt` records it.
   ```
   B=$(mktemp -d scouts/$(date +%y%m%d-%H%M)-XXXX)
   A="areas of this batch, from process/frontier.md (limits / open points of the best methods)"   # rotate every batch; include the active thesis with the fewest adoptions in the last two batches
   # a batch scoped to one goal (Portfolio) gets only that goal's frontier rows, literature slice and observations
   # (none -> say so; scouts start from literature): one prolific topic's observations otherwise pull both scouts to it
   # $B/observations.md: process/observations.md newest first; lines of families the last two batches proposed or
   # adopted move to the end (a fresh contradiction of them stays on top); never drop a line
   source scripts/kit.sh; spawn $B/batch.out $B/batch.err bash scripts/scout_batch.sh $B "$A"
   ```
   scripts/scout_batch.sh does the rest and decides nothing: it rotates the seats from the last roles.txt, writes the
   literature slice (stops, nothing spent, when the slice has 0 papers; warns under 10), builds both packets, runs
   both scouts in two stages, files their searches with `literature.py add`, registers itself for watch.py and
   writes `$B/batch.done`.
   A failed role (`$B/<seat>.FAILED`) is retried as a new attempt file. Each scout completes both stages, an empty
   first pass included; an empty final answer carries its documented repair and alternative attempts.
   `candidates.py` writes `$B/counts.json` (candidates per seat and added, outside the blind packet); no acceptance
   quota applies.
   **Trial measure (12-12, six batches from the kit commit that added it):** per batch cohort, followed to closure:
   reviewed experiments launched, results that changed a named choice or retired an option at matched cost, model
   spend and GPU-hours per such result (RESEARCH.md Recent); never the supported fraction (it punishes informative
   refutations).
   **Dry batches.** After two consecutive batches on one component yield neither an adoption nor an actionable
   PARK, stop repeating that search: in the same wake move the scouts to another authorized component or field-level
   question; the PI diagnoses the failed search and resumes it only with a substantively different question,
   intervention, derivation or new evidence; if none exists, report the missing input to the user (decision row).
   Independent work goes on. Do not raise effort or rerun the same scouts. Read the
   gates' reasons and act on the reason: descendants of one parent -> new areas; rival predictions that coincide ->
   keep the question, change the observable or the intervention; the same missing feasibility fact -> measure it
   first. When one pattern rejects most candidates, the directions are spent, not the field: say so in a decision
   row for the user (name what the scope excludes that the rejections point to, e.g. methods in an explanation-only
   charter). The row pauses only the spent directions: other authorized work and the idle-lane order go on. There is **no total budget** (user 12-11): no charter-wide GPU-hour or $ total, no "x % of the budget spent" stop; a charter line of that kind (left from the old engine) is removed. **Per-experiment cap** is the user's number in the charter; never invent or tighten it (a
   quote like "not much GPU" is not a number: ask once). A strong question whose decisive test exceeds the cap is a
   decision row with its cost, never closed as infeasible.
   **Cycle time** (user 12-13): every run is designed to return a readable result within a few hours of wall clock
   (default 4 h from submission to scored rows; the charter's `Cycle:` line overrides with a reason), so feedback
   reaches the next design fast. A larger study is a sequence of such runs, each with its own decision (go on,
   change, stop) written in the prereg before it starts: smallest decisive slice first (fewest units, tasks, arms and
   shortest cap that still resolve the margin), then extensions only if it says so. Parallel lanes count: the wall
   clock, not the GPU-hours, is what the cycle bounds.
   - **Value gate** (fresh calls, blind to each other: Codex on **every** candidate, Claude as below): both lists, and any
     idea-board claim or graveyard entry you want to take up. `python3 scripts/candidates.py $B [--add pi.md]` writes
     `$B/candidates.md` (each candidate as `## K<n>` with its gaps fields, random order, no scout name or rank) and the
     K -> source map `$B/keys.md`, outside the packet; `--add` takes the PI's own `## <source>` sections. A PI or methods.md candidate carries its own novelty
     evidence (a dated search on the component and the operation under other names, the closest paper's method
     passage, our graveyard by mechanism): reuse a dated search that covers it, or search first; when the user asks
     for the latest work, search through today. Scout candidates carry theirs in the searches block.
   ```
   touch knowledge/graveyard.jsonl knowledge/outcomes.jsonl; mkdir -p knowledge/literature
   python scripts/packet.py $B/gate_codex CHARTER.md process/frontier.md HISTORY.md process/theses.md knowledge/claims_index.md experiments/index.md \
     knowledge/graveyard.jsonl knowledge/outcomes.jsonl knowledge/literature
   cp $B/candidates.md $B/gate_codex/; cp prompts/value_gate.md $B/gate_codex/PROMPT.md
   python3 scripts/directives.py gate > $B/gate_codex/directives.md   # the user's rules for gates, whole entries
   cx "$PWD/$B/gate_codex" "$PWD/$B/gate_codex.md" "$PWD/$B/gate_codex.jsonl"
   ```
   Then the Claude gate, blind to Codex's answer, on the candidates Codex rated strong or moderate with a verdict
   other than REJECT (adoption needs both) and on every candidate Codex called MERGE (a MERGE is a factual claim about
   a parent; a second reader checks what the parent tested and whether it is open): `python3 scripts/candidates.py $B --claude`
   copies those `## K<n>` sections, ids unchanged, into `$B/candidates_claude.md`; none -> no Claude call. A Codex REJECT
   is not sent: it goes to repair (below) or ends as settled. On calibration batches (below) it judges every candidate.
   ```
   python scripts/packet.py $B/gate_claude CHARTER.md process/frontier.md HISTORY.md process/theses.md knowledge/claims_index.md experiments/index.md \
     knowledge/graveyard.jsonl knowledge/outcomes.jsonl knowledge/literature
   cp $B/candidates_claude.md $B/gate_claude/candidates.md; cp prompts/value_gate.md $B/gate_claude/PROMPT.md
   python3 scripts/directives.py gate > $B/gate_claude/directives.md
   cl "$PWD/$B/gate_claude" "$PWD/$B/gate_claude.md" "$PWD/$B/gate_claude.json"
   ```
   **Pre-gate attack** for causal candidates only (a WIN or hypothesis that turns on which cause acts): before the
   gate, the other scout seat's thread (`cxr` / `clr`, prompts/scout_repair.md with `objections.md` = "give one
   concrete case where the rival cause produces the same result on these units") attacks once; the author answers
   with a separating intervention or drops it. Method contests and first passes stay independent.
   **Re-gate of a revised candidate: continue the gate call that judged it, not a fresh batch.** A candidate
   revised for a gate's REJECT or `missing` (a design N+1, a recast, a narrowed claim) goes back to the same gate
   thread, which already holds the records it grepped and the papers it searched: write
   `$B/gate_codex/revise_N/candidate.md` (the revised `## K<n>` section, the old one's id, and a 3-line diff: what
   changed, which reason it answers; after a repair, also `objections.md`) and `cp prompts/value_gate_revise.md $B/gate_codex/revise_N/PROMPT.md`, then
   `cxr "$PWD/$B/gate_codex" "$PWD/$B/regate_N.md" "$PWD/$B/regate_N.jsonl" "$PWD/$B/<last jsonl of this thread>"
   revise_N/PROMPT.md`; the Claude gate, when it judged the candidate, the same way with `clr ... revise_N/PROMPT.md`
   (each still blind to the other). Record it in the original batch's dispositions.md. A fresh batch only for a new
   question or when the thread's batch is older than 7 days (12-11: 78 qtopics batches in 48 h, most of them 1-4
   re-gated revisions, each redoing the same literature search: scouts + gates were 82% of its Codex input).
   **PI ideas go to the scouts as leads** (user 12-14: 44 PI candidates in three days, up to four per batch, none
   adopted; the PI's picture took the place of the scouts' proposals). An idea of the PI's own (a hunch, a methods.md
   design, an idea-board claim or graveyard entry to revive) goes into the next batch's `$B/leads.md`, one `## L<n>`
   each: the source (paper passage, observation line, finding id) and the question, in a few lines, no design.
   scout_batch.sh gives it to both scouts in stage 2 only, after their blind first pass; each scout develops a lead
   into its own candidate or drops it with a reason, and repairs it after a gate like any of its candidates. When no
   batch is due and a lead could start a free lane, run one for it (`CODEX_ONLY=1 bash scripts/scout_batch.sh $B
   "<areas>"` with the leads file). The PI may also propose candidates itself (`candidates.py $B --add pi.md`),
   about as many as a scout (0-3; user 12-14: no count is refused), joining a two-scout batch (the script refuses
   --add before a Codex attempt; `--repair` for already-gated candidates).
   - **The gates decide; the PI applies the rule and records it** (user 12-12: no PI judgment between a gap and its
     verdict; no overrides). **Adopt** when both gates say strong or moderate with a verdict other than REJECT
     (0-3; zero is normal). **Repair** every other candidate whose gate line does not say `repair: settled` (a cited
     passage or parent already answers it): incremental, superficial, a split between the gates, a REJECT for design
     or comparator, a PARK without its `missing` fact. Its **author** repairs it, not the PI: `keys.md` names the
     source; write `$B/pk_<author>/repair_N/candidate.md` (the `## K<n>` section) and `objections.md` (every gate
     reason so far, all rounds, both gates, quoted), `cp prompts/scout_repair.md $B/pk_<author>/repair_N/PROMPT.md`,
     then `cxmr "$PWD/$B/pk_codex" "$PWD/$B/repair_N_codex.md" "$PWD/$B/repair_N_codex.jsonl" "$PWD/$B/<last codex
     jsonl of that thread>" repair_N/PROMPT.md` (Claude scout: `clsr` with its last .json; a PI or methods.md
     candidate: a fresh `cls` on a packet of CHARTER.md, process/frontier.md and the repair_N folder; a Claude scout's
     repair: `clsr` on its thread — repairs run on Sonnet, the author's thread keeps its context). The repaired
     section goes to the re-gate below (both gates that judged it; Claude also when Codex now rates it strong or
     moderate). One repair per candidate (a second only when the author brings new evidence: an observation, a
     measurement or a paper the first round lacked), counted only when the gate received
     it: before the re-gate, check that the packet's `## K<n>` carries the author's estimand and WIN / KILL (a summary
     only -> resend the section, same round). The last re-gate packet says `last repair`. Then the verdict stands and
     it is not adopted, unless both gates rate the question strong or moderate and write `accept_if` (a correction
     that preserves the field decision and its decisive rival on the same arms, units, endpoint and budget, verified
     by both gates including any confirmation; a surviving choice among existing configurations is incremental): when both texts agree, or one gate confirms
     the other's in one sol / Sonnet call, it is adopted with that text carried verbatim into the prereg; otherwise
     the open question is recorded and it stops. **Design route** (user 12-13: valuable questions died on design
     defects the prereg stage exists to fix; in three projects about half of the questions Codex rated strong or
     moderate ended REJECT on a rival, comparator or cost objection after one repair): after one repair, a re-gate may
     fill `design` when every remaining objection is about the test, not the question (no cited result, derivation or
     unit-level record shows it settled or unresolvable). It goes to a prereg only when both gates rate the surviving
     question strong or moderate and both `design` lines name the same field decision, decisive rival, estimand and a
     contrast within budget (one gate confirming the other's line in one sol / Sonnet call counts); a gate whose answer
     changed the question or rates it incremental blocks it. Then it is adopted as a provisional claim (kind as
     usual, `- Design route: <batch> K<n>` in the claim and the prereg): the prereg quotes every open gate objection
     verbatim under `Gate objections`, each mapped to its correction or the existing measurement that answers it,
     before review 1; review 1 checks each and blocks on any left open; no lock, probe beyond the step-3 rule or run
     before all are closed, within the same four-review cap (never reset for this design). A question or intervention
     that changes materially goes back to the value gate. **Design repair with
     data**: when both gates rate the question strong or moderate and the only remaining objection is a design one a
     look at our units could settle (do the rival causes separate on some units, is there headroom), the next repair
     slot goes to an executor (Sonnet, read-only on archived results, no new runs) that returns a unit-level contrast
     or the documented reason to retire; a fresh measurement only through the split-PARK rule, at most 2 GPU-h, one per
     question, every result logged, and the later prereg uses units the screen did not touch. `dropped` from the
     author, or `repair: settled` -> not adopted at once. Repairs run in the same wake as the gate answer, all
     candidates of a batch in parallel. **Value split** (one gate strong / moderate, the other incremental): first both gates' threads re-gate it with
     value_gate_revise.md and the other gate's deciding citation in `objections.md`; a shown duplicate retires it, a
     decision left open clears value and the candidate goes on by its design verdicts. **Split PARK**: when one gate says PARK and the other REJECT, but both rate the
     question strong or moderate and both name the same result that would clear every remaining objection and the one
     that would retire it, run that cheapest check (records or derivation first; then a probe) and apply its result
     as they named it; otherwise the split goes to repair. Verdicts as follows (when they differ, take the more cautious). PASS -> a new claim;
     MERGE -> an arm or revision of the named parent claim, only while the parent is open (hypothesized / running); a
     MERGE onto a closed or parked parent is judged as its own claim (the parent's result is its context); PARK -> first a feasibility check, assigned at once (ready buffer, idle order)
     when the gate's `missing` names the one fact, its cheapest measurement and the two different decisions its
     values would trigger (quote them in dispositions.md; a PARK without them goes to repair); its result applies the
     decision the gate named for that value, as written (an
     executor call that counts eligible units and measures attainable precision on development data, no result on
     the question), then a prereg if it holds. A feasibility check with win / kill predictions is reviewed and audited
     like any experiment; a later prereg that rests on an unchecked feasibility number lists it under `Premises` and
     its review checks how it was produced (records cannot establish it -> test it first). A feasibility check that
     fails on our own tooling (a crash, a NaN, a too-coarse implementation) records the failed configuration and the
     redesign or resource it needs, and an executor fixes the tooling in the next round; the question stays open, the claim is not parked for it.
     Write `$B/dispositions.md`: K, source, both gates' verdict and class, repair rounds, the rule that applied, and for every candidate that advances the gates' `shown` and `open` lines (the claim
     carries them; `open` is the prereg's contribution and the prereg quotes both lines with the batch id, so its
     review sees them; a prereg whose question or intervention changed materially goes back to the value gate; papers the gates read go in with `literature.py add`). A
     gate's "published" / "already shown" is never dropped from the disposition. 12-09: a gate found the paper and
     said "the method is published"; the disposition left it out and the prereg went four review rounds first.
   - an adopted method -> kind `solution` with the finding it uses in `parents`; it does not stop at the record: a
     PASS gets its prereg (step 2: the strongest existing method as comparator at matched cost, win / kill rows)
     into the ready buffer now; a PARK gets its feasibility check assigned now, and a pass queues the comparison.
     It stays in RESEARCH.md Queue until it is tested, killed or a decisions row parks it.
   - every adopted candidate -> claims.jsonl (next free `C-` id, kind hypothesis, status hypothesized, `thesis`,
     `root_question`, `value_class` and `gate` = the batch, its estimand, falsifier, source `scouts/<batch>`). A
     `reuse:` of a claim updates that claim by id (keep its evidence and parents); one of a graveyard entry G gets a
     new claim with `"revives": "G-.."` and the old claim ids as parents. A new thesis -> theses.md + the decision row.
   - the scouts' and readers' `searches` blocks are filed by `scripts/literature.py add` (searches.jsonl, refs.jsonl,
     map.jsonl), already in the batch command above.
   - **Continuations and PARK** (12-13: subset ran a registered next band and an audit follow-up with `Gate lines:
     none`; rloop took a MERGE as the parent's next step). A registered next step, an audit recommendation, a MERGE,
     an adopted parent, a prior lock or a general user direction confers no GPU time by itself. For further GPU work,
     give both gates the nearest completed comparison and its result; both must rate the remaining contribution
     strong or moderate and name the decision existing evidence cannot settle. A MERGE that adds no GPU work needs no
     separate gate. Explicit bounded user assignments and user-approved milestone acceptance tests keep their
     exceptions. **PARK**: check records and derivations first; then one development measurement per underlying
     question, at most 2 GPU-h on one lane, only when both gates agree on the missing fact and the two different
     actions; apply the recorded decision at once. A further measurement needs new evidence and a fresh gate. Tests
     with WIN / KILL predictions are still reviewed and audited.
   - **Calibration**, every 4th batch (written with that batch's dispositions, not later): put 4 candidates of recent batches (2 adopted, 2 rejected, shuffled, verdicts
     hidden) in one decisions.jsonl row asking the user to rate them strong / moderate / incremental / superficial.
     It never blocks. Where the user and the gate disagree, add the pattern to CHARTER.md's "Weak for this project"
     (ask the user) and note it in process/CHANGELOG.md.
2. **New experiment.**
   ```
   n=$(ls -d experiments/E-* 2>/dev/null | grep -E '/E-[0-9]+$' | sed 's/.*E-//' | sort -n | tail -1); E=$(printf 'E-%04d' $((10#${n:-0}+1)))
   D=experiments/$E; mkdir "$D" && mkdir -p "$D/calls" "$D/code" "$D/results" && sed -e "s/{id}/$E/" -e "s/{title}/<short title>/" templates/prereg.md > "$D/prereg.md"
   ```
   (`mkdir "$D"` fails if the id is taken: take the next.) Fill every line of the prereg, including `Where`: the
   GPUs you assign (dedicated first, the shared queue in parallel: "where GPU work runs"; ssh GPUs never shared by
   two running experiments; SLURM allocates its own); write the same
   assignment and its release condition in RESEARCH.md Now. Link the claim ids (`planned`, not evidence).
   **Author** (user 12-13: both models design, as both propose; the PI only patching reviewers' fixes was the
   failure): the model whose scout proposed the candidate (`keys.md` of its batch); a PI, methods.md or user
   candidate: Codex for odd E numbers, Claude for even. Write `- Author: codex | claude` in the prereg. Claude author
   = the PI, as below. Codex author: the PI writes `$D/gate.md` (the claim, both gates' shown / open / design lines,
   every open objection), then `python scripts/packet.py $D/calls/author $D/gate.md $D/related.md templates/prereg.md
   CHARTER.md process/frontier.md process/theses.md experiments/index.md <records the claim cites>`, `sed
   "s/{E}/$E/g" prompts/prereg_author.md > $D/calls/author/PROMPT.md`, `cxm "$PWD/$D/calls/author"
   "$PWD/$D/calls/author_0.md" "$PWD/$D/calls/author_0.jsonl"`; save the ```prereg block verbatim as `$D/prereg.md`
   and fill only `Where` and the claim link. Revisions continue that thread: copy `review_N.md` (and any new
   `results/probes/pN.md`) into `$D/calls/author/rev_N/`, `sed "s/{E}/$E/g" prompts/prereg_author.md >
   $D/calls/author/rev_N/PROMPT.md`, `cxmr "$PWD/$D/calls/author" "$PWD/$D/calls/author_N.md"
   "$PWD/$D/calls/author_N.jsonl" "$PWD/$D/calls/author_<last>.jsonl" rev_N/PROMPT.md`, save the block again. The PI
   does not edit a Codex author's design; it runs the probes the author names (executor, step 3) and the mechanics.
3. **Review** (the model that did not author the prereg): before any review, the author fills the prereg's decision table itself (every outcome region ->
   its action, the boundary cases, the reachable outcome under the rival) and checks it against its own rules: a
   review is not where the design is finished (12-13: first-round pass 6 / 78 and 11 / 79). If every reachable
   outcome leads to the same next experiment or action, do not run it (unless the measurement itself is a required
   deliverable); check first whether existing evidence already determines the action. Then first `python3 scripts/literature.py slice --areas "<comparator and rival paper ids / names>" --out
   $D/related.md` (the literature rows the comparison rests on; reused by the audit), then
   `python scripts/packet.py $D/calls/review_N $D/prereg.md $D/related.md $D/code CHARTER.md process/frontier.md process/theses.md experiments/index.md`
   (+ `$D/results/probes` when probes ran, + any scorer or input the prereg names), `sed "s/{E}/$E/g" prompts/reviewer.md > $D/calls/review_N/PROMPT.md`,
   `cxm "$PWD/$D/calls/review_N" "$PWD/$D/review_N.md" "$PWD/$D/calls/review_N.jsonl"` (sol medium) for a Claude
   author; for a Codex author the same packet to `cls "$PWD/$D/calls/review_N" "$PWD/$D/review_N.md"
   "$PWD/$D/calls/review_N.json"` (Sonnet). The author then decides each issue before any edit — rejected with
   evidence, measure (a probe; the next review waits for its result), redesign, or drop — and only then edits;
   `packet.py` refuses `calls/review_N+1` while an issue of review N has no disposition line, or has a `probe` with
   no newer `results/probes/` file and a disposition other than rejected / removed. Record each issue's disposition in the prereg (`- Review N issue k:
   accepted — <the body clause that closes it> | removed — <the rule / branch / arm deleted> | partial — <what
   remains> | rejected — why`). **Answer, do not just patch** (12-13: in ~160 reviews of three projects the PI
   rebutted once and otherwise added a rule per issue; the added rules made 24 new conflicts). For each issue first
   ask whether the procedure on these units can reach its flip: if not, reject it with evidence that applies to the
   registered units and setup (the next review confirms or reopens it); if a cheap measurement settles it, probe.
   If it can, prefer deleting the rule, branch, stage or arm it exploits over adding one, as long as the design keeps
   the comparator, arms, endpoints and staging needed to separate the rival, reach both WIN and KILL and meet Cycle.
   **Round cap**: review 4 is the last design review (pre-data revisions included). Before it, cut the prereg to the
   smallest decisive design with a standard test, with every outstanding probe's result in the packet; a question or
   intervention that changes materially goes back to the value gate. If review 4 leaves a blocker or asks for a
   probe, or the design later needs another substantive edit, drop the prereg or return the question to its scout
   for redesign; a fix check cannot waive this (12-12: experiments went 4-6 rounds, each reviewing the last round's
   patch). **Return with the measurement** (user 12-13: E-0114 spent its four rounds on a precision fact no one
   measured, then was dropped): when the only blocker left at the cap is a fact a probe measures, run the probe at
   once (an `ex` probe call, or a feasibility experiment within the split-PARK budget); its result reopens the question
   once as a new prereg (new E, `- Revises: E-old`, the probe in its packet, a fresh four-round cap) without a new
   value gate, unless the result itself retires it as the prereg's decision table said. Once per question; a second
   drop at the cap ends it. Before each Codex call, check the packet and the markers already due yourself (a call spent on a missing
   file or marker is waste); add an approval marker only after its pass. Fix in the body:
   edit the equation, threshold, comparator and action where the executor and scorer read them, and move the
   superseded wording to the revision history; never a note that says "where the text below differs, this rules". A review with no issues is a valid pass. **Any change to the arms, baselines,
   estimand, verdict rule, thresholds or action after a review — including a fix the reviewer proposed — is
   reviewed again** (N+1, with the reviewed version as `prereg.prev.md` in the packet): the next round checks the
   change, and the version you lock is the one a review saw (`- Reviewed: review_N, sha256 <hash>` in the prereg).
   12-09: a sign error a review itself proposed passed to the full run unreviewed; 116 of 116 reviews in four days
   blocked, so judge each issue by its flip and bound, not by the count. An issue without a flip and a bound,
   or one asking for more seeds, samples or units, is rejected without a fix (size counts only when the registered
   precision cannot separate win and kill, and then the design changes, not the size).
   **Sample size first.** Before review 1 the prereg's `Sample size` line states, from the records or a probe, the
   noise of the registered estimand at `Units per arm` (paired SD of the difference, or the binomial SD) and the
   smallest difference the run can detect with the registered test; it must be smaller than the gap between the win
   and kill thresholds. If it is not, change the design (a paired or more direct estimand, more units the budget
   allows, a narrower claim) before review — not over rounds. Use a standard test from the menu in
   templates/prereg.md rather than a custom one (12-10: a non-inferiority claim on 100 items went six rounds, each
   statistical fix opening the next gap).
   **Requested measurements come back as results.** When a review asks for a probe or a measurement, the next round
   starts only with its result in the packet (`results/probes/pN.md`); never resubmit with the measurement promised
   or argued.
   **Redesign, not fallback branches.** When a review breaks a design, change the design; do not add conditional
   fallback branches (`if X fails, then ...`) to keep it alive — each one is a new rule the next round must check
   (12-10: rounds 3-6 of one prereg each reviewed fallbacks added in the round before).
   **Probe** (a review question that needs a fact only running code can give, not argument): when a review issue
   or your own doubt turns on a measurable fact (eligible units, whether a needed tier / combination exists and how
   many, a stored dtype, time or memory per unit, a quantity that may be empty or constant), do not argue it over
   rounds: start a cheap probe call, `ex $E pN sonnet 3` (brief in `calls/exec_pN.PROMPT.md`: the executor prompt, built as in step 5, plus the one fact and how to measure it,
   development units only). It writes `results/probes/pN.md`; the next review round gets it in its packet (the PI checks the receipt and that file; no file = the probe failed). 12-09:
   a design passed six rounds before the build showed its equal-byte tier had no trade, and four more rounds followed.
   **Cross-review** (when you want the other model's read of a scout list, a design or an analysis): packet with the
   answer as `other.md` and the records it relies on, `cp prompts/cross_review.md <packet>/PROMPT.md`, `cx`; same
   disposition rule.
4. **Fix check, then lock.** The fix check verifies that the last review's issues are closed by the edits that
   review asked for; any other substantive edit (arm, estimand, verdict rule, threshold, action, a deletion) goes to
   the next design review within the cap. When the version to lock is not the one the last review passed (`ok_to_lock: true`),
   run the fix check first: `mkdir -p $D/calls/fixcheck_N && cp $D/review_N.md $D/calls/fixcheck_N/ && cp
   $D/prereg.md $D/calls/fixcheck_N/ && cp <the version review_N saw> $D/calls/fixcheck_N/prereg.prev.md && sed
   "s/{E}/$E/g" prompts/fix_check.md > $D/calls/fixcheck_N/PROMPT.md`, `cxl "$PWD/$D/calls/fixcheck_N"
   "$PWD/$D/fixcheck_N.md" "$PWD/$D/calls/fixcheck_N.jsonl"` (Codex, effort low, no search; a Codex author's prereg: `cls
   "$PWD/$D/calls/fixcheck_N" "$PWD/$D/fixcheck_N.md" "$PWD/$D/calls/fixcheck_N.json"`; it checks each issue's
   counterexample against the body clause, not the design again). Any `partial`, `log-only`, `missing` or
   `conflict`: fix the body (or reject with a reason) and run it again. Then add `- Fix-checked: fixcheck_N, sha256
   <hash>` and lock (12-10: in six sampled experiments every final lock followed fixes no review saw, and 7 of 19
   accepted issues were fixed only in part — a margin widened instead of the one asked for, a guard in place of the
   endpoint, a metric renamed with its solve undefined). A substantive change the review did not ask for (new arm,
   estimand, verdict rule) still goes to review N+1.
   **Lock**: `(cd $D && sha256sum prereg.md > prereg.lock)`, only after `- Reviewed:` or `- Fix-checked:` names a
   file with `ok_to_lock: true`; `ex` refuses every call but a probe (`pN`) while the prereg is in review or its lock
   names no passing file (12-13: E-0111 locked and ran over four blocking reviews). A locked prereg is never edited. A change **before any
   data**: `(cd $D && cp prereg.md prereg.rN.md && mv prereg.lock prereg.rN.lock)`, edit, add `- Revision N: date, what, why`, review again, lock again. A change
   **after data**: a new experiment with `- Revises: E-old`.
5. **Execute.** Who does it:
   - **You, directly**, only for work that changes no code and no data: submitting registered jobs whose code
     exists and passed its smoke, re-running `finalize.sh` / `score.py`, `scancel`, filling end lines. You still
     append the jobs.jsonl lines and never read raw logs.
   - **Reuse before new code.** Experiments of one family (same arms or scorer, another setting) run one shared,
     versioned launcher / analyzer (`code/` of the first, or a shared folder the prereg names by commit): a new
     experiment passes parameters, not a re-written analyzer; submit / collect / re-score / report of such runs are
     scripts, and an executor is called only for new logic or a failure (12-13: executors were 45% of Claude spend,
     mostly re-implementing near-identical analyzers).
   - **An executor** for everything that writes or fixes code, data, data loaders or shared helpers, and for every
     failure diagnosis. If you find a bug yourself, you do not fix it: it goes into a fix-round brief, or a prereg
     revision when the registered procedure itself must change (a sandbox comparison, 12-06: the PI that fixed code
     itself changed a shared data loader with no prereg revision in 4 of 4 runs; the executor route reported it as
     `blocked` and it went through a revision and a review).
   - Model by importance, three tiers (user 12-12; the brief's line `Executor: sonnet-low | sonnet | opus — <reason>` decides):
     **Sonnet / low** for calls that write no code: submit a smoked job, collect finished results, re-score, fill
     report.md from results, cleanup (`ex $E N sonnet <cap> low`);
     **Sonnet** / medium for probes, settings / memory fixes, a crash with a traceback, `small` code and new code
     whose correctness a smoke or known-answer test checks;
     **Opus** / medium only with one of three reasons written after the dash: `new code` that such a test cannot
     check (a new algorithm or estimator, numerics, concurrency, a shared helper other experiments read), `same
     failure` (a Sonnet fix round already failed on it once), or `audit finding` (a logic finding of an audit).
     `ex` runs Sonnet unless the brief carries the Opus line.
   The brief is the executor prompt plus what this call needs. Point it at exact files instead of letting it search:
   name the files to read or change (prereg lines, code paths, the helper that failed), and for a fix round quote
   the previous report's status line and the failing step, so the call starts where the last one stopped:
   ```
   { sed "s/{E}/$E/g" prompts/executor.md; echo; echo "## Site notes"; python3 scripts/sites.py notes;
     echo "## Charter limits"; awk '/^## /{f=(tolower($0) ~ /scope|weak|resource|limit/)} f' CHARTER.md;
     echo "## Directives for executors"; python3 scripts/directives.py exec;
     echo "## GPUs: <assigned>"; echo "## This call"; echo "<files to read / change; for a fix round: previous status line and failing step>"; } > $D/calls/exec_1.PROMPT.md
   source scripts/kit.sh; ex $E 1 sonnet 10      # background, streams to calls/exec_1.jsonl, registered for the wait
   ```
   (Opus calls: `ex $E N opus <cap>` with the brief's reason line.) When it ends, `cresult $D/calls/exec_N.jsonl /dev/null` (exit 1 = an
   error or a budget stop: record it in Now) and read only `report.md`; no report.md -> the call ended early: next
   brief says so. A call that stops writing to its stream for 20 minutes wakes you as stalled: one look at the last
   lines of the stream, then end it by pid and start the next call with what it was doing.
   - `running`: the jobs come in through the check.
   - `smoke_pending`: when the smoke job's end line is there, `exec_2` with "continue after the smoke".
   - `ready` (smoke passed, `code/launch.sh` written): **pre-launch check** (Codex, read-only) —
     `python scripts/packet.py $D/calls/launch_N $D/prereg.md $D/code $D/results/smoke scripts/score.py`,
     `sed "s/{E}/$E/g" prompts/launch_check.md > $D/calls/launch_N/PROMPT.md`, (the packet carries
     `results/smoke/manifest.md`, the executor's map of where each registered quantity is computed; the checker
     verifies it and still opens the files), `cxl` (light: effort low, no search) to `$D/launch_N.md`; after a
     failed check, again once the fix (code, smoke, configuration or prereg) is in, by continuing the same call:
     write `$D/calls/launch_1/recheck_N/PROMPT.md` (the `diff` of code/ and prereg since that check, the new smoke
     lines, the issues the last check raised; "check each raised issue and every changed function; do not re-trace
     unchanged code"), copy the changed files into `$D/calls/launch_1/` and `cxlr "$PWD/$D/calls/launch_1"
     "$PWD/$D/launch_N.md" "$PWD/$D/calls/launch_N.jsonl" "$PWD/$D/calls/<last jsonl of this thread>"
     recheck_N/PROMPT.md`; an unchanged passing check is not repeated (12-11: subset ran 29 full launch checks in 48 h,
     385k input each, up to launch_5 for one experiment). It traces
     each registered quantity, sign and operand order through the code to the smoke rows (12-09: a reversed sign
     passed five design reviews and cost a second full run). `ok_to_launch: true` for the hash in smoke.md -> you
     run `bash $D/code/launch.sh` (registered jobs whose code passed its smoke) and set `status: running`; false ->
     a fix round, smoke again, check again.
   - `failed` / `blocked` / `infeasible` / smoke failed, or the call ended without a report: decide in the same wake — a fix round (`exec_N+1`, a short brief of what to
     fix, the cap you choose), a prereg revision (step 4, only before data), or abandon (below).
   Every brief and receipt stays in `calls/`, numbered.
6. **Score**, when every run of E has an end line: retried shards count by their latest successful run (a retry has
   its own run_id and `"supersedes": "<old run_id>"`; failed attempts stay). Then `bash $D/code/finalize.sh` unless
   `results/finalize.done` names the current set of end lines (finalize.sh writes it when it succeeds), and
   `python scripts/score.py $D --out $D/verdict.json`. A verdict rule score.py rows cannot express (per-subgroup
   regions, adjusted bounds, an ordered action over several regions) is named in the prereg as such: the locked
   analyzer in `$D/code` writes `results/verdict_record.json` (each input number, each gate met or not, the action)
   and is the verdict of record; score.py still runs on the rows it can express and its `hold` there is not a
   finding; the auditor recomputes the analyzer's verdict from the retained inputs. The reviewer rejects a prereg
   that leaves this unsaid. A `problems` list means the result is not
   decisive: data problems go to an executor fix round; `"lock_ok": false` is yours (was the prereg edited? restore it
   or revise as in step 4). For detached runs, you set report.md `status: done` with the score line.
7. **Audit** (Codex, blind):
   ```
   P=$D/calls/audit_N   # $D/related.md as in step 3 if the experiment had no review
   python scripts/packet.py $P CHARTER.md process/frontier.md $D/related.md $D/prereg.md $D/prereg.lock $D/code $D/results $D/jobs.jsonl scripts/score.py \
     --exclude 'verdict*.json' --blind
   sed "s/{E}/$E/g" prompts/auditor.md > $P/PROMPT.md; cp templates/audit.md $P/audit_template.md
   cx "$PWD/$P" "$PWD/$D/audit_N.md" "$PWD/$P.jsonl"    # the full-run audit of a scored verdict with new analysis code (astra); same audited analyzer, other audits, re-audits: cxm (sol)
   ```
   Audit what a decision rests on: an experiment with win / kill rows, or a number a later prereg, a claim or a
   deployment choice will cite. A run with neither (a build, a probe, a feasibility count nobody cites yet) gets
   `"audit": "not run: nothing rests on it"` and closes as unscored (no verdict); before something first relies on its
   number, verify the number from its retained inputs and procedure (an audit of that count). Every scored verdict
   still needs a passing full-run audit. A re-audit after
   a fix gets the previous audit in the packet and checks its findings and what the fix changed, not everything again.
   Never in the packet: report.md, the PI's notes, RESEARCH.md, earlier verdicts or audits (a re-audit gets only its own previous audit); `--blind` also blanks
   verdict values printed inside logs and nested results (check its `redacted` counts). A failed audit: fix
   (executor), re-score, re-audit (N+1). An outcome keeps a failed validity audit visible (`"audit": "fail: <why>"`)
   wherever it is cited. report.md answers every finding of every audit by number: `- Audit N finding k: rerun |
   corrected estimate <old -> new> | scope narrowed <how> | caveat <the sensitivity, with its number> | rejected —
   why`; a finding that moves an estimate keeps that number next to the verdict.
7b. **A setup correction** (a suite version bump, a fixed scorer, harness, arm or baseline): list the queued
   runs, archived rows and claims that used the old setting, and record for each retain / relabel / rescore /
   regenerate / retire with the reason (process/observations.md); a study importing rows checks their suite version.
   When the defect is in a shared harness or a kind another project could repeat, report it to the kit
   (`issue.py report`).
8. **Close** — checklist from the records. A scored experiment is closed only with a passing audit, a final
   report.md status (done / failed / infeasible), its "Breakdown and outputs" filled for every registered level and
   "Against published work" filled from the audit's `published` lines (its scope carried into the claim and methods.md);
   until then RESEARCH.md and every summary call its verdict "not final (audit / breakdown pending)" (12-09: results
   were called final with the audit pending and the breakdown empty). Abandoned work is closed with its reason.
   - **processes**: no helper, loop or driver of E is left (watch.py ends `bg` helpers of E; end any other by pid);
   - **cleanup**: every file E created that nothing will read again is deleted — temporary files, caches, smoke
     leftovers not cited, copies on other servers, task-only models / datasets / checkpoints (keep what the audit
     and the report cite: code/, results/, logs, jobs.jsonl); the executors' report.md "Cleanup" lists are checked,
     anything they left without a reason is removed now; the outcome line records `"cleanup": "<freed, kept: why>"`;
   - no run of E whose last jobs.jsonl line is `running` (else wait, or end it: confirm the process / job is gone,
     then an end line `"status": "abandoned"`);
   - a rerun, void or supersession for a setup reason adds to the outcome line `"rerun": {"trigger", "caught_by",
     "stage", "jobs", "gpu_h_spent", "gpu_h_extra", "reusable"}` (unknown stays "unknown");
   - the outcome line has every field of templates/outcomes.example.jsonl (computed and auditor verdict, audit pass,
     evidence paths; `"audit": "not run: <why>"` when nothing was scored);
   - a claim becomes supported / refuted only when the evidence supports that claim in that direction and is an
     experiment whose last audit says `pass: true` (legacy: audit.json), or a citation in refs.jsonl with
     `verified: true`; otherwise it stays hypothesized;
   - claims link the experiment as evidence; kill -> graveyard (next free `G-` id, with `revive_if`);
   - the result is read per level (verdict.json `checks[].by`, report.md "Breakdown and outputs"): the outcome note
     says where the claim holds and where it fails (task, model, setting, constraint) and what the outputs and
     signals show; a win carried by one level is recorded as that level's result;
   - a thesis whose retire condition the audited evidence now meets (or that its last results put at noise level
     on every route) -> a decisions row quoting the condition and the evidence, for the user (12-09: a direction
     kept running on sideways questions after its own retire condition was met);
   - RESEARCH.md: Now no longer lists E, its GPUs or its answered decisions (decisions.jsonl rows closed by id);
     Recent gets one line, with the audit's `scope` (never broader); `process/observations.md` gets what E measured (number, interval and the levels where it
     differs, audit status, failed tests, without our explanation) unless a claim now explains it; then `python scripts/history.py`.
   - **what method does it enable**: for every claim this close makes supported (or an audited finding the charter
     calls a mechanism), write in `process/methods.md` (templates/methods.md) one entry: the finding id, its evidence
     and limits, and either a method design (the intervention, how it uses the finding, where it should win and fail,
     the strongest existing method at the charter's matched cost) or the specific reason none follows (outside the
     scope -> a decisions row for the user). Each design goes to the next batch as a lead (`$B/leads.md`, stage 2
     only); the scouts' first pass stays blind to it. A design attempt per finding is required; an
     experiment per finding is not. The entry is written at this close by the PI, a few lines; "none: <reason>" completes
     the method field (the finding id, evidence and limits stay, and an out-of-scope reason still gets its decisions row); no separate design calls or campaigns over old findings. An old "none" is reopened only when its
     recorded reason changes.
   **Portfolio** (at every close and before choosing areas): list in Now the topic of each of the last six first
   tests, and per active charter goal its last first test and the last decision it changed. Before a fourth
   discretionary start on one topic within six, the next start goes to a qualified first test of the longest-waiting
   goal (the user's parallel goals first); if none qualifies, the next batch is scoped to that goal and Now records its
   blocker. After two follow-ups on one object (design turns at the gate count too), the next discretionary GPU start
   goes to another topic — the question is not dropped: a candidate the gate rates strong or moderate whose REJECT
   names a concrete design flaw keeps being revised in parallel (fix exactly the named flaw, then back to the gate; after a second REJECT for the same kind
   of flaw — a rival that also satisfies WIN — no third verbal revision: run the cheap probe the gate names, or recast it
   as a matched-cost method comparison with the cause as a secondary read, then gate that) and
   takes the next start after the outside test; the limit stops re-explaining one weak pattern, never a strong question
   with a fixable design. A registered decisive step, a validity repair or a run the user asked for is finished first, with
   its basis quoted. Never a quota of GPU-hours, never seeds, model swaps or renamed arms as "another topic", never a
   lower bar for the outside test (12-10 review: one project put 23 of 34 experiments on one track after the user
   asked for two in parallel; another spent three gate rounds explaining one unregistered pattern).
   **Decision review** (Codex reviews what the PI chooses next; the PI still decides): at four points only — choosing
   a batch's areas, choosing the next start for a free lane when more than one qualified option exists, continuing a
   line after a HOLD / KILL or past the Portfolio follow-up limit, and recording the scope of a user direction —
   write `process/decisions_calls/<id>/decision.md`: the decision, 2-4 options (one of them the best option on
   another goal or topic), each with the decision it would change, readiness and cost, and the Portfolio lines;
   **not** the PI's choice. Copy CHARTER.md, process/frontier.md, RESEARCH.md, process/directives.md there,
   `cp prompts/decision_review.md <dir>/PROMPT.md`, `cxl <dir> <dir>/review.md <dir>/review.jsonl` (effort low, no search: the records are in the packet). Then compare
   with the PI's choice: same first -> go; different -> a decisions.jsonl row with both reasons, the PI decides; a
   `violations` line is fixed or overridden with the quoted basis. A free lane waits for the review at most 15 min:
   past that the PI starts its choice and reads the review before the next decision. Once a week (a Now line),
   count the disagreements and which side later results supported.
   A hold or a kill is not followed by the same test at a larger size or with more seeds; any follow-up is a new
   candidate for the value gate, with the unresolved decision it settles.
   Abandoning an experiment: same checklist with outcome `abandoned`, the reason, null verdicts, and the resources
   it held released in Now.

## Project track (advancing the project, not only finding gaps)
When the charter has a project to finish (a method to deliver, a system to improve), `process/milestones.md`
(templates/milestones.md) lists the milestones (goal, acceptance, incumbent, depends_on, status) and their blockers
(the milestone, the stuck question, its evidence, the decision it blocks); the user sets or approves them (a
decisions row). Without the file the loop only looks for gaps. Gap scouting runs alongside, never instead.
- **Blockers first.** A blocker of an unlocked milestone (every depends_on done) is worked on without a scout batch
  or value gate: the user already put it there. The PI writes its prereg (step 2) at once, with alternatives that
  answer it; the review asks whether every outcome changes the milestone decision (one that changes none is
  rewritten, not run). Methods from findings (step 8) that bear on a blocker are tried on it first.
- **From a win to a milestone.** A supported method is integrated into the project's codebase (a commit, its
  regression tests passing, the diff reviewed by Codex against the experiment), then evaluated with one locked
  prereg over the milestone's full matrix: arms = the method, the incumbent, the baselines and ablations; the
  grid of settings the acceptance names; the acceptance as its win / kill rows. The milestone is done only when
  that evaluation's audit passes and the acceptance holds: milestones.md records the commit, the experiment and the
  evaluation, a decisions row tells the user, and the milestones that depended on it unlock.
- An attempt that fails returns the blocker with what it ruled out; the blocker stays open until a test settles
  the decision or the user changes the milestone. RESEARCH.md Now names each unlocked milestone and its next step.

## Moving to another site (machine, container, or a session elsewhere)
The research (history, ideas, context, memory, decisions) is in the committed files; the move carries only them and
rewrites the machine facts. A fresh session on the same machine needs none of this: the hook's Resume is enough.
- **Leaving** (in the old session, before it ends):
  - runs that cannot keep going -> the pausing rule; what the next site needs to resume them (partial results,
    checkpoints) goes to storage the next site can read (a shared disk, or copied there), its paths in Now, and
    you check from the next site that it opens before this session ends;
  - runs that keep going (Slurm, another server) stay open; Now names, per run, where to check it and how to bring
    its end line and results to the new checkout (their jobs line carries the submitting `host`);
  - end every call and `bg` helper of this machine by its pid and remove their lines; `python3 scripts/watch.py
    --reconcile`; lessons not yet written -> process/memory.md; Now: "moving to <site>; next action ...";
  - `git add -A && git commit && git push`. The old site's block stays in sites.md.
- **Arriving** (every move, also to a site used before): pull the repository and the template clone, then
  `bash hooks/session-start.sh .` (the Resume printed at startup predates the pull); no Resume at startup in this very
  container or machine -> `python3 <template clone>/scripts/install_hook.py` once there, then reopen; a `NEW SITE` line -> write this machine's block in process/sites.md from the values it
  found (KIT_SITE or the host name as the first name; a container: add its id or set KIT_SITE) and its `## <site>`
  section in site_notes.md (our GPUs here, scratch disks, what must not be written to a shared network disk), and
  process/site_status.<site>.sh when runs here need a probe; `pip install -r <template clone>/requirements.txt`;
  commit; then continue Now. `away` wakes name runs and calls of the old machine: bring each one's end line and
  results over as Now says, then `--ok` it.
- Containers the project creates (for a session or for runs) get `-e IS_SANDBOX=1`, so the Claude CLI accepts
  bypassPermissions as root there; a container made without it gets it per call (`docker exec -e IS_SANDBOX=1 ...`).
  They also get `--init --security-opt seccomp=unconfined --security-opt apparmor=unconfined`: `--init` reaps ended
  processes (no zombie calls or runs), and the two security options let Codex build its read-only sandbox (bwrap
  needs user namespaces). A container made without them runs Codex only through a wrapper that drops `--sandbox`;
  read-only is then a prompt instruction, not enforced: record that in sites.md and recreate the container when
  convenient.
  Write the create line in that site's block.
- watch.py judges only this machine's pids and Slurm jobs (`pid@host` lines, jobs' `host`); another machine's, and
  Slurm when it is not reachable here, wake as `away` lines. Codex / Claude session ids (`cxr`, `clr`) do not resume
  on another machine: start a new call from the brief.
- One PI at a time per project: the leaving session ends before the arriving one acts. Two machines on one shared
  checkout (a network disk) are still one PI; the other machine runs jobs only.
- Nothing durable waits for the move: the hourly check commits and pushes the records (below), so a container that
  disappears loses at most an hour of records.

## Context
- Read short outputs only: report.md, review_N.md, audit_N.md, verdict.json, scout lists. Never tail logs or read code;
  send that to an executor (fix round) or the auditor.
- The PI cannot run `/compact`; the session compacts itself when the context is full (measured 12-07: 11 of 11
  compactions automatic, at 0.2-1M tokens). .claude/settings.json sets `CLAUDE_CODE_AUTO_COMPACT_WINDOW=400000`
  (user 12-10: compact at ~400k instead of up to 1M; 12-10 audit: the PI re-read 220-306k tokens a turn, ~41% of
  Claude spend); it takes effect when the session next starts, and only for a session opened at the project root. So the records are current before every turn ends, and Now carries what
  a summary loses: the method in use (one line), what just finished, any reply owed to the user, the next action.
  The user may open a fresh session daily.
- After a compaction the hook brings back Now, the newest active directives (first line each), open runs and open
  decisions in under 9,000 characters (a longer hook output reaches the model only as a 2 KB preview); when it says
  more exist, or the preview note appears, run `bash hooks/session-start.sh .`. Numbers you report come from
  report.md / verdict.json, never from the summary (12-05: a summary merged three arms into one count and the PI
  reported it).

## Keeping up with the kit
Nobody updates a project for you; the template only publishes. When the template clone has a commit newer than
CLAUDE.md's `Kit:` line, open **UPGRADING.md in the template clone** (not a copy) and do what it says.
Apply it in the same wake, before new scouting or launches: every row after `Kit:` in order (copy the named files,
do what the row asks), then set `Kit:` to the clone's HEAD. `watch.py --lanes` prints `KIT BEHIND` on every wake
until this is done.

## Problems with the kit itself
Report every kit gap, at once: a kit file that misbehaves, and any helper script, workaround or standing rule you are
about to add because the kit lacks it (12-07: qtopics and the NLP project wrote their own wait, reconcile and batch
scripts and reported none of it; the kit learned of it only by reading their folders):
`python scripts/issue.py report "title" --body-file f.md` with what happened, the evidence and the smallest fix; then
work around it locally. The template session answers with `fixed`; adopt it, then `python scripts/issue.py done <id>`.
