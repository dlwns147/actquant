# Research process (session mode)

One Claude session, the **PI**, runs a project. Fresh model calls do the work around it:
- Claude executors implement and run experiments.
- Two scouts propose questions blind to each other; each starts from a different source (the literature, our
  observations), they swap sources in stage 2, and the areas rotate every batch.
- Both models run the value gate, which tries to retire each question before it gets an id.
- The two models take turns as the author of preregs; the other model reviews them.
- Read-only reviews and audits go to the model that did not write what is judged.

There is no engine and no orchestration code: the flow is this procedure plus the records below. The scripts in
`scripts/` and `hooks/` are helpers that make no decision (each header says what it does; README lists them). Incident
evidence behind the rules: the template repo's docs/PROCESS_history.md. The old engine is in the template's `reference/engine/`, for
reference only.

## Contents
Grep `^##` for this map. Sections and what they cover:
- The three standing rules
- Roles and models
- Records
- Setup (once per project)
  - Shell helpers and model calls
- The loop
  - The wait (watch.py)
  - On every wake
  - Hourly check
  - Jobs: end lines, results, pausing
  - GPU lanes: ready buffer, where GPU work runs, the idle order
  - Portfolio
  - Decision review
- One idea, end to end
  - 1. Questions
  - Step 1: Theses and user directions
  - Step 1: Frontier and choosing a batch's areas
  - Step 1: When to run a batch
  - Step 1: Budget and cycle time
  - Step 1: Inputs the scouts get
  - Step 1: PI leads and candidates
  - Step 1: Run the scout batch
  - Step 1: Pre-gate attack
  - Step 1: Value gate
  - Step 1: Apply the gate verdicts
  - Step 1: First test and PARK
  - Step 1: Derivation (math components)
  - Step 1: Repair and re-gate
  - Step 1: Record dispositions and adopted claims
  - Step 1: Continuations
  - Step 1: Calibration and trial measure
  - 2. New experiment
  - 3. Review
  - Step 3: Before review 1 (decision table, sample size)
  - Step 3: Run a review
  - Step 3: Answer a review
  - Step 3: Probe
  - Step 3: Round cap
  - 4. Fix check, then Lock
  - 5. Execute
  - Step 5: Who executes
  - Step 5: Executor model tier
  - Step 5: Write the brief and start the executor
  - Step 5: Act on report status
  - Step 5: Pre-launch check
  - 6. Score
  - 7. Audit
  - 7b. Setup correction
  - 8. Close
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
| PI | the interactive Claude Code session | the session's model | records, short outputs | records, briefs; saves preregs |
| Scouts | `cx` and `cl`, read-only, two stages (the second resumes the first) | Codex gpt-6.2-sol / medium, both stages (`cxm`, then `cxmr`); Claude Opus / medium, $5 cap; repairs: sol / Sonnet medium | stage 1: one source (literature slice or observations); stage 2: the other source and the PI's leads; both: charter, frontier, areas, directives; never the claims or theses | `scouts/<batch>/codex.md`, `claude.md`, `roles.txt` |
| Value gate | both, fresh calls, blind to each other (re-gates resume: `cxr` / `clr`) | Codex gpt-6.3-astra / medium; Claude Opus / medium | anonymous candidates + theses + records | `scouts/<batch>/gate_codex.md`, `gate_claude.md` |
| Prereg author | the model whose scout proposed the candidate; otherwise Codex for odd E numbers, Claude for even (step 2) | Codex gpt-6.2-sol / medium; Claude = the PI | the claim, gate lines, records | `experiments/E/prereg.md` (saved by the PI) |
| Reviewer, fix check | the model that did not author the prereg, read-only | Codex: sol medium (`cxm`), fix check sol low (`cxl`); Claude: Sonnet (`cls`) | a review packet | `experiments/E/review_N.md`, `fixcheck_N.md` |
| Result reader | `codex exec`, read-only, blind to the PI's notes ("Result reading") | gpt-6.3-astra / medium (`cx`) | the result, its brief, earlier probes, charter, directives | `process/readings/<E>-<pN>/reading.md` |
| Derivation author, proof reviewer | the model whose scout proposed it (PI / user: Codex), the other model reviews; read-only | Codex gpt-6.3-astra / medium (`cx`, revisions `cxr`); Claude Opus / medium (`cl`, `clr`) | a derivation packet ("Step 1: Derivation") | `process/derivations/<id>/derivation.md`, `review_N.md` |
| Executor | `claude -p`, a fresh call per brief | three tiers (step 5); $ cap per call (PI sets) | its brief, the prereg and the code it names | code/, results/, jobs.jsonl, report.md |
| Auditor | `codex exec`, read-only, blind (the executor is a Claude) | gpt-6.3-astra / medium (`cx`) for the full-run audit of a scored verdict whose analysis code is new; gpt-6.2-sol / medium (`cxm`) for a verdict from an analyzer an astra audit already passed at the same commit (other setting), other audits and re-audits | an audit packet (no report, no PI notes) | `experiments/E/audit_N.md` |

**Effort cap: medium for top models.**
- Every call runs at effort medium or lower by default, ad hoc ones included (a user-requested survey, a one-off
  review or cross-review, a script that calls `codex exec` or `claude -p`).
- A top model (Opus, Fable / Mythos, gpt-6.3-astra) never runs above medium, with or without a reason: the launch
  guard refuses such a command (a call naming no model counts as top), `ex` runs Opus at medium, and the
  session-start hook caps a user-level `effortLevel` for top models at medium. A lower model (Sonnet, gpt-6.2-sol)
  may run high when a call needs it, with the reason in its brief.
- Mechanical calls (launch checks, decision reviews) run at low.
- The PI session too: `effortLevel: "medium"` in `.claude/settings.json` (templates/claude_settings.json).
- Codex never runs code or experiments.
- **Codex is never rationed for its usage window** (user, repeated in every project 12-13..15): no Codex seat moves to
  Claude, no astra seat to sol, no Codex call is skipped, delayed, merged or left unsent because the window is high or
  projected to fill. Only a call that actually fails on the limit changes anything: that seat runs on Claude (the
  same role, `cl` / `cls`) until the reset, with one line in Now and one note to the user.
- Claude calls start with `--setting-sources user`: they never load the project's CLAUDE.md or its hook, so everything
  they need (directives in their scope, site notes, GPUs) goes into their brief.

## Records

| File | Who writes, when | Size |
|---|---|---|
| `CHARTER.md` | the user; section 1 is the one current version of the research directions (main goal / areas / how work is chosen / rules): the PI folds each new direction in at once, rewriting only the affected clauses (not appending), each citing its governing ids (`G-n, replaces G-m`), with a line in process/CHANGELOG.md (date, old ids, new ids, the change) | |
| `process/goal_sources.md` | PI: the user's research directions verbatim, dated, with ids (templates/goal_sources.md); never edited (a log). A PI inference is never written as a user requirement without the user's confirmation | |
| `CLAUDE.md` | built from `templates/CLAUDE.md` (kit sections + `project:` fields); rebuilt at every kit update | <= 4.5 KB (kit part ~3.8 KB) |
| `RESEARCH.md` | PI, rewritten after every decision (Queue reconciled with finished work and current directives, superseded lines archived; `watch.py --lanes` warns above 5 KB): **Now** (the method in use, what runs with run ids, assigned GPUs and etas, what to do when each ends, what just finished, any reply owed, what will wake you, next action) / Standing / Queue / Recent (last 10) | <= 5 KB |
| `process/findings.md` | PI, every 4 h (Hourly check "Findings digest"): newest first, `## <date time>` per digest | |
| `process/directives.md` | PI, **before** acting on any user instruction about how to work (process, reporting, resources, call rules; research content goes to CHARTER.md); rules below the table | active <= 3 KB |
| `process/sites.md` | PI: one block per machine / container the project runs on (root, Claude binary, compute and our GPUs, assets, template clone, site notes, probe, container create line; templates/sites.md); the hook prints this machine's block | |
| `process/memory.md` | PI: the project's memory (lessons, user preferences on how to work, pointers), one line each; travels with git and is printed in every Resume; Claude's own auto-memory is never used for the project (it stays on one machine and folder) | <= 3 KB |
| `process/methods.md` | PI, at every close that supports a claim: the method it enables or why none (step 8) | |
| `process/milestones.md` | optional, user-set: milestones and blockers ("Project track") | |
| `process/site_notes.md` | PI: site rules every brief carries (servers, GPUs, containers, asset folder, cleanup), one `## <site>` section per site | |
| `process/CHANGELOG.md` | PI: every change of a project rule or of the kit version (date, what, why, superseded directive) | |
| `decisions.jsonl` | PI: questions for the user and deferred decisions (templates/decisions.example.jsonl); rows are updated by id, closed rows stay; an overreaching row gets `superseded_by` | |
| `process/theses.md` | PI: the 1-4 directions every adopted claim must move (templates/theses.md) | |
| `process/observations.md` | PI, at every close: our measured results that no claim explains yet; the only project input scouts read (templates/observations.md) | |
| `scouts/<batch>/` | the two scouts' lists, `areas.md`, `leads.md`, `candidates.md` + `keys.md`, the gates' `gate_codex.md` / `gate_claude.md`, the PI's `dispositions.md` | |
| `experiments/index.md`, `HISTORY.md` | generated by `python scripts/history.py` (after each decision and at every hourly check) | generated |
| `experiments/E/prereg.md`, `prereg.lock` | the author (step 2), saved by the PI; lock = `sha256sum prereg.md` after the review; earlier revisions as `prereg.rN.md` | |
| `experiments/E/review_N.md`, `fixcheck_N.md`, `audit_N.md` | reviews and fix checks: the model that did not author the prereg; audits: Codex | |
| `experiments/E/calls/` | every brief (`exec_N.PROMPT.md`), packet and raw JSON receipt of the calls for E | |
| `experiments/E/report.md` | the executor, from its first minute | 1 page |
| `experiments/E/jobs.jsonl` | launch line by whoever submits (executor or PI) before each launch, end line by the job itself; the PI fills only lines still `running` | |
| `process/calls_running.txt` | `pid@host name output` per background call (`track` / `ex`); the wake that reports a call's end moves its line to process/calls_ended.txt; machine state, not in git | |
| `process/site_status.<site>.sh` | optional probe of remote runs and our GPU lanes for watch.py, per site (`process/site_status.sh` when one probe serves every site; templates/site_status.example.sh) | |
| `process/site_cleanup.sh` | deletes our temporary files, caches and closed experiments' remote copies (one per site: `site_cleanup.<site>.sh`); hourly.py runs it at every hourly check (templates/site_cleanup.example.sh) | |
| `experiments/E/results/` | the executor (`smoke/`, per_unit.jsonl, metrics.json, logs); `code/finalize.sh` aggregates | |
| `experiments/E/verdict.json` | `scripts/score.py` | |
| `knowledge/` | PI: claims, graveyard, outcomes, literature (templates/knowledge/SCHEMA.md) | |
| `archive/engine/` | engine-era pages, kept as is, read on demand | |

**Directives** (`process/directives.md`):
- Each entry: id, date, scope, the user's words verbatim. Your reading goes on a separate `PI reading:` line; a
  reading that narrows scope beyond the words waits for the user's confirmation, as a decisions row.
- **Only the user's instructions and rejections are entries.** A user's question ("should we X?", "isn't Y
  better?") is answered, never recorded as an instruction or a rejection; the PI's own choices go to decisions.jsonl
  with their reason, never here. A preference ("if possible", "prefer") stays a preference in the reading, never a
  prohibition.
- **A repeated direction is a miss.** When the user repeats a direction or asks why a setting was fixed ("why X?",
  "I asked for Y"), the earlier one was not carried out: a decisions row (what was done instead, why it slipped),
  then check every open design, brief and Queue line against it and record in Now which one now answers it (vary
  the setting, add the arm) or why none can yet; a lesson line in process/memory.md.
- **A rejected option** (the user's own words: "stop proposing X", "not X") is an entry with scope `all` read
  `rejected: <option> (the user's words; why)`.
  Before proposing a design, setting or next step to the user, check it against these entries; a rejected option
  comes back only with what is new since the rejection, said in the proposal.
- **One current set.** Every original entry is kept verbatim (id, date, scope, words), Active or Retired.
- Compare a new directive with every active one. A later instruction replaces only the clauses it explicitly changes;
  unaffected obligations, exceptions and scopes stay: rewrite the old entry's current reading, citing both ids. Move
  only a fully replaced entry to Retired, with `superseded by D-n`.
- Precedence ambiguous -> open a decisions row; meanwhile continue compatible work, assuming no new permission and
  dropping no restriction.
- Retire a clause as `kit <commit>` only when that commit covers its full scope for every affected role.
- Never drop a requirement to meet the size cap: merge overlapping entries instead. A merge is one new Active entry
  `- D-n · date · scope · merged D-a, D-b, ... — <the current rule, every obligation of each kept with its own scope
  and exceptions ("D-a, KV only: ...")>`; the originals
  move to Retired verbatim with `merged into D-n`.
- Tidied by `dtidy` from the hourly check ("Hourly check"); the hook prints `DIRECTIVES INCOMPLETE` when not all of Active
  fits: read the whole file before any decision, dispatch or launch, and consolidate in that wake.
- Every role gets its directives whole: `python3 scripts/directives.py <scope>` (scopes PI, exec, audit, scout, gate;
  `all` always included) goes into the executor brief and the scout, gate and audit packets; a reviewer, fix-check,
  launch-check or reader packet gets `python3 scripts/directives.py all > <packet>/directives.md` when the file has
  entries; so does a Codex author packet (`$D/calls/author/directives.md`).

**General statements** (decisions, findings digest, claims, Now, replies): a sentence saying what something does or
does not change, suffices for, or is optimal for, beyond the runs that measured it, cites a reviewed derivation
(`drv-n`) or carries its scope (`scope: <models, settings, n units or builds, criterion>`); unproved, it is written as
"measured on ... only". A row that overreached gets `superseded_by` (a decisions field) and its sentence is never
reused as a premise. The hourly check prints unscoped ones (`UNSCOPED GENERAL`): rewrite each in that check.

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
   and the user's goals, and shows it to the user once; afterwards a user correction of a setting bumps its version
   (7b).
2. Build CLAUDE.md from templates/CLAUDE.md (kit sections as they are, the `project:` fields filled).
3. `python3 <template clone>/scripts/install_hook.py` once per machine adds the kit's user-level SessionStart hook
   (hooks/kit-hook.sh) and, where crontab exists, a cron line for scripts/wake.py (below, "The wait"); `"wake": false`
   in kit.json turns the cron off. The hook finds the project from the session's folder (the root, one root up to
   three folders below, or the root named in a `.kit-root` file of the session folder) and prints its Resume at
   startup and after every compaction; it stays silent in `claude -p` calls and packet folders.
4. `python scripts/history.py`, then open a fresh session and check that "# Resume" appears.

**Containers** the project creates (for a session or for runs) get `-e IS_SANDBOX=1`, so the Claude CLI accepts
bypassPermissions as root there (a container made without it gets it per call: `docker exec -e IS_SANDBOX=1 ...`), and
`--init --security-opt seccomp=unconfined --security-opt apparmor=unconfined`: `--init` reaps ended processes (no
zombie calls or runs), and the two security options let Codex build its read-only sandbox (bwrap needs user
namespaces). A container made without them runs Codex only through a wrapper that drops `--sandbox`; read-only is then
a prompt instruction, not enforced: record that in sites.md and recreate the container when convenient. Write the
create line in that site's block.

### Shell helpers and model calls
`source scripts/kit.sh` at the start of each Bash call that uses a helper (functions do not survive between calls or a
compaction). It sets `CLAUDE` from this site's block in process/sites.md. Every model call goes through `slot`
(scripts/slots.py): it starts when the machine can take it (limits: scripts/slots.py header) and waits otherwise, at
low CPU and disk priority; there is no count limit per day or batch (`python3 scripts/slots.py status` shows the
state).

| Helper | What it runs |
|---|---|
| `cx` / `cxr` | Codex astra medium, read-only (gates, result readings, new-code audits): `cx <packet> <out.md> <log>`; `cxr` resumes a thread |
| `cxm` / `cxmr` | Codex sol medium (scouts, prereg author, reviews, other audits, scout repairs) |
| `cxl` / `cxlr` | Codex sol low, no search (fix, launch and decision checks) |
| `cxs` | Codex sol low with live search (literature and frontier readers) |
| `cl` / `clr` | Claude Opus read-only (scouts, gates): `cl <packet> <out.md> <receipt.json>` |
| `cls` / `clsr` | Claude Sonnet read-only (reviews of a Codex author, scout repairs, frontier reader) |
| `ex` | the executor launcher (step 5): registers itself for the wait |
| `dtidy` | tidies process/directives.md in the background on Sonnet; replaces it only when `directives.py --check` passes |
| `cresult` | reads a Claude JSON receipt or executor stream; exit 1 = an error or an empty answer |
| `track` | registers a background call for the wait: `cx ... & track "<E or batch>/<role>" <out.md>` |
| `spawn` | starts a command in its own session (survives the PI's Bash call) |
| `bg` | `bg <E|pi> <name> <hours> <cmd...>`: the only way to start a background helper |

- **Either model** can take any read-only role (scout, gate, review, audit, cross-review) through these helpers,
  within the role table and the next rule.
- **Who judges**: the model that did not write the thing judged (executors are Claude, so audits go to Codex; a prereg
  goes to the model that did not author it; a cross-review goes to the other model); where the author is hidden or
  both wrote (scout lists), both judge.
- **Cross-review** (the other model's read of a scout list, a design or an analysis): a packet with the answer as
  `other.md` and the records it relies on, `cp prompts/cross_review.md <packet>/PROMPT.md`, `cx` or `cl` (the model
  that did not write it); same disposition rule as a review.
- **A finished call**: Claude -> `cresult receipt.json out.md`; Codex -> the `--output-last-message` .md (missing or
  empty = failed). A failed call did not deliver: record it and decide whether to retry (a new numbered attempt).
  Read only the produced .md (the wake already prints its end).
- **Background helpers** that are not a call or a run (watch loops, queue drivers, pollers, syncs) start only with
  `bg` (registered in process/helpers.txt, ended by `timeout` after <hours>). watch.py ends a helper when its
  experiment closes (an outcomes row, no live call naming it and no live run of it; a local run lives while any
  process of its process group or session does) and wakes on an unregistered process of the project older than 2 h
  (end it, or restart it with `bg`). Nobody leaves a loop running that no record owns.
- **ssh reuse.** Remote checks (GPU state, job alive, log tail) reuse one ssh connection per server: the hook adds
  ControlMaster / ControlPersist to ~/.ssh/config and every ~/.ssh/*.conf with hosts (configs passed with `ssh -F`); a
  config kept elsewhere needs the same block (templates/site_status.example.sh shows the options inline).
- **Cache.** `FORCE_PROMPT_CACHING_5M=1` for read-only calls only (a one-shot call never reuses its cache after 5
  minutes; the default 1-hour cache write costs 2x the input price against 1.25x). Executors keep the default: they
  wait on jobs between turns.

## The loop

### The wait (watch.py)
- In the interactive session exactly one background wait is armed at any time, none longer than **30 minutes**:
  `python3 scripts/watch.py --until <next check HH:MM>`, started with the Monitor tool (timeout_ms 1800000; the wait
  stops at 29 min, before the Monitor does). Its one event is the wake text itself, so no call is spent reading an output
  file; Bash run_in_background also works but costs that call. Never `nohup` or `&`: a detached watch wakes nobody,
  and watch.py refuses it. Write in RESEARCH.md Now what the armed wait is.
- It reads the records (calls in `process/calls_running.txt`, open runs in jobs.jsonl, this site's probe of remote
  servers and our GPU lanes) and wakes you when:
  - a call ends; a run ends or leaves the queue without an end line;
  - a call's streamed output (`ex`, `cx` logs; never a json receipt) or a run's log stops changing (stalled: 20 / 30
    min; runs of an experiment whose executor is alive are left to it);
  - a lane of ours stays idle (10 min), or an executor releases lanes while it still runs (`release` line);
  - the wait time ends ("wait ended, no event": the GPU checker and a re-arm, not the hourly check, which only its
    scheduled prompt starts).
  Events close together wake once: 2 min after the first, or up to 10 min while every event so far is an ended call,
  15 min while another call of the same experiment or batch still runs (a failure, run end, stall or idle lane keeps
  2 min). kit.json `"watch"` changes the minutes (`gather_s`, `calm_gather_s`, `sibling_gather_s`). Under the WAKE
  lines it prints the end of each ended call's answer, its experiment's Decision table / Probes needed lines, the log
  end of a failed or stalled run (local or one ssh `tail`), the lanes now and RESEARCH.md Now, cut to ~2800 characters
  (what a Monitor event shows); the full text is in process/last_wake.txt, read only when the event says cut or a
  fact is missing.
- A call that ended while you were still in your turn starts that gathering (it shares the next wake). Any other end,
  stall or away notice that already holds when the wait starts wakes at once: handle it, or pass `--ok "<text>"` (a piece
  of the printed line, never a blanket word such as `idle`) once its reason is in Now. An explained idle or stall stays
  `--ok` until the dependency Now names for it changes.
- **Backstops.** The hourly check is one recurring scheduled job of the session, created at every session start with
  the fixed text in templates/CLAUDE.md "Hourly check and kit update" (the PI never writes its own version); its text
  says "re-arm watch.py". Outside the session, cron runs scripts/wake.py every 15 min: a project with no live watch
  whose session sat idle 45 min gets one PI turn (`claude -p --continue`). That turn does the hourly check and ends
  without arming a wait (it cannot hold one; the rules below on arming apply to interactive turns), and the next
  interactive turn arms one.

### On every wake
1. **Two model calls for an ordinary wake** (each call re-reads the whole context): (a) the Monitor event is the
   wake output (WAKE lines, each ended call's answer end, decision lines, a failed run's log end, the lanes now, Now):
   decide, then send in one message, as parallel tool calls, every record write, start, `--lanes`, whatever the wake
   left open (a report's verdict lines, a probe file) and the re-arm; (b) act on what those showed, or end. Take more
   calls only for what (a) showed is missing. The full Resume is for
   a session start, a compaction or missing state. A wake whose conditions are all already explained in Now (`--ok`),
   with nothing else changed, is one short turn: the GPU checker, re-arm, end; no re-reading of records.
2. **Run the GPU checker**: `python3 scripts/watch.py --lanes`, its idle / busy line in Now (idle lanes first),
   once per wake, with the re-arm (the wake's own "lanes now" line serves until then; with that line missing, run it
   first too). A project with GPUs and no probe (`NO GPU PROBE`)
   writes process/site_status.<site>.sh (or process/site_status.sh) before anything else; "no idle lane" is never assumed without this output.
3. **Handle in this wake**, never at a later check, what the wake is about when it is a failure, a stall, a freed lane
   or a completion other work waits on:
   - a call that ended -> its answer end is in the wake (the whole answer: "A finished call"), act on its status; a
     call with nothing waiting on it (one gate of a round still running, a reader whose merge needs the other) -> one
     line in Now; it is read with its round, at the latest by the next hourly check (the wake already moved its line
     to process/calls_ended.txt, so it does not wake again);
   - a stalled call or run -> confirm with one look at its last output lines, end it by its exact pid / job id, record
     it, and start the fix round or the retry with what it was doing;
   - a run gone without an end line -> `python3 scripts/watch.py --reconcile`;
   - an idle lane -> the idle order (below).
   Then the RESEARCH.md Queue: an open user request or deliverable whose last progress is over 6 h old gets its next
   step in this wake, before new work (a derivation, a design, a decision row naming its blocker), and its line gets
   the new time.
4. Act (below), update the records, re-arm the wait, end the turn. **Never end a wake unarmed**: with any gate, call,
   run or freed lane pending, the wake ends only after a `watch.py --until` wait runs as a Monitor and Now
   names the next event and what follows it.

### Hourly check
On the scheduled check (also on any wake that has time). First one call, `python3 scripts/hourly.py`: every fact
below in one labelled block (`watch.py --lanes` with CHECKERS, results and follow-ups; slots; issues; spend;
storage; the last dtidy; RESEARCH.md Now and Queue); a part shown `UNKNOWN` is checked by hand, never taken as fine.
Then act on it, in this order, with the maintenance commands (cleanup, kit pull, history.py, commit / push) batched
in one call:
- **Watch and lanes**: when `--lanes` printed `UNARMED`, the first act is to start `python3 scripts/watch.py --until
  <next check>` in the background; then the GPU checker in the check line, the ready buffer and the idle order
  ("GPU lanes" below).
- **Requests and follow-ups**:
  - each open user request or deliverable in RESEARCH.md Queue: its completion condition, last substantive progress
    and time, the locked decisive test or the one blocker. A request the user repeated, 24 h of active work with no
    substantive progress, or a design review at the round cap on one question gets an answer and its next permitted
    action in this check, before any discretionary batch; user pauses and external waits are recorded as such;
  - every `FOLLOW-UP` line `--lanes` prints (it names the case) is acted on by the step-1 rules: re-gate, apply,
    assign the check, or record why it stops;
  - every `RESULT` line (an experiment's eta, `OVERDUE` or a missing eta: "Jobs" below).
- **Directives**: when `--lanes` prints `DIRECTIVES` (Active over 3 KB), start `dtidy` (helpers): a background Sonnet
  call merges overlapping entries and retires replaced ones by the rules in "Directives" above; `directives.py
  --check` replaces the file only when every entry line survived. Next wake: read `process/tidy/check.txt` and the
  new Active (a wrong merge is fixed by hand); a failed check leaves the file unchanged, so retry once, else merge
  by hand. Not the PI's own model or context: housekeeping goes to the small model.
- **Jobs and processes**: ended runs get their end lines ("Jobs" below); `python3 scripts/slots.py status` in the
  check line; every `stray` line handled (ended, or restarted with `bg`); helpers.txt holds only helpers whose purpose
  is still open.
- **Storage**: hourly.py runs this site's cleanup script (process/site_cleanup.<site>.sh, else site_cleanup.sh: our
  temporary files, caches, copies of closed experiments on other servers, task-only downloads) and prints what it
  freed; put the freed space in the check line. Every delete in it goes through `scripts/unused.py` (nothing open,
  running from, named by an open run or live call, or changed in the last 30 min is removed; `--ssh` on a server);
  a script without it is not run (`NOT RUN`). `NO CLEANUP SCRIPT` -> write one in this check
  (templates/site_cleanup.example.sh). A temporary file or folder of ours the script missed (seen in df, the probe, a
  report's Cleanup list) is deleted now and its place added to the script, so the next check deletes it by itself. Storage over 90% of a disk or
  quota is handled before anything else is started.
- **Kit and spend**: `python scripts/issue.py list`; a kit rule that slowed the work since the last check (idle
  lanes, waiting work) -> `issue.py report` ("Problems with the kit itself"); `git -C <template clone> pull && python3 <template
  clone>/scripts/install_hook.py --no-push-only` (user notification settings off, applied without a restart) -> newer
  than `Kit:`? follow the clone's UPGRADING.md ("Keeping up with the kit"). `python scripts/history.py`: it also prints
  the model spend of the last 24 h from scripts/cost.py (Claude calls by role, the PI session's own spend, Codex fresh
  / cached tokens by role and the Codex plan window with its rise per hour, $ per claim adopted and per experiment
  closed) and appends it to process/spend.jsonl. Put it in the check line; a role whose spend bought nothing for a day
  is the next thing to change. The Codex window figure is information only (see "Roles and models").
- **Commit and push** the records (`git add -A; git diff --cached --quiet || git commit -qm "records <time>"; git
  push -q`, which also pushes an earlier commit whose push failed); also right after a decision or a user instruction
  you would not want to lose with the session.
- **Findings digest**, when `--lanes` prints `FINDINGS DIGEST due` (none in the last 4 h): the important findings
  since the last digest, newest first at the top of process/findings.md under `## <date time>`, and in this check's
  reply. Written for a reader outside the project (an advisor, a colleague) who knows the field but has never seen
  the records: it opens with two or three sentences on where the project stands (the goal and what is still missing);
  then one short paragraph per finding: the question in plain words; what was compared, each method or setting named
  by what it does (never only a code such as an experiment id, a setting label, a directive or thesis id, an internal
  abbreviation; ids go only in a trailing bracket for lookup); the result with numbers, their units and what the
  uncertainty means (e.g. "+3 points, within noise"); what it changes for the project (the decision or next step);
  how sure (audited, single run, unaudited). What counts: scored verdicts and their `finding` lines, First test go /
  retire / in-between results, gate adoptions and retirements, audit corrections, a premise that failed; `none` when
  nothing new was learned. Facts only from report.md, verdict.json, audits and dispositions, never from memory; runs
  and calls without a result are not findings.
- **Status summary**, the check's reply (in the user's language, short): one line per thing in progress (runs,
  executor calls, reviews, batches): what it is, why (the question or thesis it serves, in plain words), when it
  ends (eta or the event it waits for); then the next decision and anything the user must answer; last, the
  `CHECKERS` line of `--lanes` (wait armed and until when, GPU checker, cron wake, `bg` helpers), each part ok or
  what was done about it (a part not ok is restored in this check, before the summary). It comes from RESEARCH.md
  Now; an item with no why or no end is a missing record: write it in Now first.

### Jobs: end lines, results, pausing
- Per run_id the latest line with a `status` gives its state, the latest `submitted` event its job id or pid, the
  latest `eta` its expected result. For each run still `running`:
  - SLURM still in `squeue -h -j <id>` -> running; if squeue itself fails, record nothing and look again next hour.
  - Gone from squeue -> ended: rc / run time from `sacct -j <id> -X -n -P -o State,ExitCode,ElapsedRaw,AllocTRES`
    where sacct works, else from the log stamps (`START <epoch> <host> GPUS=..`, `EXIT <rc> <epoch>`).
  - ssh / local: `kill -0` on the host, else the log.
- `python3 scripts/watch.py --reconcile` does this for every ended Slurm / local run (and any run whose local log has
  its EXIT stamp) and prints what it wrote. An ssh run's launch line names `end_file` (the absolute path on the
  server of the file with its START / EXIT stamps); watch.py reads it each minute (here when the path exists, else
  through this site's `Ssh <host>:` line in process/sites.md, default `ssh <host>`) and its end wakes like any other.
- By hand otherwise: append the end line with `"by": "PI check"` and the evidence (`"from": "sacct"` / `"log"`);
  nothing anywhere -> `"status": "unknown"`. An unknown run stays on the hook's list until you confirm the job /
  process is gone (then an end line `"status": "abandoned"`).
- gpu_h = gpus × (end - start) / 3600.
- **Result eta.** Every run carries an `eta` (the local time its result is expected) in its launch line, revised by
  `eta` events with a reason; an experiment-level `{"exp": ..., "event": "eta", ...}` line covers the steps after the
  runs (finalize, score). `--lanes` prints one `RESULT` line per experiment with open runs; each is handled in that
  check (the minimum log lines to see where it is, then an end line or a new eta with the reason). Now's Running line
  carries the same etas.
- **Pausing** (the user stops GPU work, or a lane is taken back): first copy the partial results of each stopped run
  home, then its end line with `"paused": true`; report.md keeps `status: running` (or `blocked` with the reason) and
  Now says what resumes it. A paused experiment is open: cleanup never touches its copies or results.

### GPU lanes: ready buffer, where GPU work runs, the idle order
**Ready buffer.** Keep GPU work ready ahead, about one item per lane of ours (dedicated lanes plus shared slots), so
a lane that frees takes work at once instead of waiting hours for scout -> gate -> brief -> code:
- gated First tests and qualified PARK checks (step 1) whose code is written and smoked by an executor call ahead of
  time: the call stops at `ready` with the launch command in its report and starts nothing (its brief says "prepare
  only; no launch"); these need no review or lock, so they are the main stock. When a lane is free as you write the
  brief, say "prepare, then launch on <lanes>": the executor starts its smoked run itself (no second PI wake);
- preregs written ahead, their reviews run in parallel, never one after another, up to the lock and launch check.
Each item is listed in RESEARCH.md Queue with its priority letter (idle order), GPUs it needs and launch command. A
freed or released lane takes the highest one at once (recheck in Now that its question is still open); then the
buffer is refilled. When to scout for more: "When to run a batch" (step 1).

**Released lanes.** An executor releases a lane as soon as its last run on it in that call ends (a `release` line in
jobs.jsonl, prompts/executor.md rule 6); watch.py wakes on it while the executor still runs. A released lane is free:
fill it from the ready buffer; it is never kept or `--ok`ed for the executor that released it.

**Where GPU work runs**: two kinds of compute, used at the same time.
- **Dedicated** (servers or GPUs held for us: ssh servers, local GPUs) is used first: a ready run goes to a free
  dedicated lane before anything else.
- **Shared** (a queue others use too: Slurm and the like) is used as fully as its limits allow: keep our jobs queued
  there up to the per-user / partition limit in sites.md (`Shared queue:`), so the queue wait runs in parallel with
  the dedicated lanes. A queue slot of ours with no job queued or running is an idle lane (`--lanes` prints
  `idle shared:<queue> (k of N)`). A run that has waited in the queue longer than it would take on a dedicated lane soon to
  free may move there (cancel the queued job first, one end line).
- **Job scratch.** When the site block names `Job scratch:` (a compute-node local disk), queued jobs write logs,
  outputs and caches there and copy only the log and needed results into the project at exit (prompts/executor.md
  rule 7); a job that writes to the shared network disk all through its run loads the login node for everyone.
  Its end comes from the queue (squeue / sacct), not from the log.

**Eligibility.** An idle lane is never an accepted state, and filling it never means filler.
- **Idle lanes: report.** A charter whose `- Idle lanes:` line (section 4) says `report` (a project whose components
  are mostly `deliverable: math`) keeps idle lanes as a Now line: watch.py does not wake on them, and no batch, First
  test or probe starts because a lane is idle; the rest of this section applies to its experiments. Default `fill`.
- "Keep the GPUs busy" (from the user or this rule) asks for **more important questions taken through the process**
  (scouts, value gate, prereg, review) to their first tests; never runs picked because they fit the lane (sweeps,
  extra settings, re-measurements, more seeds or units of a test that ran, tooling or measurement fixes with no claim
  behind them, tests the gate would rate incremental). Only gated work runs (never a candidate the gate did not
  pass), apart from the recorded exceptions (an explicit bounded user assignment, a user-approved milestone acceptance
  test or blocker).
- Before assigning any lane (a probe or an already-locked run too), check existing results and record in Now: the
  experiment, the claim or thesis it moves (none -> not started), its priority letter below, the current goal source
  and deliverable component (CHARTER 1.1), the nearest tested parent, what remains unknown, and the different actions
  its outcomes would cause. A lock establishes readiness only, not priority.
- Discretionary starts follow "Portfolio"; when more than one qualified option exists for a free lane, "Decision
  review".

**The idle order:**
- (a) An explicit current user assignment, or a necessary next step of a user-approved unlocked milestone ("Project
  track").
- (b) The cheapest informative **first test of a new important question or mechanism** that passed the value gate
  (prefer distinct questions before giving one several lanes), qualified PARK checks and First tests included (step
  1).
- (c) If first tests do not fill the lanes: a scout batch in this wake ("When to run a batch"), aimed at an open
  deliverable component or a field-level question it depends on, on areas not scouted in the last three batches, plus
  the PI's leads and candidates, several per idle lane, through the gate to their cheapest first test, in parallel
  with preparing ready experiments. While a lane stays idle, the next (c) starts in the same wake, on different areas
  or with a different source (field-level questions from the charter, recent papers of the last weeks, our
  unexplained observations); when a search dries up, rotate to another authorized open question. While the gate runs, the PI works on what does not wait on it (designs,
  review answers, analyses, the next batch's candidates); it never waits idle on one gate.
- (d) A comparison or continuation only when it resolves a specific outstanding acceptance decision of a component or
  clears the continuation rule; never the last free lane for a long comparison while a first test is being prepared.

A lane that still cannot be filled: Now records per lane the blocker, the active search or design work, what (d)
produced and the next wake. "Blocked on: no gated candidate" is not a state to wait in, and waiting for a user answer
never idles the lanes: only the work that answer decides waits.

### Portfolio
At every close and before choosing areas:
- List in Now the topic of each of the last six first tests, and per active charter goal its last first test and the
  last decision it changed.
- Before a fourth discretionary start on one topic within six, the next start goes to a qualified first test of the
  longest-waiting goal (the user's parallel goals first); if none qualifies, the next batch is scoped to that goal and
  Now records its blocker.
- After two follow-ups on one object (design turns at the gate count too), the next discretionary GPU start goes to
  another topic. The question is not dropped: a candidate the gate rates strong or moderate goes on by the step-1
  First test, repair and PARK rules and takes the next start after the outside test. The limit stops re-explaining
  one weak pattern, never a strong question with a fixable design.
- A registered decisive step, a validity repair or a run the user asked for is finished first, with its basis quoted.
- Never a quota of GPU-hours, never seeds, model swaps or renamed arms as "another topic", never a lower bar for the
  outside test.

### Decision review
Codex reviews what the PI chooses next; the PI still decides.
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

### Result reading
Codex reads an exploratory result before the PI uses it; the PI still decides.
- When: a First test result, and a probe result about to be used outside a review (to choose or fix a setting, drop
  an option, start the next design on it, or write a `finding`, candidate, "method in use" or digest line). A fact
  probe for a review goes to the reviewer instead; results that arrive together go in one call; scored experiments
  have their audit. Model: astra (`cx`).
- Packet (blind: never RESEARCH.md, the PI's notes, findings.md):
```
R=process/readings/<E>-<pN>; mkdir -p $R/results $R/briefs $R/earlier
cp $D/results/probes/pN.md $R/results/; cp $D/calls/exec_pN.PROMPT.md $R/briefs/; cp $D/results/probes/p<earlier>.md $R/earlier/
cp CHARTER.md $R/; python3 scripts/directives.py pi > $R/directives.md
cp prompts/result_reading.md $R/PROMPT.md; source scripts/kit.sh
cx "$PWD/$R" "$PWD/$R/reading.md" "$PWD/$R/reading.jsonl" & track "<E>/reading" "$PWD/$R/reading.md"
```
- While it runs, write your own reading in Now (`reading <E>-<pN>: shows ... / next ...`); then compare:
  - each `fixed_untested` item the conclusion rests on, each confounded comparison and each component result read as
    a joint one is tested in the next design or kept there as a named premise with its reason;
  - `answers_request: narrower`: the next design answers the user's question, or Now says why the narrower step
    comes first;
  - a different `shows` or `next` -> a decisions.jsonl row with both readings and the one you act on.
- A finding, candidate or "method in use" line cites its reading (`process/readings/<id>`).
- The next dependent design waits for it at most 15 min; independent work goes on, and so does the next probe of a
  `Plan:` or grid a brief already named (started in the same message as the reading).

## One idea, end to end

### 1. Questions
The step that decides the project's quality; most of a batch should not pass. Each sub-section states its own order.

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
    | a request to find gaps, propose a method or model, or say where things stand (to the PI or the kit) | an answer in the same turn from the records (recipe 1 below) |
    | a request to model, derive or explain mathematically | a Derivation started the same turn ("Step 1: Derivation"), never a measurement in its place |
    | a literature survey | readers, filed and merged (recipe 2 below) |
    | a new goal or criterion | what it changes (theses, baselines, what counts) |

    1. **Gap, method, model or status**: the current gap -> hypothesis -> design (equation or algorithm, the principle
       it follows from, its assumptions, the prediction that differs from the strongest alternative) or the one named
       obstacle; for status, the result so far and what remains. Then a Queue item `R: <goal_sources id> <words>` with
       its completion condition (the design delivered; a test result only when the user asked for one). A worked
       design goes to the gate as a PI candidate ("PI leads and candidates"); a batch follows only for ideas still
       missing ("When to run a batch"); never a notes file or a project-made script.
    2. **Survey**: every reader's PROMPT ends with the literature_reader.md searches-block instruction; `literature.py
       add` files each answer; the merged result (papers, equations, numbers, gaps, disagreements) goes to
       `knowledge/surveys/<date>-<topic>.md` with a link from its process/goal_sources.md entry; the frontier rows it
       changes are updated (not left in its scout folder).
  - The experiments it leads to pass the ordinary rules before launch: the value gate for a new question, the
    prereg's `Parent` and `Strongest comparator` for a follow-up.
  - When the user asks for a specific run the gate would reject, say so once in a decisions row (the gate's reason)
    and run it if the user keeps it; the row is the record.

### Step 1: Frontier and choosing a batch's areas
A batch's areas come from a current map of the best methods: frontier first, then gaps; never pick a target or
component first and then look for gaps in it.
- `process/frontier.md` (templates/frontier.md) must be current before areas are chosen: for each charter goal, the
  methods that work best now on its metric at matched cost, with numbers, what limits each, and what no method does
  yet. Scouts and gates get it and judge every gap against it.
- **Refresh** it when it is older than about two weeks, when the user asks for the latest work, or when a scout, gate
  or the user names a method that beats a row:
  - two independent literature readers in frontier mode, Codex and Claude, each blind to the other: one packet =
    CHARTER.md + process/frontier.md when present + templates/frontier.md, the PROMPT ending in "frontier";
  - `cxs <dir> <dir>/codex.md <dir>/codex.jsonl` and `cls <dir> <dir>/claude.md <dir>/claude.json` in parallel;
  - the PI merges the two ```frontier blocks into process/frontier.md: a row either reader supports with a cited
    number stays; where they disagree on a rank-1 method, a number or a limit, the row lists both with their sources
    under "Disagreements" and the PI checks the cited passage before choosing areas from it;
  - `literature.py add <answer> --batch <dir> --by codex|claude` files each reader's papers;
  - `python3 scripts/frontier_check.py` must pass.
  A user direction, an underserved thesis or an observation the best account cannot explain extends the survey to it
  (refresh with that goal) rather than being dropped; milestone blockers keep their direct path to a prereg.
- **Choosing rows.** Rotate among the eligible open points. Before choosing, list per row assigned / proposed /
  adopted / first-tested from the batch records, and give rows with no first test priority: a row counts as covered
  only by a candidate whose first test could change that row's ranking or best explanation (a batch named for a row
  that returns a question on another row leaves it uncovered). A PI lead or candidate passes the same check and names
  its row.
- **`$B/areas.md`**, before the batch starts; both scouts get it:
  - per area, the goal, row (paper id) and open point it comes from;
  - the user's constraints, apart from the PI's optional hypotheses; the intervention stays open unless the user
    fixed it;
  - **the measured baseline record**, from our records: the strongest eligible recipe, its matched cost, its executed
    outcome on our units, the residual damage it leaves and where (experiment id, results path);
  - for a method batch, **`- Families:`**: up to three distinct eligible recipe families most likely to change this
    decision (a family differs in how it works, not in a tuning choice; simple combinations of existing methods
    count), cited from published comparisons or established practice, the strongest representative of each with its
    measured row, and why others are excluded; the list is kept in frontier.md and reopened only on new evidence
    (scout_batch.sh warns when the line is missing);
  - for deficit repair, the residual headroom over the best family, its uncertainty, the meaningful gain and the
    attainable precision (a noisy gap alone never proves impossibility).
- **Measured rows first.** A family or baseline without a measured row gets the cheapest matched comparison first (a
  baseline-type prereg: the strongest recipe on our units at matched cost, its failures itemized), before method
  candidates in that area; a question from papers or a prediction may be scouted before it. A claimed contradiction of
  a paper includes a reproduction of its closest row within a tolerance; a new setting says why it matters.
- scout_batch.sh exit 4 = refresh the frontier, then choose areas; exit 3 = refresh the chosen area's literature slice.

### Step 1: When to run a batch
Batches cost the most model spend; scout only for a missing idea.
- **Before another batch**: name in Now the open deliverable it would advance and the missing idea it must supply. If
  the records already support the requested answer, a design, a pending gate decision, an authorized feasibility check
  or a review correction, do that first. Independent work goes on in parallel.
- **Before another batch on a question whose batches adopted nothing**: write in Now the eligible units left, the largest
  gain they can still show against the smallest difference they can detect, and the last batches' rejection reasons.
  Units too few to detect what would count -> a decision row (more units, another observable, or stop), not a batch.
- **The count.** Scouting is paced by **distinct untested new questions or mechanisms with a viable first test**
  (qualified PARK checks and First tests included; locked comparisons, continuations, added arms and milestone work do
  not count). Before a batch, write in Now that count (distinct first tests ready or adopted, each assignable to its
  own lane; one question counts once, whatever lanes it holds) against our research lanes, our idle lanes separately, and adopted-awaiting-a-fact, in review, locked and launch-checked
  separately. When the count falls below our research lanes, start **one larger batch** with several fresh areas and
  the PI's leads and candidates, the gate on all its candidates at once, rather than several small ones (batches of
  1-3 candidates cost the most per adoption). A batch started while the count covers the lanes is waste.
- **A new input** is required: an experiment closed, `process/observations.md` changed, areas not scouted in the last
  three batches, or idle lanes with nothing ready (the idle order's (c)). Never on a timer; idle GPUs never lower the
  bar. `roles.txt` names the new input. The same observations and areas as a batch that adopted nothing are not a new
  input. Project-made batch scripts go through the same `cx` / `cl` (the `slot` gate)
  and this rule.
- **Rejected families.** Every scout area and PI candidate is screened by parent and mechanism, whatever the area: a
  family the gate rejected or parked (the same parent or mechanism) goes back only with something new named in the
  candidate (an observation, a contradicting paper or a different intervention; a graveyard entry: its `revive_if`
  met). An idle lane alone never reopens it.
- **Same areas again** = the same decision, incumbent and eligible units as an earlier batch, under any area keys
  (reuse the earlier keys): stage 2 gets the last two batches' dispositions.
- **Spent searches**, two stops:

  | Trigger | Action | Restart on |
  |---|---|---|
  | two batches on the same areas adopted nothing | scout_batch.sh stops (exit 5) | a `- New fact:` line in `$B/areas.md` (a measured result or fact new since those batches), or other areas |
  | two consecutive batches on one component yielded neither an adoption nor an actionable PARK | in the same wake, the scouts move to another authorized component or field-level question; the PI diagnoses the failed search; do not raise effort or rerun the same scouts | a substantively different question, intervention, derivation or new evidence; none -> a decision row naming the missing input |

  A seat that proposed nothing after both stages is marked `<seat>.EMPTY` in batch.done: read why before the next
  batch.
- **Read the gates' reasons** and act on the reason:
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

### Step 1: Budget and cycle time
These bound every test the process leads to.
- **No total budget**: no charter-wide GPU-hour or $ total, no "x % of the budget spent" stop; a charter line of that
  kind (left from the old engine) is removed.
- **Per-experiment cap** is the user's number in the charter; never invent or tighten it (a quote like "not much GPU"
  is not a number: ask once). A strong question whose decisive test exceeds the cap is a decision row with its cost,
  never closed as infeasible.
- **Cycle time**: every run is designed to return a readable result within a few hours of wall clock (default 4 h
  from submission to scored rows; the charter's `Cycle:` line overrides with a reason). The wall clock, not the
  GPU-hours, is what the cycle bounds: parallel lanes count.
  - A larger study is a sequence of such runs, each with its own decision (go on, change, stop) written in the prereg
    before it starts.
  - Smallest decisive slice first (fewest units, tasks, arms and shortest cap that still resolve the margin), then
    extensions only if it says so.

### Step 1: Inputs the scouts get
What the scouts read; kept by the PI, no extra model call.
- **Facts, not a picture.** `$B/areas.md` and the batch's observations carry scope, measured facts (source, status),
  baselines and the user's words verbatim. No reading of results, example hypothesis or PI model: those go to
  `$B/leads.md` (stage 2 only), a PI candidate (`--add`) or a decisions row. The form of answer the user asked for (a
  design, a model) is scope: it goes into areas.md verbatim.
- **Observations**: `$B/observations.md` = process/observations.md (kept at every close, step 8) newest first; lines
  of families the last two batches proposed or adopted move to the end (a fresh contradiction of them stays on top);
  never drop a line. A batch scoped to one goal (Portfolio) gets only that goal's frontier rows, literature slice and
  observations (none -> say so; the scouts start from literature): one prolific topic's observations otherwise pull
  both scouts to it.
- **Literature**: `knowledge/literature/map.jsonl`, one row per paper (result, assumption, endpoint, open,
  contradicts), filled by `python scripts/literature.py add` from every scout, gate, repair and reader answer that has
  a `searches` block. `literature.py slice` writes the rows of a batch's areas into the packet. When it prints few
  papers (< 10) or a newest month older than about two months, refresh that area first with one **Codex** literature
  reader (prompts/literature_reader.md; packet = charter + the slice; `cxs`), then file its answer.
- **Areas**: include the active thesis with the fewest adoptions in the last two batches.

### Step 1: PI leads and candidates
A PI idea enters as a lead or as a candidate; neither reaches the scouts' blind first pass.
- **Lead** (a hunch, a question, an idea-board claim or graveyard entry to revive): the next batch's `$B/leads.md`,
  one `## L<n>` each: the source (paper passage, observation line, finding id) and the question, in a few lines.
  scout_batch.sh gives it to both scouts in stage 2 only; each develops it into its own candidate or drops it with a
  reason, and repairs it after a gate like any of its candidates.
- **Candidate** (a design the PI has worked out, a methods.md design): `candidates.py $B --add pi.md`, a full
  `## <source>` section with the gaps fields and its novelty evidence, usually 0-3 (no count is refused), joining a
  two-scout batch: the script refuses --add before a Codex attempt (`CODEX_ONLY=1` runs the missing Codex seat when a
  batch has none; `--repair` for already-gated candidates). The gate, repair and adoption rules apply as to a scout's.
- **Novelty evidence** of a PI or methods.md candidate: a dated search on the component and the operation under other
  names, the closest paper's method passage, our graveyard by mechanism; reuse a dated search that covers it, or
  search first; when the user asks for the latest work, search through today. Scout candidates carry theirs in the
  searches block.

### Step 1: Run the scout batch
Two scouts, blind to each other and to you, propose the candidates, in **two stages** (prompts/scout.md, then
prompts/scout_stage2.md by resuming the same session): one starts from the literature slice of its areas, the other
from the observations; each commits its first pass before stage 2 hands it the other source. Rotate which model
starts from which source, and the areas, every batch; `roles.txt` records it.

```
B=$(mktemp -d scouts/$(date +%y%m%d-%H%M)-XXXX)
A="areas of this batch, from process/frontier.md (limits / open points of the best methods)"
source scripts/kit.sh; spawn $B/batch.out $B/batch.err bash scripts/scout_batch.sh $B "$A"
```
- scripts/scout_batch.sh does the mechanics and decides nothing (seats, literature slice, packets, both stages,
  filing the searches, `$B/batch.done`: see its header).
- A failed role (`$B/<seat>.FAILED`) is retried as a new attempt file. Each scout completes both stages, an empty
  first pass included; an empty final answer carries its documented repair and alternative attempts.
- `candidates.py` writes `$B/counts.json` (candidates per seat and added, outside the blind packet); no acceptance
  quota applies.

### Step 1: Pre-gate attack
After both stage-2 answers and before the gate, each candidate is attacked once by the other scout seat and answered
once by its author. First passes stay independent.
- **Attack**: the other seat's scout thread is resumed (`cxmr` for the Codex seat, `clr` for the Claude seat; a PI
  candidate: a fresh `cls`) with the candidate and one question as its PROMPT:
  - a causal candidate (its WIN or hypothesis turns on which cause acts): "give one concrete case where the rival cause
    produces the same result on these units";
  - a method candidate: "name the strongest omitted eligible recipe or uncharged cost and an outcome under which it
    would be selected, or say none found".
- **Answer**: the attack goes into the author's `objections.md` and the author answers as a repair ("Repair and
  re-gate", prompts/scout_repair.md): a separating intervention, a method contest, or `dropped`. This answer does not
  count as the candidate's repair after the gate.

### Step 1: Value gate
Fresh calls, Codex and Claude, each on **every** candidate, in parallel and blind to each other's answer. Input: both
scout lists and any PI candidate (`--add`).
- `python3 scripts/candidates.py $B [--add pi.md]` writes `$B/candidates.md` (each candidate as `## K<n>` with its gaps
  fields, random order, no scout name or rank) and the K -> source map `$B/keys.md`, outside the packet;
  `candidates.py $B --claude` copies every `## K<n>` section, ids unchanged, into `$B/candidates_claude.md`.
- Both packets hold the same records and the gate directives; then:
```
touch knowledge/graveyard.jsonl knowledge/outcomes.jsonl; mkdir -p knowledge/literature
python scripts/packet.py $B/gate_codex CHARTER.md process/frontier.md HISTORY.md process/theses.md knowledge/claims_index.md experiments/index.md \
  knowledge/graveyard.jsonl knowledge/outcomes.jsonl knowledge/literature
python scripts/packet.py $B/gate_claude CHARTER.md process/frontier.md HISTORY.md process/theses.md knowledge/claims_index.md experiments/index.md \
  knowledge/graveyard.jsonl knowledge/outcomes.jsonl knowledge/literature
for g in codex claude; do cp prompts/value_gate.md $B/gate_$g/PROMPT.md; python3 scripts/directives.py gate > $B/gate_$g/directives.md; done
cp $B/candidates.md $B/gate_codex/; cp $B/candidates_claude.md $B/gate_claude/candidates.md
cx "$PWD/$B/gate_codex" "$PWD/$B/gate_codex.md" "$PWD/$B/gate_codex.jsonl" & track "$B/gate_codex" "$PWD/$B/gate_codex.md"
cl "$PWD/$B/gate_claude" "$PWD/$B/gate_claude.md" "$PWD/$B/gate_claude.json" & track "$B/gate_claude" "$PWD/$B/gate_claude.md"
```

### Step 1: Apply the gate verdicts
The gates decide; the PI applies the first row that matches and records it (no PI judgment between a gap and its
verdict, no overrides). "Valuable" = both gates rate the question strong or moderate.

| Gate result | What happens |
|---|---|
| `repair: settled` (cited evidence answers it, or a cited bound shows it unresolvable under every permitted design), or `dropped` by the author | not adopted, at once |
| valuable, verdict PASS / MERGE / PARK with its `missing` fact | **Adopt** (verdicts below; zero adoptions in a batch is normal) |
| valuable, for a component the charter marks `deliverable: math` | **Derivation** ("Step 1: Derivation"), no First test |
| valuable, and every remaining objection is about the test (a rival that can satisfy WIN, a comparator, precision, cost, a design defect) | **First test** ("First test and PARK"), no repair round |
| one gate strong / moderate, the other incremental or superficial | **Value split**: both threads re-gate with value_gate_revise.md and the other gate's deciding citation in `objections.md`; a shown duplicate or a decision no outcome changes retires it, a decision left open makes it valuable and the rows above apply |
| anything else (both incremental or superficial, a REJECT of the question) | **Repair** ("Repair and re-gate"), then the re-gate's answer goes through this table again; still not adoptable -> not adopted, the open question recorded |

**Verdicts** (when they differ, take the more cautious):
- PASS -> a new claim.
- MERGE -> an arm or revision of the named parent claim, only while the parent is open (hypothesized / running). A
  MERGE onto a closed or parked parent is judged as its own claim (the parent's result is its context).
- PARK -> a hypothesized claim and its feasibility check ("First test and PARK"); a PARK alone authorizes no
  confirmatory run. A PARK whose `missing` does not name the one fact, its cheapest measurement and the two different
  decisions its values would trigger is repaired.

**Protect the question.** A re-gate's `accept_if` or `design` text is rated itself against the candidate's original
`root_question`: a knob, a choice among existing configurations or a question the root question does not need is
incremental -> not adopted. A mechanism the gates object to is split off as its own diagnostic contrast, never deleted
to make the rest pass. An `accept_if` both gates write (or one confirms in one sol / Sonnet call) is adopted with its
text carried verbatim into the prereg.

### Step 1: First test and PARK
Both measure on development units before anything confirmatory; records and derivations come first (an executor,
Sonnet, read-only on archived results, answers what existing unit-level records can).

| Route | What is measured | Budget | Result |
|---|---|---|---|
| **PARK** | the one missing feasibility fact both gates agree on, with the two different actions (eligible units, attainable precision on development data; no result on the question); two different PARK facts: both threads re-gate with the other's `missing` line to agree on one | one development measurement per distinct fact, 2 GPU-h on one lane | the decision the gate named, applied at once, as written; reused wherever the same assumptions hold |
| **First test** | the cheapest contrast from both gates' `design` lines, every rival or comparator they named as a control arm | 2 GPU-h on one lane by default, up to 8 GPU-h when both gates price it so, spread over lanes so it returns within the Cycle | the brief's go / retire / in-between result (below) |

- **The First test brief** (the author writes it from both gates' `design` lines): the contrast, its control arms, its
  cost, a `Contrast:` line (templates/prereg.md), and before any run three results: go on, retire, and in between (default for in between: stop with the
  `finding` line; the question and the new fact go to the next batch's leads). It runs as an exploratory probe
  (`ex $E pN sonnet <cap>`): no design review, no lock; every comparison and the units looked at are recorded.
- Either result is applied at once and reused wherever the same assumptions hold.
- Its result is applied as the brief said (which of go / retire / in between it is: after its Result reading), never
  a second probe of the same contrast:
  - retire -> closed with its result and `finding` line;
  - in between -> what the brief said;
  - go -> a provisional claim (`- Design route: <batch> K<n>` in claim and prereg) and a confirmatory prereg on
    untouched units whose `Gate objections` quotes every open gate objection with its answer; review 1 blocks on any
    left open.
- A further measurement of either kind needs new evidence and a fresh gate.
- A check that fails on our own tooling (a crash, a NaN, a too-coarse implementation) records the failed
  configuration and what it needs; an executor fixes the tooling next round and the question stays open.
- A later prereg that rests on an unchecked feasibility number lists it under `Premises`, and its review checks how
  it was produced. A feasibility number is relied on only after its audit (step 7); a First test or exploratory
  probe reaches a claim only through a confirmatory experiment on untouched units.

### Step 1: Derivation (math components)
For a component the charter marks `deliverable: math`: the result is a reviewed derivation; measurements serve it
and never close it.
- **Start**: a valuable gate result on such a component ("Apply the gate verdicts"), or a derivation the user or the PI
  asks for (it still passes the value gate as a PI candidate). The gates' `design` line is the proof plan.
- **Packet** `P=process/derivations/<id>`: `task.md` (the question, the gate lines, the decision it serves), CHARTER.md,
  `directives.md` (`python3 scripts/directives.py every`), `earlier/` (earlier derivations of the component and their
  reviews), `facts/` (measured facts with criterion, units, scope); `sed "s/{id}/<id>/g" prompts/derivation.md >
  $P/PROMPT.md`; author `cx` (Codex) or `cl` (Claude) to `$P/derivation.md`; save its block.
- **Proof review** by the other model, fresh: `$P/review_N/` with the same files plus `derivation.md`,
  `prompts/proof_review.md` as PROMPT.md, `cl` or `cx` to `$P/review_N.md`. `gap` -> the author revises in its thread
  (`cxr` / `clr`, `rev_N/` holding the review), then review again; at most three rounds, then the open step goes to
  Now as the component's blocker. `invalid` -> the counterexample is recorded, the author revises the statement or
  stops. `known` -> cite and stop. `valid` -> recorded.
- **Record**: `knowledge/derivations.jsonl` `{id, component, claim, file, assumptions:[{id, status: assumed | holds
  (ref) | violated (ref)}], statement, review, verdict, date}`; the claim cites it as evidence
  (`{"type":"derivation","ref":"<id>"}`), scoped "under A1..An".
- **Measurements** only for its `obligations`: a probe or First test brief names `Resolves: <id> A2 | constant c`. A
  result marks that assumption holds or violated in its scope (its Result reading says which); a violated assumption
  narrows the statement's scope or starts a new derivation; it never retires a valid proof, and no general claim on the
  component is stated from a measurement (a measurement is a fact with its criterion, units and scope). The charter's
  final acceptance test (if it names one) still runs as an experiment.
- Several derivations of one component may run in parallel (different models, assumptions or routes); the GPU
  lanes do not set their pace ("Idle lanes: report" in "GPU lanes").

### Step 1: Repair and re-gate
- **The author repairs**, not the PI (`keys.md` names the source): one repair per candidate, one more only with new
  evidence (an observation, a measurement or a paper the first round lacked).
  - Write `$B/pk_<author>/repair_N/candidate.md` (the `## K<n>` section) and `objections.md` (every gate reason so far,
    all rounds, both gates, quoted); `cp prompts/scout_repair.md $B/pk_<author>/repair_N/PROMPT.md`.
  - Codex scout: `cxmr "$PWD/$B/pk_codex" "$PWD/$B/repair_N_codex.md" "$PWD/$B/repair_N_codex.jsonl" "$PWD/$B/<last
    codex jsonl of that thread>" repair_N/PROMPT.md`; Claude scout: `clsr` on its thread with its last .json; a PI or
    methods.md candidate: a fresh `cls` on CHARTER.md, process/frontier.md and the repair_N folder. Sonnet / sol.
  - All candidates of a batch in parallel, in the same wake as the gate answers.
- **Re-gate on the thread that judged it** (it holds the records and papers already read), not a fresh batch:
  - check first that the repaired `## K<n>` carries the author's estimand and WIN / KILL (a summary only -> resend);
  - write `$B/gate_codex/revise_N/candidate.md` (the revised section, the old id, a 3-line diff: what changed, which
    reason it answers) and `objections.md`, `cp prompts/value_gate_revise.md $B/gate_codex/revise_N/PROMPT.md`, then
    `cxr "$PWD/$B/gate_codex" "$PWD/$B/regate_N.md" "$PWD/$B/regate_N.jsonl" "$PWD/$B/<last jsonl of this thread>"
    revise_N/PROMPT.md`; the Claude gate the same way with `clr` (a fresh `cl` for a candidate it never judged).
  - The two re-gates do not see each other's verdict; only a value split passes the other gate's deciding citation.
    The re-gate's `candidate.md` of the last permitted round says `last repair`.
  - Recorded in the original batch's dispositions.md; a fresh batch only for a new question or a thread older than
    7 days.

### Step 1: Record dispositions and adopted claims
- Write `$B/dispositions.md`: K, source, both gates' verdict and class, repair rounds, the rule that applied, and for
  every candidate that advances the gates' `shown` and `open` lines (a PARK: its `missing` quoted).
  - The claim carries them; `open` is the prereg's contribution, and the prereg quotes both lines with the batch id, so
    its review sees them.
  - A prereg whose question or intervention changed materially goes back to the value gate.
  - Papers the gates read go in with `literature.py add`.
  - A gate's "published" / "already shown" is never dropped from the disposition.
- Every adopted candidate -> claims.jsonl: the next free `C-` id, status hypothesized, kind `solution` for a method
  (the finding it uses in `parents`) and `hypothesis` otherwise, `thesis`, `root_question`, `value_class` and `gate` =
  the batch, its estimand, falsifier, source `scouts/<batch>`.
  - A `reuse:` of a claim updates that claim by id (keep its evidence and parents).
  - A `reuse:` of a graveyard entry G gets a new claim with `"revives": "G-.."` and the old claim ids as parents.
  - A new thesis -> theses.md + the decision row.
- A PARK gets its feasibility check assigned now (ready buffer, idle order).
- An adopted method does not stop at the record: a PASS gets its prereg (step 2: the strongest existing method as
  comparator at matched cost, win / kill rows) into the ready buffer now; a PARK's passing check queues the
  comparison; it stays in RESEARCH.md Queue until it is tested, killed or a decisions row parks it.

### Step 1: Continuations
Further GPU work on an existing line needs the gates again.
- A registered next step, an audit recommendation, a MERGE, an adopted parent, a prior lock or a general user
  direction confers no GPU time by itself.
- A probe that answers an existing gate condition applies the recorded decision at once; a new comparison it suggests
  goes to the gate as a PI candidate with that evidence, never to another search to rediscover it.
- After a hold or kill, any follow-up is a new candidate for the value gate, with the unresolved decision it
  settles; the same test is never repeated at a larger size or with more seeds.
- For further GPU work, give both gates the nearest completed comparison
  and its result; both must rate the remaining contribution strong or moderate and name the decision existing
  evidence cannot settle.
- A MERGE that adds no GPU work needs no separate gate.
- Explicit bounded user assignments and user-approved milestone acceptance tests keep their exceptions.

### Step 1: Calibration and trial measure
- **Calibration**, every 4th batch (written with that batch's dispositions, not later): put 4 candidates of recent
  batches (2 adopted, 2 rejected, shuffled, verdicts hidden) in one decisions.jsonl row asking the user to rate them
  strong / moderate / incremental / superficial. It never blocks. Where the user and the gate disagree, add the
  pattern to CHARTER.md's "Weak for this project" (ask the user) and note it in process/CHANGELOG.md.
- **Trial measure** (six batches from the kit commit that added it): per batch cohort, followed to closure: reviewed
  experiments launched, results that changed a named choice or retired an option at matched cost, model spend and
  GPU-hours per such result (RESEARCH.md Recent); never the supported fraction.

### 2. New experiment
```
n=$(ls -d experiments/E-* 2>/dev/null | grep -E '/E-[0-9]+$' | sed 's/.*E-//' | sort -n | tail -1); E=$(printf 'E-%04d' $((10#${n:-0}+1)))
D=experiments/$E; mkdir "$D" && mkdir -p "$D/calls" "$D/code" "$D/results" && sed -e "s/{id}/$E/" -e "s/{title}/<short title>/" templates/prereg.md > "$D/prereg.md"
python3 scripts/literature.py slice --areas "<comparator and rival paper ids / names>" --out $D/related.md
```
- `mkdir "$D"` fails if the id is taken: take the next.
- `related.md` holds the literature rows the comparison rests on; the author, the reviews and the audit read it
  (refresh it when the comparator or rival changes).
- Fill every line of the prereg, including `Where`: the GPUs you assign (dedicated first, the shared queue in
  parallel: "where GPU work runs"; ssh GPUs never shared by two running experiments; SLURM allocates its own). Write
  the same assignment and its release condition in RESEARCH.md Now.
- Link the claim ids (`planned`, not evidence). One experiment carries several claims only when each keeps its own
  decision rule and outcome line.

**Author** (both models design, as both propose):
- The model whose scout proposed the candidate (`keys.md` of its batch); a PI, methods.md or user candidate: Codex for
  odd E numbers, Claude for even. Write `- Author: codex | claude` in the prereg.
- Claude author = the PI, as below.
- Codex author: the PI writes `$D/gate.md` (the claim, both gates' shown / open / design lines, every open objection),
  then `python scripts/packet.py $D/calls/author $D/gate.md $D/related.md templates/prereg.md CHARTER.md
  process/frontier.md process/theses.md experiments/index.md <records the claim cites>`, `sed "s/{E}/$E/g"
  prompts/prereg_author.md > $D/calls/author/PROMPT.md`, `python3 scripts/directives.py all >
  $D/calls/author/directives.md`, `cxm "$PWD/$D/calls/author" "$PWD/$D/calls/author_0.md"
  "$PWD/$D/calls/author_0.jsonl"`; save the ```prereg block verbatim as `$D/prereg.md` and fill only `Where` and the
  claim link.
- Codex revisions continue that thread: copy `review_N.md` (and any new `results/probes/pN.md`) into
  `$D/calls/author/rev_N/`, `sed "s/{E}/$E/g" prompts/prereg_author.md > $D/calls/author/rev_N/PROMPT.md`, `cxmr
  "$PWD/$D/calls/author" "$PWD/$D/calls/author_N.md" "$PWD/$D/calls/author_N.jsonl"
  "$PWD/$D/calls/author_<last>.jsonl" rev_N/PROMPT.md`, save the block again.
- The PI does not edit a Codex author's design; it runs the probes the author names (step 3) and the mechanics.

### 3. Review
The model that did not author the prereg reviews it; the author finishes the design first. Design review is for
experiments whose result becomes a claim or a reference later comparisons rely on. Without it:
- fact probes and First tests run from a brief as `pN` calls (no lock);
- a baseline or feasibility check is a prereg locked with `- Reviewed: none (baseline brief)` / `none (feasibility
  brief)` instead of a review (packet.py accepts it while no review file exists), then smoke and the pre-launch check
  as usual.
Nothing rests on their numbers until audited (baselines, feasibility counts) or confirmed on untouched units (First
tests, exploratory probes).

### Step 3: Before review 1 (decision table, sample size)
- The author fills the prereg's decision table itself (every outcome region -> its action, the boundary cases, the
  reachable outcome under the rival) and checks it against its own rules: a review is not where the design is
  finished.
- If every reachable outcome leads to the same next experiment or action, do not run it (unless the measurement
  itself is a required deliverable); check first whether existing evidence already determines the action.
- **Sample size first.** The prereg's `Sample size` line states, from the records or a probe, the noise of the
  registered estimand at `Units per arm` (paired SD of the difference, or the binomial SD) and the smallest difference
  the run can detect with the registered test; it must be smaller than the gap between the win and kill thresholds.
  If it is not, change the design before review 1 (a paired or more direct estimand, more units the budget allows, a
  narrower claim); after a review, a precision blocker takes a different design or a narrower claim, never more of the
  same test. Use a standard test from the menu in templates/prereg.md rather than a custom one.

### Step 3: Run a review
- `python scripts/packet.py $D/calls/review_N $D/prereg.md $D/related.md $D/code CHARTER.md process/frontier.md process/theses.md experiments/index.md`
  (+ `$D/results/probes` when probes ran, + any scorer or input the prereg names, + for N > 1 the version the last
  review saw as `prereg.prev.md`), `python3 scripts/directives.py all > $D/calls/review_N/directives.md`, `sed
  "s/{E}/$E/g" prompts/reviewer.md > $D/calls/review_N/PROMPT.md`.
- Claude author: `cxm "$PWD/$D/calls/review_N" "$PWD/$D/review_N.md" "$PWD/$D/calls/review_N.jsonl"` (sol medium).
- Codex author: the same packet to `cls "$PWD/$D/calls/review_N" "$PWD/$D/review_N.md" "$PWD/$D/calls/review_N.json"`
  (Sonnet).
- Before each Codex call, check the packet and the markers already due yourself; add an approval marker only after its
  pass.

### Step 3: Answer a review
- The author decides each issue before any edit, by its flip and bound, not by the count of issues (`packet.py`
  refuses the next review packet otherwise: its header): first ask whether the procedure on these units can reach its
  flip:
  - if not, reject it with evidence that applies to the registered units and setup (the next review confirms or
    reopens it);
  - if a cheap measurement settles it, measure (a probe);
  - if it can, prefer deleting the rule, branch, stage or arm it exploits over adding one, as long as the design keeps
    the comparator, arms, endpoints and staging needed to separate the rival, reach both WIN and KILL and meet Cycle;
    otherwise redesign, or drop the prereg.
  An issue without a flip and a bound, or one asking for more seeds, samples or units, is rejected without a fix. A
  review with no issues is a valid pass.
- Record each issue's disposition in the prereg: `- Review N issue k: accepted — <the body clause that closes it> |
  removed — <the rule / branch / arm deleted> | measure — <the probe> | partial — <what remains> | rejected — why`.
- **Fix in the body**: edit the equation, threshold, comparator and action where the executor and scorer read them,
  and move the superseded wording to the revision history; never a note that says "where the text below differs, this
  rules".
- **Redesign, not fallback branches.** When a review breaks a design, change the design; do not add conditional
  fallback branches (`if X fails, then ...`) to keep it alive.
- What goes back to review and what to a fix check: "4. Fix check, then Lock".

### Step 3: Probe
- A review issue or a doubt that turns on a measurable fact (eligible units, whether a needed tier / combination
  exists and how many, a stored dtype, time or memory per unit, a quantity that may be empty or constant) is probed,
  not argued over rounds: `ex $E pN sonnet 3`, brief `calls/exec_pN.PROMPT.md` = the executor prompt (step 5) plus
  the facts, how to measure each and the follow-up per possible answer, development units only. A probe that
  compares settings, methods or components carries the `Contrast:` line (templates/prereg.md) and runs every arm of
  the comparison in that one call.
- **One call carries every open fact** of the experiment. A later probe of it adds `Already measured: <earlier probe
  files, what each answered, the fact they leave open>` (a re-run says why the earlier one did not answer); from the
  fifth on, also `Plan: <the facts still open, all in this call, what each answer changes>` and the experiment's
  Result reading exist (`ex` checks both). No cap: a needed fact is always measured.
- The executor builds it on the family harness, screens every arm first and keeps what later probes reuse
  (prompts/executor.md "Probe call").
- It writes `results/probes/pN.md` (no file = the probe failed); its Result reading comes before the result moves
  the plan; the next review round (or fix check) starts only with that file in its packet, never with the
  measurement promised or argued.
- **Exploratory results.** Record every exploratory comparison, the failed ones and the units looked at included. A
  promising one goes first to the next gate or prereg, citing the result and how it was selected; its confirmation
  uses untouched units, and review, lock and audit rules stay.

### Step 3: Round cap
- **Two design reviews per question** (a trial; the same decision and intervention), counted across revisions,
  `Revises` and redesigns, and counting a fix check whose closure needed a new design choice (preregs started before
  the commit that set two keep four). Blocking means an error
  shown to change the decision (statistical ones included); anything else is advisory.
- Before the cap, cut the prereg to the smallest decisive design with a standard test, with every outstanding probe's
  result in the packet.
- At the cap, when the last review leaves a blocker or asks for a probe, or the design later needs another
  substantive edit:
  - the only blocker left is a fact a probe measures -> **return with the measurement**: run the probe at once (an `ex`
    probe call, or a feasibility measurement within the PARK budget); its result reopens the question once as a new
    prereg (new E, `- Revises: E-old`, the probe in its packet, one review; a blocker it leaves ends the question)
    without a new value gate, unless the result itself retires it as the decision table said;
  - otherwise drop the prereg or return the question to its scout for redesign (a materially changed question or
    intervention goes back to the value gate); the same question has no further reviews.
  A fix check cannot waive this; a second drop at the cap ends the question.

### 4. Fix check, then Lock
Three cases, by what changed since the last review:

| Change since the review that passed or raised the issues | Next |
|---|---|
| none, and that review said `ok_to_lock: true` | lock |
| only the edits that review asked for, made as it asked (no new design choice) | fix check, then lock |
| any other substantive edit (arm, estimand, verdict rule, threshold, action, a deletion), or a fix that needs a new design choice | the next design review (N+1, the reviewed version as `prereg.prev.md`), within the round cap |
| no edit, the author rejected the issues with evidence | the next design review, which confirms or reopens them |
| a wording-only edit no executor or scorer reads | fix check, then lock |

- **Fix check**: `mkdir -p $D/calls/fixcheck_N && cp $D/review_N.md $D/prereg.md $D/calls/fixcheck_N/ && cp <the
  version review_N saw> $D/calls/fixcheck_N/prereg.prev.md` (+ every `results/probes/pN.md` a `measure` disposition
  cites, + `directives.md` as in "Directives"), `sed "s/{E}/$E/g" prompts/fix_check.md > $D/calls/fixcheck_N/PROMPT.md`, `cxl "$PWD/$D/calls/fixcheck_N"
  "$PWD/$D/fixcheck_N.md" "$PWD/$D/calls/fixcheck_N.jsonl"` (Codex, effort low, no search; a Codex author's prereg:
  `cls "$PWD/$D/calls/fixcheck_N" "$PWD/$D/fixcheck_N.md" "$PWD/$D/calls/fixcheck_N.json"`). It checks each issue's
  counterexample against the body clause, not the design again.
- Any `partial`, `log-only`, `missing` or `conflict`: fix the body (or reject with a reason) and run it once more; a
  second failure goes to the next design review within the round cap. On a pass add
  `- Fix-checked: fixcheck_N, sha256 <hash>`.
- **Lock**: `(cd $D && sha256sum prereg.md > prereg.lock)`, only after `- Reviewed: review_N, sha256 <hash>` or
  `- Fix-checked:` names a file with `ok_to_lock: true` for this version, or a baseline / feasibility brief says
  `- Reviewed: none (baseline brief)` (step 3) (`ex` refuses every call but a probe `pN`
  until then).
- A locked prereg is never edited.
- A change **before any data**: `(cd $D && cp prereg.md prereg.rN.md && mv prereg.lock prereg.rN.lock)`, edit, add
  `- Revision N: date, what, why`, review again, lock again.
- A change **after data**: a new experiment with `- Revises: E-old`.

### 5. Execute
Who runs what, at which model tier, from which brief; then the report status decides the next step, and the
pre-launch check gates the full run.

### Step 5: Who executes
- **You, directly**, only for work that changes no code and no data: submitting registered jobs whose code exists and
  passed its smoke, re-running `finalize.sh` / `score.py`, `scancel`, filling end lines. You still append the
  jobs.jsonl lines.
- **Reuse before new code.** Experiments of one family (same arms or scorer, another setting) run one shared,
  versioned launcher / analyzer (`code/` of the first, or a shared folder the prereg names by commit): a new
  experiment passes parameters, not a re-written analyzer. Submit / collect / re-score / report of such runs are
  scripts; an executor is called only for new logic or a failure.
- **An executor** for everything that writes or fixes code, data, data loaders or shared helpers, and for every
  failure diagnosis. If you find a bug yourself, you do not fix it: it goes into a fix-round brief, or a prereg
  revision when the registered procedure itself must change.

### Step 5: Executor model tier
Three tiers by importance; the brief's line `Executor: sonnet-low | sonnet | opus — <reason>` decides:

| Tier | For | Call |
|---|---|---|
| **Sonnet / low** | calls that write no code: submit a smoked job, collect finished results, re-score, fill report.md from results, cleanup | `ex $E N sonnet <cap> low` |
| **Sonnet** / medium | probes, First tests, settings / memory fixes, a crash with a traceback, `small` code and new code whose correctness a smoke or known-answer test checks | `ex $E N sonnet <cap>` |
| **Opus** / medium | only with one of three reasons written after the dash: `untestable:` new code that no smoke, known-answer, oracle or identity test can check (say why: a new estimator, numerics, concurrency, a shared helper other experiments read), `same failure` (a Sonnet fix round already failed on it once), or `audit finding` (a logic finding of an audit) | `ex $E N opus <cap>` |

`ex` runs Sonnet unless the brief's Opus line starts with one of these three reasons.

### Step 5: Write the brief and start the executor
- A brief or prereg that compares settings, methods or components carries the `Contrast:` and `Reference:` lines;
  before it goes out, check them against the charter's `Component structure` (what is chosen jointly, what is
  attributed alone) and that the reference is the original, unmodified system unless the line gives its reason.
- The brief is the executor prompt plus what this call needs. Point it at exact files instead of letting it search;
  its "This call" section has a **Start from** block: the closest working code to start from (path, function), the
  entry command and its expected output, the smoke test that applies, the files to read or change (prereg lines,
  helpers); for a fix round the previous report's status line, the failed command and the last lines of its
  traceback. Unknown items are written "unknown" (the executor finds them), never left out.
```
{ sed "s/{E}/$E/g" prompts/executor.md; echo; echo "## Site notes"; python3 scripts/sites.py notes;
  echo "## Job scratch: $(python3 scripts/sites.py get 'Job scratch' || true)";
  echo "## Assets: $(python3 scripts/sites.py get Assets || true)"; echo "## Download: $(python3 scripts/sites.py get Download || true)";
  echo "## Charter limits"; awk '/^## /{f=(tolower($0) ~ /scope|weak|resource|limit/)} f' CHARTER.md;
  echo "## Directives for executors"; python3 scripts/directives.py exec;
  echo "## GPUs: <assigned>"; echo "## This call"; echo "Start from: <closest working code; entry command + expected output; smoke test; files to read / change; fix round: status line, failed command, traceback end>"; } > $D/calls/exec_1.PROMPT.md
source scripts/kit.sh; ex $E 1 sonnet 10      # background, streams to calls/exec_1.jsonl, registered for the wait
```
- When it ends: `cresult $D/calls/exec_N.jsonl /dev/null` (exit 1 = an error or a budget stop: record it in Now) and
  read only `report.md` (a probe: `results/probes/pN.md`).
- Every brief and receipt stays in `calls/`, numbered.

### Step 5: Act on report status
| report.md status | Do |
|---|---|
| `running` | the jobs come in through the check |
| `smoke_pending` | when the smoke job's end line is there, `exec_2` with "continue after the smoke" |
| `ready` (smoke passed, `code/launch.sh` written) | the pre-launch check (below) |
| `done` | score (step 6) once every run has its end line |
| `failed` / `blocked` / `infeasible` / smoke failed, or the call ended without a report | decide in the same wake: a fix round (`exec_N+1`, a short brief of what to fix and that the last call ended early when it did, the cap you choose), a prereg revision (step 4, only before data), or abandon (step 8) |
| a probe call (`pN`) | read `results/probes/pN.md` (`probed` / `failed`) |

### Step 5: Pre-launch check
Codex, read-only; the prompt holds the checks (it verifies `results/smoke/manifest.md` and still opens the files,
tracing each registered quantity, sign and operand order through the code to the smoke rows).
- `python scripts/packet.py $D/calls/launch_N $D/prereg.md $D/code $D/results/smoke scripts/score.py CHARTER.md`,
  `sed "s/{E}/$E/g" prompts/launch_check.md > $D/calls/launch_N/PROMPT.md` (+ `directives.md`), `cxl` to
  `$D/launch_N.md`.
- An unchanged passing check is not repeated. After a failed check, once the fix (code, smoke, configuration or
  prereg) is in, continue the same call: write `$D/calls/launch_1/recheck_N/PROMPT.md` (the `diff` of code/ and
  prereg since that check, the new smoke lines, the issues the last check raised; "check each raised issue and every
  changed function; do not re-trace unchanged code"), copy the changed files into `$D/calls/launch_1/` and `cxlr
  "$PWD/$D/calls/launch_1" "$PWD/$D/launch_N.md" "$PWD/$D/calls/launch_N.jsonl" "$PWD/$D/calls/<last jsonl of this
  thread>" recheck_N/PROMPT.md`. The resume functions refuse a thread whose last call read over 1.5M input tokens:
  then a fresh `cxl` on a new packet (what changed, the open issues).
- Before launching, read smoke.md's throughput lines (units/s, peak memory per lane, the full run's ETA on the given
  lanes): a lane far below its memory or compute, or an ETA beyond the prereg's expected time, gets a fix round
  first; when another place (dedicated lanes, another partition) would finish sooner, launch there.
- `ok_to_launch: true` for the hash in smoke.md -> you run `bash experiments/<E>/code/launch.sh`, the path written out
  (hooks/launch-guard.py refuses it without a passing lock and a passing check newer than code/), and set `status:
  running`; false -> a fix round, smoke again, check again.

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
Codex, blind, once before anything relies on the result.

| What | Audit |
|---|---|
| a scored verdict (win / kill rows) | a passing full-run audit, including whether it reproduces under the conditions it will be used in (machine type, build, engine) |
| a number a later prereg, a claim or a deployment choice will cite | before that first reliance: an audit of that number from its retained inputs and procedure, including whether it reproduces under the conditions it will be used in |
| a run nobody relies on yet (a build, a probe, an uncited feasibility count) | none: `"audit": "not run: nothing rests on it"`, closed unscored (no verdict) |

```
P=$D/calls/audit_N
python scripts/packet.py $P CHARTER.md process/frontier.md $D/related.md $D/prereg.md $D/prereg.lock $D/code $D/results $D/jobs.jsonl scripts/score.py \
  --exclude 'verdict*.json' --blind
sed "s/{E}/$E/g" prompts/auditor.md > $P/PROMPT.md; cp templates/audit.md $P/audit_template.md
python3 scripts/directives.py audit > $P/directives.md
cx "$PWD/$P" "$PWD/$D/audit_N.md" "$PWD/$P.jsonl"    # new analysis code: cx (astra); the same astra-passed analyzer commit in another setting, other audits, re-audits: cxm (sol)
```
- Never in the packet: report.md, the PI's notes, RESEARCH.md, earlier verdicts or audits; a re-audit after a fix gets
  only its own previous audit and checks its findings and what the fix changed, not everything again. `--blind` also
  blanks verdict values printed inside logs and nested results (check its `redacted` counts).
- A failed audit: fix (executor), re-score, re-audit (N+1). An outcome keeps a failed validity audit visible
  (`"audit": "fail: <why>"`) wherever it is cited.
- report.md answers every finding of every audit by number: `- Audit N finding k: rerun | corrected estimate <old ->
  new> | scope narrowed <how> | caveat <the sensitivity, with its number> | rejected — why`; a finding that moves an
  estimate keeps that number next to the verdict.

### 7b. Setup correction
When a setting is corrected (a suite version bump, a fixed scorer, harness, arm or baseline), at any stage:
- List the queued runs, archived rows and claims that used the old setting, and record for each retain / relabel /
  rescore / regenerate / retire with the reason (process/observations.md).
- A study importing rows checks their suite version.
- When the defect is in a shared harness or a kind another project could repeat, report it to the kit (`issue.py
  report`).

### 8. Close
| Experiment | Closed when |
|---|---|
| scored | a passing audit, a final report.md status (done / failed / infeasible), its "Breakdown and outputs" filled for every registered level and "Against published work" filled from the audit's `published` lines (its scope carried into the claim and methods.md); until then RESEARCH.md and every summary call its verdict "not final (audit / breakdown pending)" |
| unscored | its report status and `"audit": "not run: <why>"` |
| abandoned | outcome `abandoned`, the reason, null verdicts, and the resources it held released in Now |

Then, for every close:
- **runs and processes**: no run of E whose last jobs.jsonl line is `running` (else wait, or end it: confirm the
  process / job is gone, then an end line `"status": "abandoned"`); no helper, loop or driver of E is left (watch.py
  ends `bg` helpers of E; end any other by pid).
- **cleanup**: every file E created that nothing will read again is deleted: temporary files, caches, smoke leftovers
  not cited, copies on other servers, task-only models / datasets / checkpoints (keep what the audit and the report
  cite: code/, results/, logs, jobs.jsonl). The executors' report.md "Cleanup" lists are checked; anything they left
  without a reason is removed now. The outcome line records `"cleanup": "<freed, kept: why>"`.
- **outcome line** with every field of templates/outcomes.example.jsonl (computed and auditor verdict, audit pass,
  evidence paths), and:
  - `"finding"`: one sentence on what the run changed beyond its registered verdict (a better rival found, an
    explanation eliminated, a new direction), with its evidence path, or "none"; the verdict is never edited for it;
  - a rerun, void or supersession for a setup reason: `"rerun": {"trigger", "caught_by", "stage", "jobs",
    "gpu_h_spent", "gpu_h_extra", "reusable"}` (unknown stays "unknown").
- **claims**: a claim becomes supported / refuted only when the evidence supports that claim in that direction and is
  an experiment whose last audit says `pass: true` (legacy: audit.json), or a citation in refs.jsonl with
  `verified: true`; otherwise it stays hypothesized. Claims link the experiment as evidence; kill -> graveyard (next free `G-` id, with `revive_if`).
- **per level**: the outcome note says where the claim holds and where it fails (task, model, setting, constraint,
  from verdict.json `checks[].by` and report.md "Breakdown and outputs") and what the outputs and signals show; a win
  carried by one level is recorded as that level's result.
- **theses**: one whose retire condition the audited evidence now meets (or that its last results put at noise level
  on every route) -> a decisions row quoting the condition and the evidence, for the user.
- **records**: RESEARCH.md Now no longer lists E, its GPUs or its answered decisions (decisions.jsonl rows closed by
  id); Recent gets one line, with the audit's `scope` (never broader). `process/observations.md` gets what E measured
  (number, interval and the levels where it differs, audit status, failed tests, without our explanation) unless a
  claim now explains it; then `python scripts/history.py`.
- **what method does it enable**: for every claim this close makes supported (or an audited finding the charter calls
  a mechanism), one entry in `process/methods.md` (templates/methods.md), written now by the PI in a few lines: the
  finding id, its evidence and limits, and either a method design (the intervention, how it uses the finding, where it
  should win and fail, the strongest existing method at the charter's matched cost) or "none: <reason>" (outside the
  scope -> also a decisions row for the user). A worked design goes to the gate as a PI candidate, an unworked idea to
  the next batch as a lead. A design attempt per finding is required, an experiment per finding is not; no separate
  design calls or campaigns over old findings; an old "none" is reopened only when its recorded reason changes.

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
  - runs that cannot keep going -> pausing ("Jobs"); what the next site needs to resume them (partial results,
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
    name as the first name; a container: add its id or set KIT_SITE, and its create line ("Containers" in Setup);
    `- Download:` how models and datasets are fetched here: on a login node with a per-user memory cap, a CPU Slurm
    job, never the login node), its `## <site>` section in site_notes.md (our GPUs here, scratch disks, what must not
    be written to a shared network disk), and process/site_status.<site>.sh when runs here need a probe;
  - `pip install -r <template clone>/requirements.txt`; commit; then continue Now;
  - `away` wakes name runs and calls of the old machine: bring each one's end line and results over as Now says, then
    `--ok` it.
- watch.py judges only this machine's pids and Slurm jobs (`pid@host` lines, jobs' `host`); another machine's, and
  Slurm when it is not reachable here, wake as `away` lines. Codex / Claude session ids (`cxr`, `clr`) do not resume on
  another machine: start a new call from the brief.
- One PI at a time per project: the leaving session ends before the arriving one acts. Two machines on one shared
  checkout (a network disk) are still one PI; the other machine runs jobs only.
- Nothing durable waits for the move: the hourly check commits and pushes the records, so a container that disappears
  loses at most an hour of records.

## Context
- Read short outputs only: report.md, review_N.md, audit_N.md, verdict.json, scout lists, with `head` / `grep` on the
  lines needed, never `cat` of a whole file or log. Logs: only the last lines that confirm a stall, an eta or an end;
  code and diagnosis go to an executor (fix round) or the auditor.
- Packets: a fact goes into a packet once (never the same facts through HISTORY.md, an index and a PI summary); a
  call reads each file once and greps large records (the call helpers' prompt says so).
- The PI cannot run `/compact`; the session compacts itself when the context is full. .claude/settings.json sets
  `CLAUDE_CODE_AUTO_COMPACT_WINDOW=400000` (compact at ~400k instead of up to 1M); it takes effect when the session
  next starts, and only for a session opened at the project root.
- So the records are current before every turn ends, and Now opens with five short lines a summary loses:
  `Method in use`, `Reply owed` (or none), `Running` (and what to do when each ends), `Next` (and why), `Ruled out`
  (with why); the Resume names a missing one (`NOW INCOMPLETE`). The user may open a fresh session daily.
- After a compaction the hook brings back, in this order and under 9,000 characters (a longer output reaches the
  model only as a 2 KB preview): Now, the active directives (rejections always, omitted ids named), the Queue, open
  runs, open decisions, the goal, the site and memory. The first action after a compaction with no `# Resume` block
  above it is `bash hooks/session-start.sh .` (12-17: most compactions of three projects got none); so is one whose
  Resume says entries were omitted. `hourly.py` shows the hook's last runs for the project.
- Numbers you report come from report.md / verdict.json, never from the summary.
- **Fewer calls per turn.** Every tool call re-reads the whole context (~200k tokens): collect independent facts in
  one Bash call (label each part, keep each exit status visible) and batch independent record edits and launches once
  decided; never batch across a step whose command depends on an earlier result.
- **Short output.** Records change by small edits (Edit, appended lines), not by rewriting a file you have not
  changed; routine replies and acknowledgments are a line or two; hypotheses, alternatives, uncertainty and decisive
  tests are never cut short.

## Keeping up with the kit
Nobody updates a project for you; the template only publishes.
- When the template clone has a commit newer than CLAUDE.md's `Kit:` line, open **UPGRADING.md in the template clone**
  (not a copy) and do what it says.
- Apply it in the same wake, before new scouting or launches: every row after `Kit:` in order (copy the named files,
  do what the row asks), then set `Kit:` to the clone's HEAD.
- `watch.py --lanes` prints `KIT BEHIND` on every wake until this is done.

## Problems with the kit itself
Report every kit gap, at once: a kit file that misbehaves; any helper script, workaround or standing rule you are
about to add because the kit lacks it; and any bottleneck a kit rule, prompt or script puts on the research (GPUs
idle or work waiting because of how the kit sequences steps, holds lanes, gathers wakes or routes calls; calls or
rounds the kit requires that add nothing; a check that blocks valid work). A bottleneck report names the rule or
file, the time or GPU-hours lost with evidence (run ids, timestamps) and the smallest fix; the hourly check asks
each time whether a kit rule slowed the work since the last check:
`python scripts/issue.py report "title" --body-file f.md` with what happened, the evidence and the smallest fix; then
work around it locally. The template session answers with `fixed`; adopt it, then `python scripts/issue.py done <id>`.
