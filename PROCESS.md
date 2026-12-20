# Research process (session mode)

One Claude session, the **PI**, runs a project. Fresh model calls do the work around it:
- Claude executors implement and run experiments.
- Two scouts propose questions blind to each other; each starts from a different source (the literature, our
  observations), they swap sources in stage 2, and the areas rotate every batch.
- Both models run the value gate, which tries to retire each question before it gets an id.
- The model whose scout proposed a question authors its prereg; the other model reviews it.
- Read-only reviews and audits go to the model that did not write what is judged.

There is no engine: the flow is this procedure plus the records below. The scripts in `scripts/` and `hooks/` are
helpers that make no decision (each header says what it does; README lists them). Incident evidence behind the rules:
the template repo's docs/PROCESS_history.md.

Sections: `grep -n '^##' PROCESS.md`; read a step's whole `###` sub-section before doing it.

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
| Idea authors, referee, novelty check | read-only, blind ("Step 1: Idea cycle") | authors: Claude Opus / medium and gpt-6.3-astra / medium; evidence: Sonnet, checked by gpt-6.2-sol / medium; referee: sol / medium; novelty of the winner: the top model that did not write it | the evidence sheet and the records | `process/ideas/<id>/` |
| Value gate | both, fresh calls, blind to each other (re-gates resume: `cxr` / `clr`) | Codex gpt-6.3-astra / medium; Claude Opus / medium | anonymous candidates + theses + records | `scouts/<batch>/gate_codex.md`, `gate_claude.md` |
| Prereg author | the model whose scout proposed the candidate; otherwise Codex for odd E numbers, Claude for even (step 2) | Codex gpt-6.2-sol / medium; Claude = the PI | the claim, gate lines, records | `experiments/E/prereg.md` (saved by the PI) |
| Reviewer, fix check | the model that did not author the prereg, read-only | Codex: sol medium (`cxm`), fix check sol low (`cxl`); Claude: Sonnet (`cls`) | a review packet | `experiments/E/review_N.md`, `fixcheck_N.md` |
| Result reader | `codex exec`, read-only, blind to the PI's notes ("Result reading"); its `next` is Codex's own proposal for the next step | gpt-6.2-sol / medium (`cxm`, resumed per experiment: `cxmr`) when it picks the next probe; gpt-6.3-astra / medium (`cx`, `cxr`) for a First test result or a result about to become a finding, candidate, method in use or digest line | the new results, their briefs, earlier probes, charter, directives | `process/readings/<E>-<pN>/reading.md` |
| Planner, referee | `codex exec`, read-only, blind to the PI's plan, reads the records itself ("Joint plan") | gpt-6.3-astra / medium for a goal's first plan, a changed direction, after three closures and every referee; gpt-6.2-sol / medium for a question of the user; sol / low for the next plan inside a set direction (`plan.py` picks) | goal, charter, the user's words, an index of the records | `process/plans/<id>/codex.md`, `referee.md` |
| Design co-proposer, consultant | `codex exec`, read-only, blind to the PI's draft ("Theses and user directions", recipe 1; "Directives", Consult on a question) | gpt-6.2-sol / medium (`cxm`) | the user's request, charter, frontier, observations, attached results | `scouts/<date>-req-<x>/codex.md` |
| Analysis note | `codex exec`, read-only, before a measurement is chosen ("Step 1: Derivation", analysis note) | gpt-6.2-sol / medium (`cxm`) | `task.md` with the question, the decision and the facts | `process/notes/<id>/note.md` |
| Derivation author, proof reviewer | the model whose scout proposed it (PI / user: Codex), the other model reviews; read-only | author: Codex gpt-6.2-sol / medium (`cxm`) or Claude Sonnet / medium (`CL_MODEL=sonnet cl`); a revision after a `gap` review may use the top tier (`cx` / `cl`); proof reviewer (fixes the verdict): Codex gpt-6.3-astra / medium (`cx`) or Claude Opus / medium (`cl`) | a derivation packet ("Step 1: Derivation") | `process/derivations/<id>/derivation.md`, `review_N.md` |
| Executor | `claude -p`, a fresh call per brief | three tiers (step 5); $ cap per call (PI sets) | its brief, the prereg and the code it names | code/, results/, jobs.jsonl, report.md |
| Auditor | `codex exec`, read-only, blind (the executor is a Claude) | gpt-6.3-astra / medium (`cx`) for the full-run audit of a scored verdict whose analysis code is new; gpt-6.2-sol / medium (`cxm`) for a verdict from an analyzer an astra audit already passed at the same commit (other setting), other audits and re-audits | an audit packet (no report, no PI notes) | `experiments/E/audit_N.md` |

**Effort cap: medium for top models.**
- Every call runs at effort medium or lower, ad hoc ones included (a survey, a one-off review, a script that calls
  `codex exec` or `claude -p`). A top model (Opus, Fable / Mythos, gpt-6.3-astra, or a call naming no model) never
  runs above medium: the launch guard refuses it, `ex` runs Opus at medium, the session-start hook caps a user-level
  `effortLevel`. Sonnet and gpt-6.2-sol may run high with the reason in the brief. Mechanical calls (launch checks) and the
  next plan inside a set direction run at low; the PI session at medium (`.claude/settings.json`, templates/claude_settings.json).
- **Codex is never rationed for its usage window**: no seat moves to Claude or from astra to sol, and no call is
  skipped, delayed or merged because the window is high or projected to fill. Only a call that fails on the limit
  changes anything: that seat runs on Claude (the same role, `cl` / `cls`) until the reset, with one line in Now and
  one note to the user. An audit never moves: it judges Claude's code, so it waits for the reset (Now names it; the
  result is "not final" until then). Codex never runs code or experiments.
- Claude calls start with `--setting-sources user`: they never load the project's CLAUDE.md or its hook, so everything
  they need (directives in their scope, site notes, GPUs) goes into their brief.

## Records

| File | Who writes, when | Size |
|---|---|---|
| `CHARTER.md` | the user; section 1 is the one current version of the research directions (main goal / areas / how work is chosen / rules): the PI folds each new direction in at once, rewriting only the affected clauses (not appending), each citing its governing ids (`G-n, replaces G-m`), with a line in process/CHANGELOG.md (date, old ids, new ids, the change) | |
| `process/goal_card.md` | PI: one short section per goal, what every plan must hold (templates/goal_card.md; "Joint plan") | 2,000 characters a goal |
| `process/goal_sources.md` | PI: the user's research directions verbatim, dated, with ids (templates/goal_sources.md); never edited (a log). A PI inference is never written as a user requirement without the user's confirmation | |
| `CLAUDE.md` | built from `templates/CLAUDE.md` (kit sections + `project:` fields); rebuilt at every kit update; no size cap, kept tidy (user 12-18): each rule once, in its section, merged with its neighbours, nothing stale | |
| `RESEARCH.md` | PI, rewritten after every decision (templates/RESEARCH.md): **Now** (the seven required lines, then GPUs, etas, the armed wait) / Standing / Queue (reconciled with finished work and directives) / Recent (last 10); rewritten in place, never appended | no cap: Now and Queue fit the Resume (`TIDY:`) |
| `process/findings.md` | PI, when `FINDINGS DIGEST due` wakes it ("Findings digest"): newest first, `## <date time>` per digest | |
| `process/disputes.md` | PI: each user remark that doubts a rule, constraint or reading the work applies (a question too), `status: open` until the user's words settle it (templates/CLAUDE.md "Record before acting"); plans, referees, selections and consults get it and decide nothing on a disputed line; tried.md lists the open ones | |
| `process/directives.md` | PI, **before** acting on any user instruction about how to work (process, reporting, resources, call rules; research content goes to CHARTER.md): "Directives" below | no cap: Active fits the Resume (`TIDY:` -> `dtidy`) |
| `process/sites.md` | PI: one block per machine / container the project runs on (root, Claude binary, compute and our GPUs, assets, template clone, site notes, probe, container create line; templates/sites.md); the hook prints this machine's block | |
| `process/keep.jsonl` | PI: files a later step needs (`{"path", "for", "until", "added"}`; `"released": "<date, why>"` when done); `unused.py` refuses their deletion | |
| `process/memory.md` | PI: the project's memory (lessons, user preferences on how to work, pointers), one line each; travels with git and is printed in every Resume; Claude's own auto-memory is never used for the project (it stays on one machine and folder). A lesson that changes how a recurring step is done also goes into that step's rule (a directive, or `issue.py report` for a kit rule), and its line points there; merged or obsolete lines move verbatim under `## Archive` | no cap: the list above `## Archive` fits the Resume (`TIDY:` -> `mtidy`) |
| `process/methods.md` | PI, at every close that supports a claim: the method it enables or why none (step 8) | |
| `process/milestones.md` | optional, user-set: milestones and blockers ("Project track") | |
| `process/site_notes.md` | PI: site rules every brief carries (servers, GPUs, containers, asset folder, cleanup), one `## <site>` section per site | |
| `process/CHANGELOG.md` | PI: every change of a project rule or of the kit version (date, what, why, superseded directive) | |
| `decisions.jsonl` | PI: questions for the user and deferred decisions (templates/decisions.example.jsonl); rows are updated by id, closed rows stay; an overreaching row gets `superseded_by` | |
| `process/theses.md` | PI: the 1-4 directions every adopted claim must move (templates/theses.md) | |
| `process/plans/<id>/`, `<id>.pi.md` | `plan.py`: Codex's blind plan, the referee's, `plan.md` = the agreed one; `<id>.pi.md` = the PI's, outside the packet | |
| `process/ideas/<id>/` | `idea.py`, `idea_cycle.sh`: one idea cycle, from the evidence to the trial text; the PI writes nothing there | |
| `process/observations.md` | PI, at every close: our measured results that no claim explains yet; the only project results scouts read (templates/observations.md) | |
| `scouts/<batch>/` | the two scouts' lists, `areas.md`, `leads.md`, `candidates.md` + `keys.md`, the gates' `gate_codex.md` / `gate_claude.md`, the PI's `dispositions.md` | |
| `experiments/index.md`, `HISTORY.md` | generated by `python scripts/history.py` (after each decision) | generated |
| `experiments/E/prereg.md`, `prereg.lock` | the author (step 2), saved by the PI; lock = `sha256sum prereg.md` after the review; earlier revisions as `prereg.rN.md` | |
| `experiments/E/review_N.md`, `fixcheck_N.md`, `audit_N.md` | reviews and fix checks: the model that did not author the prereg; audits: Codex | |
| `experiments/E/calls/` | every brief (`exec_N.PROMPT.md`), packet and raw JSON receipt of the calls for E | |
| `experiments/E/report.md` | the executor, from its first minute | 1 page |
| `experiments/E/jobs.jsonl` | launch line by whoever submits (executor or PI) before each launch, end line by the job itself; the PI fills only lines still `running` | |
| `process/calls_running.txt` | `pid@host name output` per background call (`track` / `ex`); the wake that reports a call's end moves its line to process/calls_ended.txt; machine state, not in git | |
| `process/site_status.<site>.sh` | optional probe of remote runs and our GPU lanes for watch.py, per site (`process/site_status.sh` when one probe serves every site; templates/site_status.example.sh) | |
| `process/site_cleanup.sh` | deletes our temporary files, caches and closed experiments' remote copies (one per site: `site_cleanup.<site>.sh`); hourly.py runs it every hour (templates/site_cleanup.example.sh) | |
| `experiments/E/results/` | the executor (`smoke/`, per_unit.jsonl, metrics.json, logs); `code/finalize.sh` aggregates | |
| `experiments/E/verdict.json` | `scripts/score.py` | |
| `knowledge/` | PI: claims, graveyard, outcomes, literature (templates/knowledge/SCHEMA.md) | |
| `archive/engine/` | engine-era pages, kept as is, read on demand | |

### Directives
`process/directives.md` holds the user's instructions on how to work and the options the user rejected, nothing else.

| The user | Entry |
|---|---|
| gives an instruction | id, date, scope, the words verbatim; your reading on a separate `PI reading:` line (a reading narrower than the words waits for the user's confirmation, as a decisions row) |
| rejects an option in their own words ("stop proposing X", "not X") | scope `all`: `rejected: <option> (the user's words; why)`; check proposals against it; the option comes back only with what is new since, said in the proposal |
| asks a question ("should we X?", "isn't Y better?", "why ...?") | none: what the answer would change decides the route. Facts only (what was measured, what it shows): answer from the records. An answer that would set a direction, a cause, a criterion, a design or a plan: answer the facts now and start both plans the same turn ("Joint plan", the question passed verbatim; a cause or judgement that changes no next step: "Consult on a question" below); the recommendation comes when both are in, never from the PI alone. A new measurement only when the user asks for one to run, or the answer needs a fact no record holds (say which probe would give it). A preference ("if possible", "prefer") stays a preference in the reading, never a prohibition; the PI's own choices go to decisions.jsonl |
| repeats a direction or asks why a setting was fixed | A repeated direction is a miss: a decisions row (what was done instead, why it slipped), every open design, brief and Queue line checked against it, Now says which one now answers it (vary the setting, add the arm) or why none can yet; a lesson in process/memory.md |

- **Consult on a question** (the answer changes no next step; otherwise "Joint plan" with the question). `C=process/consults/<MMDD-HHMM>`: `$C/question.md` = the user's words verbatim and the
  facts the answer rests on (files, numbers with scope, the decision it serves); CHARTER.md, `directives.py all`,
  the named result files; `cp prompts/consult.md $C/PROMPT.md`; `cxm "$PWD/$C" "$PWD/$C/answer.md"
  "$PWD/$C/answer.jsonl" & track "consult/<id>" "$PWD/$C/answer.md"` (sol medium). A follow-up question of the same
  thread resumes it (`cxmr`, the new question as `new_<n>/PROMPT.md`), so a cluster of questions costs one thread.
  Before reading answer.md write your own position in `$C/pi.md`. The reply that turn gives the facts
  and that both answers are coming, no position of yours; the next reply shows the two side by side and what is decided. A gap,
  topic, method or model request takes its row of the table in "Step 1: Theses and user directions" instead; a request to run something
  is carried out.
- **Replies** separate four things: measured facts; the PI's proposal; Codex's; what is decided. While Codex's is
  pending, the reply holds facts only. A plan is "decided" only once agreed ("Joint plan") or by a user instruction. Each conclusion drawn from a result
  stands with what was measured (regime, size, what was not run) and the strongest recorded limit or contrary result
  (the reading's `does_not_show`, earlier probes); what was not tested stays out of the conclusion, and a method is
  named as ours or existing.
- **Goal status first** (12-18: a PI reported ten closed candidates as progress and led with a gain from another
  component; the user had to ask whether anything beat the reference). Every progress or status report (replies,
  Status summary, Findings digest) opens with one line per goal it covers: the charter criterion, met / not met /
  unresolved by the evidence of record, the best result so far against the reference, and the cycles completed (a
  design derived from theory, tested against the strongest baseline with a frozen prediction, the result fed back to
  the derivation: count and the last one). A result is credited only
  to what produced it (the component, with its scope and evidence status); a gain elsewhere counts toward a goal only
  as far as its criterion allows, and recorded decisions on what counts are followed. Closed candidates are reported
  as what they ruled out, never as progress toward the goal.
- **One current set.** Every original entry is kept verbatim, Active or Retired. A later instruction replaces only the
  clauses it explicitly changes: rewrite the old entry's current reading, citing both ids; only a fully replaced entry
  moves to Retired (`superseded by D-n`). Precedence ambiguous -> a decisions row; meanwhile compatible work goes on,
  assuming no new permission and dropping no restriction. Retire a clause as `kit <commit>` only when that commit
  covers its full scope for every affected role.
- **Tidy, no cap** (user 12-18: records have no size limit; what every start reads must be whole and tidy). The one
  limit is the Resume: its output stays under 9,000 characters (a longer hook output reaches the model as a 2 KB
  preview), and it prints `TIDY: <part>` for a part it cannot show whole; `--lanes` repeats those lines. Never drop a
  requirement to fit: merge overlapping entries into one new Active entry (`merged D-a, D-b`, every obligation kept
  with its own scope); the originals move to Retired verbatim (`merged into D-n`); `dtidy` does this. When the
  Resume prints `DIRECTIVES INCOMPLETE`, read the named entries in the file before any decision, dispatch or launch.
- **Every role gets its directives whole**: `python3 scripts/directives.py <scope>` (PI, exec, audit, scout, gate;
  `all` entries always included; `every` prints every Active entry) into the executor brief and the scout, gate and
  audit packets; reviewer, fix-check, launch-check, reader and Codex author packets get `directives.py all >
  <packet>/directives.md` when the file has entries.

### General statements
In decisions, the findings digest, claims, Now and replies, a sentence saying what something does or
does not change, suffices for, or is optimal for, beyond the runs that measured it, cites a reviewed derivation
(`drv-n`) or carries its scope (`scope: <models, settings, n units or builds, criterion>`); unproved, it is written as
"measured on ... only". A row that overreached gets `superseded_by` (a decisions field) and its sentence is never
reused as a premise. The full `hourly.py` prints unscoped ones (`UNSCOPED GENERAL`): rewrite each when you see it; the template's daily check samples them.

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
   startup and after every compaction; it stays silent in `claude -p` calls and packet folders. The project's own
   hooks/session-start.sh also runs `install_hook.py --machine` from the template clone (sites.md `Template clone`)
   at every start, so a new machine or container gets the hook, the launch guard, the effort cap and the wake
   without this step (kit.json `"machine": false` turns it off; the machine then needs this step by hand).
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
| `cxm` / `cxmr` | Codex sol medium (scouts, design co-proposals, next-step readings, prereg author, reviews, other audits, scout repairs) |
| `cxl` / `cxlr` | Codex sol low, no search (fix and launch checks, the next plan inside a set direction) |
| `cxs` | Codex sol low with live search (literature and frontier readers) |
| `cl` / `clr` | Claude Opus read-only (scouts, gates): `cl <packet> <out.md> <receipt.json>` |
| `cls` / `clsr` | Claude Sonnet read-only (reviews of a Codex author, scout repairs, frontier reader) |
| `plan` / `plan_referee` | Codex's blind plan for a goal (the script picks the model) / astra deciding between two different plans ("Joint plan") |
| `ex` | the executor launcher (step 5): registers itself for the wait |
| `dtidy` / `mtidy` | tidy process/directives.md / process/memory.md in the background on Sonnet; replace it only when `directives.py --check` / `--check-memory` passes |
| `cresult` | reads a Claude JSON receipt or executor stream; exit 1 = an error or an empty answer |
| `track` | registers a background call for the wait: `cx ... & track "<E or batch>/<role>" <out.md>`; `trackd` the same for a deferred call ("The wait"); after `spawn`: `pid=$(spawn ...); track <name> <out> "$pid"` |
| `spawn` | starts a command in its own session (survives the PI's Bash call) |
| `bg` | `bg <E|pi> <name> <hours> <cmd...>`: the only way to start a background helper |

- **Either model** can take any read-only role (scout, gate, review, audit, cross-review) through these helpers,
  within the role table and the next rule.
- **Who judges**: the model that did not write the thing judged (executors are Claude, so audits go to Codex; a prereg
  goes to the model that did not author it; a cross-review goes to the other model); where the author is hidden or
  both wrote (scout lists), both judge.
- **Cross-review** (the other model's read of a scout list, a design or an analysis): a packet with the answer as
  `other.md` and the records it relies on (the reviewer also searches the project's records itself: `root.txt`, `index.md`, added by the helper), `cp prompts/cross_review.md <packet>/PROMPT.md`, `cx` or `cl` (the model
  that did not write it); same disposition rule as a review.
- **A finished call**: Claude -> `cresult receipt.json out.md`; Codex -> the `--output-last-message` .md (missing or
  empty = failed). A failed call did not deliver: record it and decide whether to retry (a new numbered attempt).
  Read only the produced .md (the wake already prints its end).
- **Background helpers** that are not a call or a run (watch loops, queue drivers, pollers, syncs) start only with
  `bg` (registered in process/helpers.txt, ended by `timeout` after <hours>). watch.py ends a helper when its
  experiment closes (an outcomes row, no live call naming it and no live run of it; a local run lives while any
  process of its process group or session does) and wakes on an unregistered process of the project older than 2 h
  (end it, or restart it with `bg`). Nobody leaves a loop running that no record owns.
- **Detached jobs** (a run, a chain of stages) start with `spawn <log> <log> <cmd...>` (or `bg`), in their own
  session; never `nohup ... &` or a bare `&`: such a job stays in the Bash call's process group, and Claude Code
  kills that group when the call is stopped, runs past its timeout into the background and ends, or the session
  ends; the job vanishes with an empty log. The launch guard refuses `nohup` and a trailing `&` in a project folder
  (a `&` with a `wait` in the same command, or after `setsid`, passes).
- **ssh reuse.** Remote checks (GPU state, job alive, log tail) reuse one ssh connection per server: the hook adds
  ControlMaster / ControlPersist to ~/.ssh/config and every ~/.ssh/*.conf with hosts (configs passed with `ssh -F`); a
  config kept elsewhere needs the same block (templates/site_status.example.sh shows the options inline).
- **Cache.** `FORCE_PROMPT_CACHING_5M=1` for read-only calls only (one-shot); executors keep the default 1-hour
  cache (they wait on jobs between turns).

## The loop

### The wait (watch.py)
- In the interactive session exactly one background wait is armed at any time, none longer than **30 minutes**:
  `python3 scripts/watch.py`, started with the Monitor tool (timeout_ms 1800000; the wait
  stops at 29 min, before the Monitor does). Its one event is the wake text itself, so no call is spent reading an output
  file; Bash run_in_background also works but costs that call. Never `nohup` or `&`: a detached watch wakes nobody,
  and watch.py refuses it. Write in RESEARCH.md Now what the armed wait is.
- It reads the records (calls in `process/calls_running.txt`, open runs in jobs.jsonl, this site's probe of remote
  servers and our GPU lanes) and wakes you when:
  - a call ends (a deferred one only on a stop marker in its answer or after 60 min: below); a run ends or leaves the
    queue without an end line;
  - a call's streamed output (`ex`, `cx` logs; never a json receipt) or a run's log stops changing (stalled: 20 / 30
    min; runs of an experiment whose executor is alive are left to it; a run whose launch line names `after` run ids
    is not stalled while one of them runs; three or more quiet runs of one experiment wake as one line);
  - a lane of ours stays idle (10 min), or an executor releases lanes while it still runs (`release` line);
  - the wait time ends ("wait ended, no event": the GPU checker and a re-arm, no text);
  - the hourly script check (cron: scripts/wake.py -> `hourly.py --maint`, the only scheduled check, whether a wait runs or not: the kit update, the site cleanup, commit / push of the records, GPU probe,
    overdue results, follow-ups, blocked calls, plans due, tidy, owed reviews, kit to-do, inbox, storage) finds a line not shown in the last 12 h.
  An executor that ended `status: launched` while its runs are open wakes nobody: its runs do, and its line comes with the
  next wake. No Monitor or loop of your own that reports progress; one of your own only for an event watch.py cannot see,
  and it prints only that event or its failure.
  Events close together wake once (2 min after the first; longer while only calls ended or a sibling call still
  runs: watch.py header, kit.json `"watch"`). Under the WAKE lines it prints each ended call's answer end, its
  experiment's Decision table / Probes needed lines, a failed or stalled run's log end, the lanes now and Now, cut to
  ~2800 characters; the full text is in process/last_wake.txt, read only when the event says cut or a fact is missing.
- **Deferred calls** (`trackd`, a PI wake costs far more than the call it reports): a call your next step does not
  wait on: a literature reader, a proof review or derivation author while other work runs, a note or
  review whose answer is needed only at a later decision. Its end wakes nobody: it comes with the next wake (any
  event or the wait's end) and leaves calls_running.txt then; it wakes on its own when its answer carries a stop
  marker (STOP, KILL, INVALID, REJECT, conflict, violated) or after `defer_max_min` (60). Use `track` (wakes at
  once) for what the next step waits on: a Result reading of an ended probe, a plan, the second gate of a
  pair, a fix check, an audit. process/wake_log.jsonl counts the wakes by class.
- Ended calls alone are gathered for up to 10 min, a plan's or referee's end for 2 (nothing starts without it); a call that
  ended while you were still in your turn starts that gathering (it shares the next wake). Any other end,
  stall or away notice that already holds when the wait starts wakes at once: handle it, or pass `--ok "<text>"` (a piece
  of the printed line, never a blanket word such as `idle`) once its reason is in Now. An explained idle or stall stays
  `--ok` until the dependency Now names for it changes.
- **Backstops.** There is no scheduled PI check (user 12-20); a session that still has the old 3-hour kit job deletes it
  (templates/CLAUDE.md "Regular check and kit update"). Outside the session, cron runs scripts/wake.py every 15 min (where cron does not work, as in most
  containers, one `wake.py loop` per machine started by session-start.sh does the same): a project with no live watch
  whose session sat idle 45 min gets one PI turn (`claude -p --continue`). That turn runs the full `hourly.py`, acts on it and ends
  without arming a wait (it cannot hold one; the rules below on arming apply to interactive turns), and the next
  interactive turn arms one.

### On every wake
1. **Two model calls for an ordinary wake** (each call re-reads the whole context): (a) read the Monitor event,
   decide, and send in one message, as parallel tool calls, the starts, whatever the wake left open (a report's verdict
   lines, a probe file), the re-arm, and one `python3 scripts/wrap.py` with all the records: Now lines by label, decision
   rows; it commits, pushes and prints the `--lanes` lines that want an act (no separate edit, commit or `--lanes` call; a file this message also writes is written in the same Bash call before it); (b) act on what those showed, or end. More calls
   only for what (a) showed is missing. A wake whose conditions Now already explains (`--ok`), with nothing else
   changed and no ready step, is one short turn: GPU checker, re-arm, end. The full Resume is for a start, a compaction
   or missing state.
   **A question to the user is not a wait** (12-18: a PI idled 5 h, 10 wakes and 5 checks, on one open question). In
   the turn that asks it and on every wake or check while it is open, Now names the one step that needs the answer;
   the highest-priority ready step the user already authorized (Queue, directives, a scope the user set) starts in
   that turn, or continues. Checking, summaries and re-arms do not change a Queue item's last-progress time.
2. **GPU checker**: `python3 scripts/watch.py --lanes` once per wake, with the re-arm (until then the wake's "lanes
   now" line serves; without it, run it first); its idle / busy line goes in Now, idle lanes first. `NO GPU PROBE`
   (GPUs and no probe) -> write process/site_status.<site>.sh before anything else; "no idle lane" is never assumed
   without this output.
3. **Handle in this wake**, never at a later check, what the wake is about when it is a failure, a stall, a freed lane
   or a completion other work waits on:
   - a call that ended -> its answer end is in the wake (the whole answer: "A finished call"), act on its status; a
     call with nothing waiting on it (one gate of a round still running, a reader whose merge needs the other) -> one
     line in Now; it is read with its round, at the latest at the next wake (the wake already moved its line
     to process/calls_ended.txt, so it does not wake again);
   - a stalled call or run -> confirm with one look at its last output lines, end it by its exact pid / job id, record
     it, and start the fix round or the retry with what it was doing;
   - a run gone without an end line -> `python3 scripts/watch.py --reconcile`;
   - an idle lane -> the idle order (below);
   - a result whose next step is not fixed in an earlier brief -> its Result reading starts now; starting a required
     Codex call (reading, co-proposal, plan) is handling the event in this wake, and the two-call target
     never waives one. The step that depends on it waits for its answer (Codex returns in minutes; `ex` refuses a
     later probe without a basis); the ready buffer and independent work fill the lanes meanwhile.
   - a RESEARCH.md Queue item (open user request or deliverable) with no progress for 6 h -> its next step now, before
     new work (a derivation, a design, a decision row naming its blocker); its line gets the new time.
4. Act (below), update the records, re-arm the wait, end the turn. **Never end a wake unarmed**: with any gate, call,
   run or freed lane pending, the wake ends only after a `watch.py --until` wait runs as a Monitor and Now
   names the next event and what follows it.

### Regular check (no fixed time: the hourly script check's lines; user 12-20)
There is no scheduled PI check. Cron runs `hourly.py --maint` every hour (scripts/wake.py) and the wait wakes you only on a line of it that needs an act; act
on each line by the rules below, in this order, with the maintenance commands (history.py, commit / push) batched in one call. The full
block, `python3 scripts/hourly.py` (every fact: `watch.py --lanes` with CHECKERS, results and follow-ups; slots; issues; spend; storage; the
last dtidy; RESEARCH.md Now and Queue), runs only when the user asks for the state, in a wake.py recovery turn, or after `CHECK PART FAILED`;
a part shown `UNKNOWN` is checked by hand, never taken as fine.
- **Watch and lanes**: when `--lanes` printed `UNARMED`, the first act is to start `python3 scripts/watch.py` with the Monitor tool; then
  the GPU checker in the check line, the ready buffer and the idle order ("GPU lanes" below).
- **Requests and follow-ups**:
  - each open user request or deliverable in RESEARCH.md Queue: its completion condition, last substantive progress
    and time, the locked decisive test or the one blocker. One with no progress for 6 h, repeated by the user or at
    the round cap gets its next permitted action on the wake that shows it (an ordinary wake reads Now and Queue too), before any discretionary batch; user pauses and
    external waits are recorded as such;
  - every `FOLLOW-UP` line `--lanes` prints (it names the case) is acted on by the step-1 rules: re-gate, apply,
    assign the check, or record why it stops (a re-gate that will not run: `- Re-gate not run: <reason>` in
    dispositions.md, which clears the follow-up);
  - every `RESULT` line (an experiment's eta, `OVERDUE` or a missing eta: "Jobs" below);
  - the `Codex in the choices` block (since the rules held, at most 24 h): `PI ALONE` probe briefs, decisions.jsonl
    rows with no `codex` source, results with no reading, starts with no plan step, or a plan due or waiting
    -> the missing reading or plan starts on that wake (`PI ALONE` lines wake you), and a status summary says how many choices were made
    alone and why.
- **Tidy**: each `TIDY:` line of `--lanes`: RESEARCH.md Now / Queue -> rewrite in place (reconcile with finished
  work, drop what is done); directives -> `dtidy`; memory -> `mtidy` (background Sonnet calls; the file is replaced
  only when `directives.py --check` / `--check-memory` finds every original line, verbatim, and the active part fits
  the Resume). Next wake: read `process/tidy/<directives | memory>/check.txt` and the new active part, fix a wrong merge by hand; a failed
  tidy is not retried on the same input (the kit refuses it): merge by hand. Stale state is also tidied when the
  edit that made it stale is written, without waiting for a `TIDY:` line.
- **Jobs and processes**: ended runs get their end lines ("Jobs" below); `python3 scripts/slots.py status` in the
  check line; every `stray` line handled (ended, or restarted with `bg`); helpers.txt holds only helpers whose purpose
  is still open.
- **Storage**: hourly.py runs this site's cleanup script (process/site_cleanup.<site>.sh, else site_cleanup.sh) and
  prints what it freed (into the check line). Every delete in it goes through `scripts/unused.py` (nothing open,
  running, named by an open run or live call, or changed in the last 30 min; `--ssh` on a server); a script without
  it is `NOT RUN`, and `NO CLEANUP SCRIPT` -> write one now (templates/site_cleanup.example.sh). A temporary file of
  ours the script missed is deleted now and its place added to the script. A disk or quota over 90% is handled before
  anything else starts.
- **Kit and spend**: an `INBOX` line -> handle that issue; a kit rule that slowed the work -> `issue.py report` when it happens ("Problems with
  the kit itself"); a `KIT TO DO` line is done on that wake ("Keeping up with the kit"). `python scripts/history.py` (after a decision) also
  appends the last 24 h of model spend to process/spend.jsonl; the template's daily check reads it, so it is not reported to the user.
- **Commit and push** the records (`git add -A; git diff --cached --quiet || git commit -qm "records <time>"; git
  push -q`, which also pushes an earlier commit whose push failed); also right after a decision or a user instruction
  you would not want to lose with the session.
- **Findings digest**, when `--lanes` prints `FINDINGS DIGEST due` (none in the last 4 h): newest first at the top of
  process/findings.md under `## <date time>`. For a reader outside the project who knows
  the field: the goal status lines ("Goal status first"), then two or three sentences on what is still missing; then per finding
  one short paragraph: the question in plain words, what was compared (each method or setting named by what it does;
  ids only in a trailing bracket), the result with numbers, units and what the uncertainty means ("+3 points, within
  noise"), what it changes for the project, how sure (audited, single run, unaudited). Findings: scored verdicts and
  their `finding` lines, First test results, gate adoptions and retirements, audit corrections, a failed premise;
  `none` when nothing new. Facts only from report.md, verdict.json, probe files and their readings, audits and
  dispositions; runs and calls without a result are not findings.
- **Status summary**, only when the user asks for the state (in the user's language, at most 12 lines; a new digest is one line there, pointing to its file): the goal status lines ("Goal status
  first"); then one line per thing in progress (runs,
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
  - ssh / local: the log's or `end_file`'s EXIT stamp (never `kill -0`: true for a zombie).
- `python3 scripts/watch.py --reconcile` does this for every ended Slurm / local run (and any run whose local log has
  its EXIT stamp) and prints what it wrote. An ssh run's launch line names `end_file` (the absolute path on the
  server of the file with its START / EXIT stamps); watch.py reads it each minute (here when the path exists, else
  through this site's `Ssh <host>:` line in process/sites.md, default `ssh <host>`) and its end wakes like any other.
- By hand otherwise: append the end line with `"by": "PI check"` and the evidence (`"from": "sacct"` / `"log"`);
  nothing anywhere -> `"status": "unknown"`. An unknown run stays on the hook's list until you confirm the job /
  process is gone (then an end line `"status": "abandoned"`).
- **GPU-hours** come from `python3 scripts/budget.py <E> [--plan H --cap H]`, never by hand, in reports too: allocated hours of every attempt, gpus × (end - start) / 3600. It
  lists the runs it cannot count (no start, end or GPU count): reconcile those first.
- **Result eta.** Every run carries an `eta` (the local time its result is expected) in its launch line, revised by
  `eta` events with a reason; an experiment-level `{"exp": ..., "event": "eta", ...}` line covers the steps after the
  runs (finalize, score). `--lanes` prints one `RESULT` line per experiment with open runs; each is handled in that
  check (the minimum log lines to see where it is, then an end line or a new eta with the reason). Now's Running line
  carries the same etas.
- **Pausing** (the user stops GPU work, or a lane is taken back): first copy the partial results of each stopped run
  home, then its end line with `"paused": true`; report.md keeps `status: running` (or `blocked` with the reason) and
  Now says what resumes it. A paused experiment is open: cleanup never touches its copies or results.

### GPU lanes: ready buffer, where GPU work runs, the idle order
**Mode** (CHARTER section 4 `- Idle lanes:`): `fill` (default) keeps a ready buffer and fills idle lanes by the idle
order below. `report` (a project whose components are mostly `deliverable: math`) keeps idle lanes as a Now line:
watch.py does not wake on them, and nothing starts because a lane is idle; its experiments follow the rest of this
section. `report` changes only what free capacity triggers: authorized work (designs, analyses, derivations, Codex
calls, reviews) goes on, and tests start when their own requirements are met.

**Ready buffer.** Keep GPU work ready ahead, about one item per lane of ours (dedicated lanes plus shared slots), so
a lane that frees takes work at once instead of waiting hours for scout -> gate -> brief -> code:
- gated First tests and qualified PARK checks (step 1) whose code is written and smoked by an executor call ahead of
  time: the call ends `status: prepared` with the launch command in its `pN.md` and starts nothing (its brief says
  "prepare only; no launch"); these need no review or lock, so they are the main stock. When a lane is free as you write the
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

**Eligibility.** The goal is **questions in flight, not GPUs in use**: many important questions moving through
scouts -> value gate -> prereg -> review -> first test at once. Under `fill` an idle lane is a signal that this
pipeline is thin, never an accepted state: answer it by moving more questions forward (scouts, gates, prepare-only
probes). A run starts because a gated question is ready, never because a lane is free.
- "Keep the GPUs busy" (from the user or this rule) means the same: more important questions to first tests; never
  runs picked because they fit the lane (sweeps,
  extra settings, re-measurements, more seeds or units of a test that ran, tooling or measurement fixes with no claim
  behind them, tests the gate would rate incremental). Only gated work runs (never a candidate the gate did not
  pass), apart from the user exceptions (an explicit bounded user assignment; a user-approved milestone's acceptance
  test or the blocker of an unlocked milestone, "Project track").
- Before assigning any lane (a probe or an already-locked run too), check existing results and record in Now: the
  experiment, the claim or thesis it moves (none -> not started), its priority letter below, the current goal source
  and deliverable component (CHARTER 1.1), the nearest tested parent, what remains unknown, and the different actions
  its outcomes would cause. A lock establishes readiness only, not priority.
- Discretionary starts follow the goal's plan ("Joint plan") and "Portfolio".
- An idle lane is never a reason to measure: a line whose next decision needs an analysis note or a derivation waits
  for it, and the lane takes other eligible work.

**The idle order:**
- (a) An explicit current user assignment, or a necessary next step of a user-approved unlocked milestone ("Project
  track").
- (b) The cheapest informative **first test of a new important question or mechanism** that passed the value gate
  (prefer distinct questions before giving one several lanes), qualified PARK checks and First tests included (step
  1).
- (c) If first tests do not fill the lanes: a scout batch in this wake ("When to run a batch"), aimed at an open
  deliverable component or a field-level question it depends on, several candidates per idle lane, in parallel with
  preparing ready experiments. While a lane stays idle the next batch starts on other areas or another source; when a
  search dries up, rotate to another authorized open question. While the gate runs, the PI works on what does not wait
  on it (designs, review answers, analyses, the next candidates).
- (d) A comparison or continuation only when it resolves a specific outstanding acceptance decision of a component or
  clears the continuation rule; never the last free lane for a long comparison while a first test is being prepared.

A lane that still cannot be filled: Now records per lane the blocker, the active search or design work, what (d)
produced and the next wake. "Blocked on: no gated candidate" is not a state to wait in, and waiting for a user answer
never idles the lanes: only the work that answer decides waits.

### Portfolio
**The cycle is the unit of work**: theory (derivation or model) -> the method it proposes -> its test against the strongest
baseline with a frozen prediction -> revised theory. Each goal's plan ("Joint plan") holds the theory, method, baseline and
prediction, and every step says which link it advances. Per active goal, Now keeps one `Plan` line: the plan id and
current step, the last result, what it meant for the theory, and the caps and GPU-h spent. A rule outcome (PARK, a review
limit, a follow-up limit) sends the work back to the cycle's missing link, not to a new object.
**No contribution, not our method.** A plan's `method` says `new: <what it decides
differently> vs <the closest existing method>` with its source file, or `none`. When a derivation, review or reading
shows that the method equals or reduces to an existing one, the method becomes `none` in that turn, the existing one
stays a baseline under its own name, and the cycle goes back to theory; better tuning or a correct implementation of
an existing method is not a contribution. When the charter names that method or its difference as the project's own,
the charter line is false: say so to the user in that turn with the record and a replacement line (`Reply owed` until
answered; the charter changes only with the user's word), and nothing new rests on the old line meanwhile. Every
contest brief (a `Contrast:` line) carries `Contribution: new — <...> vs <...>; source: <the proof review, gate or
consult file that found it distinct> | existing — <name> | none — <why it is measured>`; `existing` / `none` is a
baseline measurement: it completes no cycle and is never credited as ours; it runs on a `test` step only of an agreed plan
(`ex` checks).
At every close and before choosing areas:
- List in Now the topic of each of the last six first tests, and per active charter goal its last first test and the
  last decision it changed.
- **Goal strategy review.** A pursued candidate for a charter goal (adopted, or taken to a design, derivation or
  first test; its retries and revisions are one candidate) that closes without meeting the goal's criterion adds one
  to that goal's count on its `Goal status` line in Now (the count since the goal's last strategy review). On the third, with the goal still
  unmet, make a new plan in that turn ("Joint plan"), before more discretionary work on the goal: change approach,
  continue for a named evidence-backed reason, or reframe the goal with the user; the count restarts when it is
  agreed. Independent work and committed decisive steps go on meanwhile. Three closures are a strategy decision, never a stop by themselves or a lower criterion.
- **Search stop** (261220-0813, 261220-1312). After a scout batch, a gated design of a plan step (any `scouts/` folder with dispositions.md) or an idea cycle of a goal that passed nothing, `plan.py check` refuses the next scout
  batch or idea cycle of that goal until a fact came since and the new search names it: `Changed since <that search>: <a result, reading,
  derivation or the user's words newer than it>: <the premise it changes>` in its areas.md (an idea cycle: `idea <plan> <S> "<that line>"`);
  meanwhile a plan may open with a probe, derivation or note that separates the explanations (goal.md `Search stop:`), or ask the user.
- **Headroom first** (261220-0819): every plan says `headroom:` (a scoped bound on what any method could gain, or `unknown`, and the
  smallest effect its test resolves); unknown -> one bounded diagnostic may come first; a bound under the detectable effect changes precision,
  scope, or stops.
- **Theory stop.** Three derivations in a row of one goal that end without a design (`known`, `blocked`, `invalid`, or valid
  with `design: none`) stop new derivations and scouts on that goal: `plan.py show` prints `THEORY STOP`, and a plan made then
  starts with a comparison that reaches the goal's final score (the `idea` step where the project runs idea cycles, with the missing strongest baselines as arms or beside it; else those
  baselines, then the nearest distinct design) and puts a needed change of scope to the user. Where the user asked for the goal's theory or model now or
  first, the stop changes the route instead (user 12-20): `method_step: theory first: user "<words>"; route: <another account> instead of <what the last three assumed, by id>; forecast: <what differs>`,
  one derivation a plan, the comparisons beside it. The count restarts with that comparison's result or a plan
  the user chose. Every derivations.jsonl row has its `design`.
- Before a fourth discretionary start on one topic within six, the next start goes to a qualified first test of the
  longest-waiting goal (the user's parallel goals first); if none qualifies, the next batch is scoped to that goal and
  Now records its blocker.
- Follow-ups count by hypothesis, not by step: what one hypothesis's own cycle needs (the measurement it lacks, its
  implementation, a revision of its theory, its deciding test) is one hypothesis, within its plan's
  caps; spending past them is a follow-up. After two follow-ups on one object (a new hypothesis on the same
  object; design turns at the gate count too), the next discretionary GPU start goes to
  another topic. The question is not dropped: a candidate the gate rates strong or moderate goes on by the step-1
  First test, repair and PARK rules and takes the next start after the outside test. The limit stops re-explaining
  one weak pattern, never a strong question with a fixable design.
- A registered decisive step, a validity repair or a run the user asked for is finished first, with its basis quoted.
- Never a quota of GPU-hours, never seeds, model swaps or renamed arms as "another topic", never a lower bar for the
  outside test.

### Joint plan
What the project does next on a goal is one plan that the PI and Codex each write blind; nothing starts outside it
(user 12-19). Neither side's plan runs on that side's word alone.
- **The method comes first** (user 12-20: five plans in a row held the idea step last, and each was replaced before it). A goal whose `method` is `none` starts with the step
  that makes one: S1 is the `idea` step (no idea cycle in the project: the `scout`, or the first test of a design in hand), the strongest existing method is an arm of its
  trial, and the measurements that do not wait for it run beside it as S2..S4 once it has started (`plan.py check`). A goal with a method of ours starts with the smallest run that gives that method the goal's final
  score. The step survives a change of plan: a new plan starts with it again until it ran. Three ways out, on the plan's `method_step:` line: `not needed: user "<words>"` (the
  user wants no method of ours), or `stopped: <what showed that the deficit is not there or cannot be won>, <file>` together with the question to the user where to go next;
  or `theory first: user "<words>"` (the user asked for this goal's theory or model now or first): S1 is that derivation, the strongest method's missing comparisons run beside it.
  After two idea cycles on one deficit without a winner the next one takes another deficit. plan.py refuses other plans; a plan the user chose passes.
- **A model owed stays in the plan** (261220-1341). When the goal's deliverable is a model of ours (a `deliverable: math` component, a cost
  model the user asked for) and none exists yet, both plans name the step that makes or discriminates it, start there unless a named
  prerequisite blocks it (`theory first: user "<words>"` is the route for a derivation as S1, idea cycles or not), and trace every branch,
  `replan` and `stop` too, to model progress, the blocker, or the evidence that ends that route; a replan carries the owed model forward.
  Side studies (codecs, selectors, causal probes) go beside it, never in its place. The referee checks this; no script can.
- **The ceiling before the work.** Before a phenomenon, an error source or a mechanism gets a measurement, a derivation or a note, the step says what the goal's final score would
  gain at most if it were corrected perfectly (`ceiling:`): from a result on record, or measured first by an oracle or restore arm. Under the margin that counts: the line is
  closed, however real the effect. A ceiling is an upper bound with its uncertainty, not a guess of the gain; one that cannot be bounded is measured first.
  A ceiling closes only the decision and candidate set it bounds (261220-1404): a derivation that makes or discriminates an owed model names the
  decision it could settle on new candidates and the resolution that needs; a fixed menu's reranking ceiling does not bound choices among new ones.
- **The goal's card** (`process/goal_card.md`, templates/goal_card.md): deliverable, final score, rivals, what counts only later, what was dropped. The PI writes it from the user's
  words and brings it up to date in the turn the user changes the goal; it goes into every packet of the goal (plans, idea cycle: by script; readings: `plan.py card`). A step that moves none of its lines is not a step.
- **The goal's sentence** (user 12-20): every step has a `goal_line`: words copied from the charter, the user's words or the card, and what is closer when the step is done; a step that only
  enables another names it. plan.py refuses words it does not find there; both planners and the referee judge whether the step really serves them.
- **What was tried** comes by itself: kit.sh writes `tried.md` (scripts/tried.py: options the user rejected, the graveyard, derivations without a design, missed tests, nearest to the subject
  first) into every packet whose prompt names it: plans and referee, the second stage of scouts and idea authors, design proposals. Gates search the records themselves. Evidence, not a veto.
- **When** (one plan per charter goal; a result chooses a branch, it does not call for a plan): the goal has none; a reading says `replan`, `stop` or `uncovered`, or the plan's caps
  are spent; the third closure without meeting the goal ("Portfolio"); the user
  sets or changes a direction, criticises a setup or method, or asks a question whose answer would change the next steps. Not for a stop the brief's `Stop if:` fixed, a failure, a
  retry, a cleanup, a gate verdict applied as written, or a step the plan already names. Never re-plan because an event ended:
  `plan` refuses a goal whose plan nothing ended; a step that ends without a reading (a derivation, a gate, a cycle) shows it by its record: `plan <goal> <draft> --because <file>`.
- **A run that could not measure is repaired, not re-planned**: a failed setup or qualification check, a cap, a missing input or a too wide interval follows the
  step's branch `not measured (...) -> S<k>` (plan.py asks for it on every probe, first_test and idea step): the repair or the cheaper fallback starts in the same wake on
  that reading, once per step; the second such end of one step is a `replan`. A result whose next step the plan names starts that step at once, with no consult or new plan.
- **One plan for a run of messages**: the user's words are recorded, and work they contradict is stopped, at once; the new plan
  waits until they have stopped writing. `plan` refuses a second plan of a goal within an hour while the last recorded words are under
  10 minutes old: go on with other work and call it once, then, with all their words.
- **Your plan first**: `process/plans/<goal>.draft.md` with the same ```plan block as prompts/plan.md, under 500 words, after reading the
  same list of records Codex gets (`python3 scripts/plan.py index <goal id>`: those newer than the goal's last plan). Then
  `plan <goal id> process/plans/<goal>.draft.md [question.md]` (kit.sh). The script gives Codex the goal, the user's words
  verbatim and an index of the records, nothing of yours: no facts file, options, summary or opinion; Codex opens the
  records itself and writes the question, the steps and their branches. Do not tell it what you think by another way.
- **Model**: the script picks it, not the PI. Astra for the first plan of a goal, after the user changed this goal's
  direction, after three closures and for every referee; sol medium for a question of the user; sol low for the next plan inside a set
  direction. It reads the mark that ends each entry of process/goal_sources.md, `[for: <goal ids | all>; direction | question | answer |
  how to work]`. `direction`: anything that changes a goal, its criterion, scope, method, setup or priority, criticism included, whatever the
  form of the sentence; an answer that does so is `direction`. No mark, or in doubt: `direction`, `all`.
- **A forecast is not evidence** until it is scored, whichever model made it.
- **What every plan covers**: the strongest existing method run faithfully in our setting (a file with its number, or
  the trial or step that runs it); and, once a design exists, the smallest run that gives the goal's own
  final score, before more intermediate measurements or derivations on that design. A threshold in a branch, a brief's
  `Stop if:` or a prereg stands with the largest (or smallest) value the step can give and the fact it comes from; one the
  step cannot reach is fixed before launch.
- **Does it measure what the user wants?** Looked up before it is asked (user 12-20): before the first use of an evaluation or a stand-in (a proxy score, a new
  task, a success rule) both plans say in `measures` what published work scores with and what that misses, with the source (`practice:`), or the user's words that confirm it. The user is
  asked only what that leaves open and what leads to different steps, once per evaluation: one question in plain Korean without ids or project terms, with what each answer changes; the answer
  goes to process/goal_sources.md. `plan.py agree` prints the adopted plan's question (send it in that turn) and, apart, what was not asked; what the user wants is never settled for them. `plan.py show`
  repeats it until `plan.py answered <id> "<their words>"` (their earlier words count when they answer it). Meanwhile setup and probes
  go on; a prereg lock, a method choice or a claim that rests on it waits for the answer.
- **Form**: a plan block the script cannot read goes back to Codex once by itself; never edit Codex's plan by hand. Still
  refused -> a new call.
- **Agree** (`python3 scripts/plan.py agree <id> ...`, which writes `plan.md`): compare the first step and each branch
  (outcome -> what follows), not the wording.
  - The same, or Codex's is better: `agree <id> codex`.
  - Different: `plan_referee <id>` (Codex astra reads both, unnamed, checks the records, and writes the final plan), then
    `agree <id> referee`. A row in decisions.jsonl holds both plans' difference and what settled it.
  - The referee's `undecided`: both plans side by side to the user with the question; `agree <id> user "<their words>"
    [--take pi]`. Work already agreed goes on meanwhile. The PI's own plan never runs by the PI's decision.
- **Starts**: a probe or First test brief, a prereg.md, a derivation's task.md and a batch's areas.md carry `Plan step: <plan id> S<k>`,
  or `Plan step: user: "<their words>"` for a run the user asked for. `ex`, the author calls and `scout_batch.sh` refuse
  one whose plan is not agreed, was replaced, has no such step, has spent its cap, or whose reading leads elsewhere. A gate's
  First test or PARK belongs to the plan's scout step; a probe for what a derivation asks (`Derivation: <id> A<k> | constant c |
  feasibility`) belongs to that derivation's step, once its derivation.md is written. What a step needs to be done well (the estimator, sample size, a
  fact check) is the PI's; what it decides is the plan's.
- **Caps** count scout batches and derivations the plan started. Spent -> a new plan, never a raised number.
- `plan.py show` (full hourly.py) prints each goal's plan, its caps and the plans waiting for an answer.
- **Options for the user** come from the two plans and the referee, never from the PI alone: leave out a rejected option
  unless you say what changed since; a measured difference inside its noise band is reported as not distinguishing the
  options; work inside a scope the user already set starts first, and only what remains is asked.
- Every decisions.jsonl row names its Codex source: `"codex": "<plan / reading / gate / consult dir>"`, or `"codex":
  "none: <why none was needed>"` (a rule, threshold, setup or direction is never `none`), and its `"grounding"` record when it has one.

### Result reading
Codex reads every exploratory result blind and proposes the next step itself; the PI writes its own, compares, decides.
- **A gain is checked for related work** (user 12-20): each arm the reading's `gains` names (beats the strongest existing method beyond two
  paired SE) gets `novelty <reading.md> "<arm>"` (Codex astra, live search, reads the method in the records; an idea-cycle winner keeps
  `idea_advance`) before any finding, claim, digest line or prereg calls it new; `--lanes` prints `NOVELTY DUE` until then. `known` /
  `overlaps`: the result is recorded as a reproduction or an extension and the next plan compares against that work (`compare_with`).
- **When**: every First test or probe result before it moves the plan: before the next probe, design, setting choice
  or drop that rests on it, and before a `finding`, candidate, "method in use" or digest line. Not needed: a fact a
  review uses (the reviewer reads it), a retry of a failed call, and a step whose evidence did not change since the last reading (the same
  result files: reuse that reading). A result that lands on a branch fixed in advance is read too (user 12-18): the
  reading says whether it really is that branch, then the committed step starts (`Basis: committed`; `ex` refuses it
  while a result of the experiment is unread). Every result of the experiment since its last reading goes in one call, and a
  decision check on evidence a reading already covers cites that reading instead of a new call.
- **Model** (cost): sol medium for a reading that picks the next probe step; astra for a First test result or a result
  about to become a finding, candidate, method in use or digest line (an earlier sol reading is then re-read by astra
  only if that use follows).
- **Packet** (blind: never RESEARCH.md, the PI's notes, findings.md). The first reading of an experiment:
```
R=process/readings/<E>-<pN>; mkdir -p $R/results $R/briefs $R/earlier
cp $D/results/probes/pN.md $R/results/; cp $D/calls/exec_pN.PROMPT.md $R/briefs/; cp $D/results/probes/p<earlier>.md $R/earlier/
cp CHARTER.md $R/; cp knowledge/derivations.jsonl $R/ 2>/dev/null; # + $R/related.md: earlier probes of any experiment on the same decision
 cp process/grounding/<id>/grounding.md $R/ 2>/dev/null; python3 scripts/directives.py pi > $R/directives.md
cp prompts/result_reading.md $R/PROMPT.md; cp process/plans/<plan id>/plan.md $R/; python3 scripts/plan.py card <goal id> > $R/goal_card.md; source scripts/kit.sh   # the plan the probe came from
cxm "$PWD/$R" "$PWD/$R/reading.md" "$PWD/$R/reading.jsonl" & track "<E>/reading" "$PWD/$R/reading.md"   # astra: cx
```
  A later reading of the same experiment resumes that thread with only the new files: `R2=process/readings/<E>-<pK>`,
  `mkdir -p $R/new_<pK>/results $R/new_<pK>/briefs`, copy the new results and briefs there and `cp
  prompts/result_reading.md $R/new_<pK>/PROMPT.md`, then `cxmr "$PWD/$R" "$PWD/$R2/reading.md" "$PWD/$R2/reading.jsonl"
  "$PWD/<last reading.jsonl of the thread>" new_<pK>/PROMPT.md` (astra: `cxr`); a thread the resume refuses (over
  1.5M tokens) starts fresh with the earlier readings in `earlier/`.
- **While it runs**, write your own reading and next step in Now (`reading <E>-<pN>: shows ... / next ...`); then
  compare:
  - each `fixed_untested` item the conclusion rests on, each confounded comparison and each component result read as
    a joint one is tested in the next design or kept there as a named premise with its reason;
  - `answers_request: narrower`: the next design answers the user's question, or Now says why the narrower step
    comes first;
  - a different `shows` -> a decisions.jsonl row with both readings and the one you act on, and why;
  - the next step is the one the plan gives for this outcome, as the reading's `plan:` line says it, done the way its
    `next` proposes; `uncovered` (no branch fits) -> a new plan ("Joint plan") before the next start on the goal.
- The next probe brief names it (`Basis: reading process/readings/<id>`, "Step 3: Probe"); one reading backs one
  brief; a finding, candidate or "method in use" line cites it.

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
    | find gaps, a new topic, "is there room here" | **`gap "<topic>" "<their words>"`** in the same turn ("Step 1: Gap search"); one per topic they name |
    | a new method for a deficit the goal's plan names | the plan's `idea` step ("Step 1: Idea cycle"); a project without it: a scout step ("Run the scout batch") |
    | a specific design or model, or where things stand | an answer in the same turn from the records (recipe 1 below) |
    | a request to model, derive or explain mathematically | a Derivation started the same turn ("Step 1: Derivation"), never a measurement in its place |
    | a literature survey | readers, filed and merged (recipe 2 below) |
    | a new goal or criterion | what it changes (theses, baselines, what counts) |

    1. **Design, model or status**: status is answered from the records (the result so far, what remains). A design
       or model is proposed by both models, blind to each other, in the same turn:
       - Codex: `B=$(mktemp -d scouts/$(date +%y%m%d-%H%M)-req-XXXX)`; `$B/pk/request.md` = the request verbatim
         plus the facts it rests on (measured results with scope, the decision it serves); CHARTER.md,
         process/frontier.md, process/observations.md, `directives.py all`, the named result files;
         `cp prompts/design_proposal.md $B/pk/PROMPT.md`; `cxm "$PWD/$B/pk" "$PWD/$B/codex.md" "$PWD/$B/codex.jsonl"
         & track "$B/codex" "$PWD/$B/codex.md"`.
       - The PI, meanwhile and before reading codex.md: the current gap -> hypothesis -> design (equation or
         algorithm, the principle it follows from, its assumptions, the prediction that differs from the strongest
         alternative) or the one named obstacle, as `$B/pi.md` (a `## <source>` section with the gaps fields).
       - Reply to the user that turn with the facts and that both drafts are coming; when it ends, `candidates.py $B --add
         $B/pi.md` and the value gate on both ("Value gate"); the next reply compares the two and the gates' verdicts.
       Then a Queue item `R: <goal_sources id> <words>` with its completion condition (the design delivered; a test
       result only when the user asked for one). A request to derive goes to "Step 1: Derivation" instead (Codex
       authors); a batch follows only for ideas still missing ("When to run a batch"); never a notes file or a
       project-made script.
    2. **Survey**: every reader's PROMPT ends with the literature_reader.md searches-block instruction; `literature.py
       add` files each answer; the merged result (papers, equations, numbers, gaps, disagreements) goes to
       `knowledge/surveys/<date>-<topic>.md` with a link from its process/goal_sources.md entry; the frontier rows it
       changes are updated (not left in its scout folder).
  - The experiments it leads to pass the ordinary rules before launch: the value gate for a new question, the
    prereg's `Parent` and `Strongest comparator` for a follow-up.
  - When the user asks for a specific run the gate would reject, say so once in a decisions row (the gate's reason)
    and run it if the user keeps it; the row is the record.

### Step 1: Gap search
What a gap, a hypothesis and a solution are is defined once, in **prompts/gap.md**; read it before you say whether something is one.
- `gap "<topic>" "<the user's words, verbatim>"` (kit.sh; or `"<plan id> S<k>"` for a plan's scout step) runs by itself in the background and wakes you once, at its end:
  two blind readers map what works best now on the topic -> the scouts in two stages with the kit's prompts (Gemini too when on) -> both value gates on every candidate ->
  one repair by the author -> both gates again -> `scouts/<id>/result.md`. No pre-gate attack. You write the topic and the words; no prompt, criterion, list of ideas or ranking of yours.
  A failed call -> `gap_go scouts/<id>`.
- result.md keeps three answers apart per candidate: is the question open, does the hypothesis or solution hold, what follows (the table of "Apply the gate verdicts", applied by
  the script). Then: dispositions.md, claims and the first test or check each row names ("Record dispositions", "First test and PARK"). In a project with the idea cycle an open
  question whose solution fell is the deficit of a plan's `idea` step.
- The report to the user gives the open questions first, then what was tried on each. **"No gap" is said only when result.md says so**; "no finished proposal yet" is something else.
- The call helpers refuse a search for gaps or topics, or a ranking of them, under a prompt of your own.

### Step 1: Frontier and choosing a batch's areas
A batch's areas come from a current map of the best methods: frontier first, then gaps; never pick a target or
component first and then look for gaps in it.
- `process/frontier.md` (templates/frontier.md) must be current before areas are chosen: for each charter goal, the
  methods that work best now on its metric at matched cost, with numbers, what limits each, and what no method does
  yet. Scouts and gates get it and judge every gap against it.
- **Refresh** it when it is older than about two weeks, when the user asks for the latest work, or when a scout, gate,
  grounding call ("Grounding a question") or the user names a method that beats a row:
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
  - `- Plan step: <plan id> S<k>`: the scout step of the goal's agreed plan, whose areas these are ("Joint plan");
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

### Step 1: Grounding a question
A decision rests on the strongest theory and the best current research first, and on a new experiment only for what
they leave open.
- **When**: before opening a research question (a new line of probes, a First test, a design, a consult answer that
  sets a direction) or changing one materially (a new mechanism, estimator, comparator or target); reused while its
  premises hold. Not for a setup or tooling fact.
- **Packet** `G=process/grounding/<id>`: `$G/question.md` (the question, the decision, the facts with files);
  CHARTER.md; `python3 scripts/literature.py slice --areas "<the question's key terms>" --out $G/literature.md`;
  `cp knowledge/derivations.jsonl $G/` (when present); `directives.py all`; `cp prompts/grounding.md $G/PROMPT.md`;
  `cxm "$PWD/$G" "$PWD/$G/grounding.md" "$PWD/$G/grounding.jsonl" & track "grounding/<id>" "$PWD/$G/grounding.md"`
  (sol medium, web search); then `literature.py add $G/grounding.md --batch $G --by codex`. A `frontier_change` line
  updates that frontier row now (the 14-day refresh stays the backstop).
- **Use**: the grounding.md goes into the packets of the Result reading, Decision
  review, consult, analysis note, derivation and design co-proposal on that question, whose prompts ask for any
  stronger existing account or result than the one acted on; a decisions.jsonl row on it names `"grounding": "<id>"`.
  The design follows its `implication`; an experiment spends only on its `open` line, or the brief says why not.

### Step 1: Idea cycle
On trial from 12-19 in the projects whose kit.json has `"idea_cycle": "<start time>"` (user 12-19). There it replaces scout batches, pre-gate attack, value gate, repair and first test
for a new method against a deficit the plan names; a search for gaps or a new topic is "Step 1: Gap search" in every project, and elsewhere the sections below hold. Three models invent from the raw failures, a rotating referee only removes what cannot count or cannot win by a number on record, and the goal's
final score decides. **The PI picks nothing here.**
- **Start**: the agreed plan has a step of kind `idea` that names the deficit; `idea <plan id> S<k>` (kit.sh) runs the rest by itself in the background and
  writes `process/ideas/<id>/`:

  | Step | Who (blind to the PI) | Result |
  |---|---|---|
  | evidence: goal, strongest existing method, deficit, 12 raw cases, failed attempts, papers | Sonnet; sol medium checks every number | `evidence.md` |
  | two causes, then two remedies, **each author on its own angle** (`angle.md`, from prompts/idea_angles.md) | astra, Opus and, only when kit.json turns it on, Gemini (Neon medium; one `agy` call a round). Three angles: the same decision, taken better; another design; from outside the field. They move one author on with every cycle of the project and every fourth cycle has none; `idea.py` sets it (`angles.json`), the PI does not. Each alone, reading the records itself. Gemini off (the default since 12-20: weekly quota; on only by `"gemini": {"on": true}` in kit.json), out of quota or not logged in -> Opus's second remedy takes its angle when that is known at the start, else the cycle goes on with two authors | `codex.md`, `claude.md`, `gemini.md` |
  | selection: excludes only `unchanged`, `repeat`, `infeasible`, or by a number on record cited as file:line (`below_incumbent`: its own forecast at or below the strongest method or a sham on the same measure; `under_ceiling`: a measured upper bound under the margin; `unresolvable`: a measured spread the largest affordable run cannot resolve); no arm is owed to an author; chooses up to the number of authors, the rest in `left_out` with the arithmetic; none left -> no trial; writes the trial | the selectors take turns by the cycle's turn: sol medium, Sonnet medium (Gemini out for now, user 12-20; one not reachable -> the next; `selector.json`); authors unnamed | `select.md`, `trial.md` |
- **`Needs the user:`** in an author's answer (a sound idea outside the charter's scope): the PI passes it to the user as written, with the goal's next report, and goes on; the charter changes only on the user's word.
- **The trial**: `python3 scripts/idea.py brief <id> experiments/<E>/calls/exec_pN.PROMPT.md <operations.md>` puts the fixed text, your operations (code to start from, paths, GPUs, site notes) and the
  probe executor prompt (`prompts/executor_probe.md`, fallback `prompts/executor.md`) together; then `ex`. Its Result reading is a sol reading; which remedy advances is the rule in the brief, not an opinion.
  Building the remedies and the preflight may take several calls under the same selection and budget (261220-1419): the next is `Basis: retry`
  with `Failed because: <the unfinished stage, pN.md>; changed: <the next build stage>`. "One call" means the scored comparison of all arms.
- **New words of the user** for the cycle's goal (an answer or a direction in goal_sources.md since the cycle copied them) stop its trial, brief and
  start until `idea_refresh <id>`: the new words and card go in and the selection is asked again; the remedies stay (user 12-20). A trial already
  started keeps running; the words go to its reading and the next plan.
- **After it**: the reading names the winner by the brief's rule.
  - None: `idea_again <id>`, always (scores computed after the last call ended `status: launched` go into its `pN.md` first, under `## Scored result`; the script refuses without them): both authors read the trial's result, say which assumption failed, and write one changed remedy each or none, selected and tried the same way; once.
    After that the plan's branch.
  - A winner: `idea_advance <id> process/readings/<id>/reading.md` (is it new; by the model that did not write it), then a prereg on the reserved units with `Method: selected
    process/ideas/<id> <remedy>`, review, lock and audit as always.
- **The PI may**: put facts and a conjecture of its own on record before the cycle starts (a probe result, a note: the authors find them in the index), schedule, repair implementation errors, stop a run that breaks a limit, and send one
  factual error with its evidence to the referee (`idea_appeal <id> <facts.md>`, before the trial). **It may not** add, drop, rank or reword a remedy, edit the trial text, add a criterion, or put a
  proxy before the score. The goal, the measure or an exception: the user, in their own words.
- **Every other run** says `Method: unchanged — <the existing method(s), as published or as recorded, file>; <what the number decides>` in its brief or prereg. `ex` and the lock check refuse a run without it, a
  trial text that was changed, a selection that is not the referee's own answer, and a `Plan step: user: "<words>"` the user never typed. The Result reading says when a run called unchanged did change the method.
- **While a cycle waits**, the goal's baselines, proofs and other goals' work go on; a blocked cycle is run again once (`idea_go <id>`), then it goes to the user.
- `python3 scripts/idea.py show` (full hourly.py) prints each cycle, its selection and whether its trial runs.

### Step 1: When to run a batch
Batches cost the most model spend; scout only for a missing idea.
- **Before another batch**: name in Now the open deliverable it would advance and the missing idea it must supply. If
  the records already support the requested answer, a design, a pending gate decision, an authorized feasibility check
  or a review correction, do that first. Independent work goes on in parallel.
- **The count.** Scouting is paced by **distinct untested new questions or mechanisms with a viable first test**
  (qualified PARK checks and First tests included; locked comparisons, continuations, added arms and milestone work do
  not count; one question counts once, whatever lanes it holds). Before a batch, write in Now that count against our
  research lanes, our idle lanes, and the items adopted-awaiting-a-fact, in review, locked and launch-checked. When it
  falls below our research lanes, start **one larger batch** (several fresh areas, the PI's leads and candidates, one
  gate on all of them), never several small ones. A batch started while the count covers the lanes is waste.
  `scout_batch.sh` stops (exit 7) when the last batch has no dispositions yet, or ended under 3 h ago and `$B/areas.md`
  has no `- Why now:` line naming the new input the last batch lacked.
- **A new input** is required: an experiment closed, `process/observations.md` changed, areas not scouted in the last
  three batches, or idle lanes with nothing ready (the idle order's (c)). Never on a timer; idle GPUs never lower the
  bar. `roles.txt` names the new input. The same observations and areas as a batch that adopted nothing are not a new
  input. Project-made batch scripts go through the same `cx` / `cl` (the `slot` gate) and this rule.
- **Rejected families.** Every scout area and PI candidate is screened by parent and mechanism, whatever the area: a
  family the gate rejected or parked (the same parent or mechanism) goes back only with something new named in the
  candidate (an observation, a contradicting paper or a different intervention; a graveyard entry: its `revive_if`
  met). An idle lane alone never reopens it.
- **Same areas again** = the same decision, incumbent and eligible units as an earlier batch, under any area keys
  (reuse the earlier keys): stage 2 gets the last two batches' dispositions. A batch whose areas.md names its `Plan step:` gets those of
  the last two batches of the same plan goal instead, whatever their topic words (261220-0811); its stop is then Search stop alone.
- **Spent searches**, two stops:

  | Trigger | Action | Restart on |
  |---|---|---|
  | two batches on the same areas adopted nothing (batches without a `Plan step:`) | scout_batch.sh stops (exit 5) | a `- New fact:` line in `$B/areas.md` (a measured result or fact new since those batches), or other areas |
  | two consecutive batches on one component yielded neither an adoption nor an actionable PARK | in the same wake, the scouts move to another authorized component or field-level question; the PI diagnoses the failed search; do not raise effort or rerun the same scouts | a substantively different question, intervention, derivation or new evidence; none -> a decision row naming the missing input |
  | batches on one question adopted nothing | before another, Now gets the eligible units left, the largest gain they can show against the smallest difference they can detect, and the last rejection reasons; too few units to detect what would count -> a decision row (more units, another observable, or stop), not a batch | that row's answer |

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
- **No total budget**: no charter-wide GPU-hour or $ total and no "x % spent" stop; remove such a charter line.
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
B=scouts/<batch>      # the folder made when areas.md / leads.md were written: B=$(mktemp -d scouts/$(date +%y%m%d-%H%M)-XXXX)
A="areas of this batch, from process/frontier.md (limits / open points of the best methods)"
source scripts/kit.sh; spawn $B/batch.out $B/batch.err bash scripts/scout_batch.sh $B "$A"
```
- scripts/scout_batch.sh does the mechanics and decides nothing (seats, literature slice, packets, both stages,
  filing the searches, `$B/batch.done`: see its header).
- A failed role (`$B/<seat>.FAILED`) is retried as a new attempt file. Each scout completes both stages, an empty
  first pass included; an empty final answer carries its documented repair and alternative attempts.
- `candidates.py` writes `$B/counts.json` (candidates per seat and added, outside the blind packet); no acceptance
  quota applies.

- **Gemini, third scout** (user 12-19; not on a co-proposal batch; Neon medium; only when kit.json turns Gemini on, off by default since 12-20): one call beside the two, with both sources, for mechanisms from outside the field (prompts/scout_onecall.md); one or
  two gaps. It is optional: off, out of quota or failed, the batch goes on without it. It only proposes: Claude's seat attacks its candidate, a fresh `cls` (as for a PI candidate) answers and repairs it, and both gates judge it
  like any other. Its `Needs the user:` paragraph is passed on as in the idea cycle.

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
  re-gate", prompts/scout_repair.md; the Codex seat in a fresh call as there): a separating intervention, a method contest, or `dropped`. This answer does not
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
| `repair: settled (answered)` (a cited source answers it), `settled (unresolvable)` (a cited bound: no permitted design can), or `dropped` by the author | not adopted, at once; only `answered` closes the question, the others leave it open on record |
| valuable, for a component the charter marks `deliverable: math` | **Derivation** ("Step 1: Derivation"), no First test; a PASS / MERGE is recorded as below, its evidence comes from the derivation |
| valuable, verdict PASS / MERGE / PARK with its `missing` fact | **Adopt** (verdicts below; zero adoptions in a batch is normal) |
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
  cost, the `Contrast:` and `Reference:` lines (templates/prereg.md), and before any run three results: go on, retire, and in between (default for in between: stop with the
  `finding` line; the question and the new fact go to the next batch's leads), and `Added: none | <each choice not in
  either gate's design line (an arm, a threshold, a stage, a stop rule)>`; an addition that can change the go /
  retire result is marked `[verdict]` and the line names the agreed plan that makes it (`process/plans/<id>`, "Joint
  plan"); `ex` checks the line and the named plan. A First test that tests a model carries
  `Prediction: <the model's predicted value or interval and its source> vs <the strongest rival's>; <units> give a
  standard error of <x>, enough to separate them` (from the derivation or note), or `Prediction: none — <the one
  missing fact this measures>`; thresholds come from the predictions, not chosen by feel; `ex` checks the line.
  Every contest (a brief with a `Contrast:` line, First test or probe) states both sides in advance: `Prediction:
  <ours: value, interval, inequality or rank, and its source> vs <the strongest baseline at equal resources: ...>`;
  `none` only for a feasibility fact (`Prediction: none — feasibility: <the fact>`); `ex` refuses a contest without it. It runs as an exploratory probe
  (`ex $E pN sonnet <cap>`): no design review, no lock; every comparison and the units looked at are recorded.
- Its result is applied at once as the brief said (which of go / retire / in between it is: after its Result
  reading) and reused wherever the same assumptions hold; never a second probe of the same contrast:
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
For a component the charter marks `deliverable: math`: the result is a reviewed derivation, and a model it proposes
to predict an observable is relied on or credited only after its predictive assessment (below), which is a measurement
in its own right, apart from proof validity. In every component, analysis comes before measurement.
- **Start**: a valuable gate result on such a component ("Apply the gate verdicts"), or a **direct start** (12-18: a
  scout batch, two gates and an areas review cost ~7 calls per derivation that the author's feasibility check makes
  redundant for a question already on record). A concrete question from a Result reading, a plan's
  derivation step, an open derivation obligation, or the user goes straight to the author once a plan step names it: `task.md` cites the source and the
  authorized goal, states the exact question, and names two plausible answers and the different actions each would
  warrant (or quotes the bounded proof the user asked for), and a `Framing source:` line (below). Those actions go on one
  line, `Changes: <the choice>: <outcome> -> <choice A> | <outcome> -> <choice B>; example: <a concrete case with its values
  where A and B differ>`: no example, no derivation (the author calls refuse it; not for a proof the user asked for). Check the records first: an answer that covers it is
  reused; a rejected line reopens only on the new evidence its rejection asks for; grounding is reused or obtained
  as its rule requires. Scout only when an idea is missing; a new discretionary candidate still takes the value
  gates. A direct start authorizes the derivation and its proof review; claims and measurements follow their usual
  rules. With a gate result, the gates' `design` line is the proof plan.
- **Analysis note** (any component, no gate): a decision that rests on extrapolation (longer, larger, other
  settings), identifiability (can these measurements determine these unknowns), approximation error, signal against
  noise, or a choice between competing causes gets a note before a measurement is chosen: `N=process/notes/<id>`,
  `task.md` (the question, the decision, the facts with their files), `cp prompts/analysis_note.md $N/PROMPT.md`,
  `cxm "$PWD/$N" "$PWD/$N/note.md" "$PWD/$N/note.jsonl"` (sol medium). The probe that follows names it
  (`Derivation: note $N`). A general claim or a method that rests on the note goes through a full derivation and its
  proof review first.
- **Packet** `P=process/derivations/<id>`: `task.md` (the question, its source, the gate lines when gated, the decision it serves), CHARTER.md,
  `directives.md` (`python3 scripts/directives.py every`), `earlier/` (earlier derivations of the component and their
  reviews), `facts/` (measured facts with criterion, units, scope: your extracts; the author and the proof reviewer also search the records
  themselves, from `root.txt` and `index.md` that the call helper adds, and cite what they read, user 12-20); `sed "s/{id}/<id>/g" prompts/derivation.md >
  $P/PROMPT.md`; author `cxm` (Codex sol) or `CL_MODEL=sonnet cl` (Claude) to `$P/derivation.md`; save its block.
- **Feasibility first** (in the same author call): the author names the nearest known result, the forecast that
  separates it from the simplest strong rival, the inputs both need (in `facts/`, measurable, or not observable) and
  the held-out precision needed. A missing number alone never blocks: the author derives the conditional result
  (the unknown kept as a named constant) and lists the constant as an obligation. `status: known` -> cite and stop,
  no review; `status: blocked` (only when no conditional statement would serve the decision) -> no proof round: the
  named cheapest check runs first (a probe naming `Derivation: <id> feasibility`) or the blocker goes to Now;
  `status: derive` -> **what does it change?** The PI reads the author's `design` against the `Changes:` line: a supported choice goes to the proof review below (it also
  checks the feasibility answers). `design: none` is recorded `unreviewed` with its blocker and stops there: no claim or decision rests on it, and it counts for the Theory
  stop. It is reviewed only when something rests on the statement itself, named in task.md: `Review for: user "<words>" | claim <id> | decision <id>` (`cl` / `cx` refuse the
  review call otherwise).
- **Proof review** by the other model, fresh: `$P/review_N/` with the same files plus `derivation.md`, `sed
  "s/{id}/<id>/g" prompts/proof_review.md > $P/review_N/PROMPT.md`, `cl` or `cx` to `$P/review_N.md`.

  | Verdict | Next |
  |---|---|
  | `valid`, `predictive: ready` | recorded (below) |
  | `valid`, `predictive: not ready` | recorded with its scope; when the decision rests on its predictions, one revision (a fresh author call, below) for the missing part (derived numbers, fitted constants, a held-out fact, the rival's prediction), then a fresh review; still not ready -> its forecasts are labelled judgment; it still gets its predictive assessment (below), and a First test that rests on it says so |
  | `gap` | the author revises, then a fresh review; after three rounds the open step goes to Now as the component's blocker; more rounds while the same missing fact controls the decision are not run |

  **Revisions are fresh calls** by the same author family (a revision after a `gap` review may use the top tier),
  not thread resumes (12-18: resumed revisions took 30-80 min,
  fresh author calls 5-10): `rev_N/` holds the packet (task.md, CHARTER.md, directives.md, facts/, `reviewed.md` = the
  exact version just reviewed, `review.md` = the latest review, `open.md` = earlier objections still open) and
  PROMPT.md from prompts/derivation.md; the reviewed version is kept as `rev_N/reviewed.md`; the answer replaces
  derivation.md after `cxok`.
  | `invalid` | the counterexample is recorded; the author revises the statement (a new round) or stops |
  | `known` | cite it and stop |
- **Predictive assessment** (once per model that predicts an observable: ours, the incumbent's and a published
  rival's alike; readiness does not gate it): before the model is relied on, credited or put in a design, freeze in a
  brief the equation, inputs, constants (fitted on which units), the strongest simple rival (a fitted affine or rank
  rule on the same inputs, or the incumbent's model), the evaluation units, the metric and the accuracy the decision
  needs; then score both. Default: a retrodiction on data in hand (fit on one split, predict another; usually CPU),
  labelled retrodiction; confirmation only on untouched units. Outcome: `adequate | inadequate | unresolved —
  <the missing observable and why the records cannot answer it>`; one more bounded check at most, then stop until new
  evidence. Recorded as `assessment: {file, outcome, metric_ours, metric_rival, kind: retrodiction | held-out}` on
  the model's derivations.jsonl row; a statement that predicts no observable (a bound, a lemma) records `assessment:
  "none — not predictive: <why>"`. `--lanes` lists valid derivations without one (`UNASSESSED`). An inadequate model
  goes back to its author; a proof stays valid, a predictor that fails is not used. **Two misses** by one family of
  models (the same core approximation, under any name) end its use as a reason to choose a method or an allocation, until a
  derivation names the assumption that failed, replaces it and passes a held-out forecast.
- **Record**: `knowledge/derivations.jsonl` `{id, component, claim, file, assumptions:[{id, status: assumed | holds
  (ref) | violated (ref)}], statement, review, verdict, design, assessment, date}`; the claim cites it as evidence
  (`{"type":"derivation","ref":"<id>"}`), scoped "under A1..An".
- **Design** (the author's `design` field, checked by the proof review): the design choice the result fixes (a method,
  an allocation, a rule), how it differs from the incumbent, and the cheapest test that decides it against the
  strongest baseline with the derivation's prediction; or `none — <the blocker>`. A valid derivation with a design
  goes to that test (a First test with its `Prediction:`) before another derivation on the same target; a blocker is
  checked (its controlling measurement) before another derivation that rests on it. The theory -> design -> test ->
  revised theory cycle is what the goal counts ("Goal status first").
- **Framing is not the PI's alone** (the question, its candidate answers, scope and the decision each settles set a
  direction). `task.md` carries `Plan step: <plan id> S<k>` and `Framing source: codex <file>: "<quote>"`: the agreed plan,
  gate, reading or consult that posed this question, quoted verbatim (it covers the question, not only the topic). The
  decision task.md serves and each outcome's action match the quoted source; a changed one is a new plan. `cx`, `cxm` and
  `cl` refuse a derivation author call whose task.md lacks either line.
- **The author checks the framing first** (`framing:` in its block: `kept`, `refined` (same direction, sharper
  question: applied at once), or `restated` with `neither | both | underdetermined | false premise` (the answers or
  premise as posed are wrong and the direction changes). A `restated` framing is a direction question: a new
  plan ("Joint plan") before the next step rests on it; the derivation's
  proof review runs meanwhile.
- **Probe briefs keep open items whole.** A brief built from a review's or reading's open list quotes each item
  verbatim with its source line and says what the probe does with it: `Open items: review_N open[k]: "<quote>" ->
  <measurement or comparison> -> decides <what>`, or `-> deferred | excluded — <why>`. An item narrowed, recast or
  dropped without a reason is a direction change (a new plan first).
- **Open assumptions stay visible**: the proof review ranks the open assumptions by the decision each changes and its
  cheapest check (`open:` in its block); Now keeps one line per valid derivation with the top open ones, and every
  Result reading packet gets `knowledge/derivations.jsonl`.
- **Measurements** only for its `obligations`: a probe or First test brief names `Derivation: <id> A2 | constant c`
  (`Resolves:` is the same line). This follows the question, not the component's label: a probe on a question a
  valid derivation covers names it, whatever component it is filed under. A
  result marks that assumption holds or violated in its scope (its Result reading says which); a violated assumption
  narrows the statement's scope or starts a new derivation; it never retires a valid proof, and no general claim on the
  component is stated from a measurement (a measurement is a fact with its criterion, units and scope). The charter's
  final acceptance test (if it names one) still runs as an experiment. A prediction tested and missed goes back to
  its author (a revision, or a new derivation that explains the miss); measurements after a miss only for an
  assumption or constant a derivation names.
- **The math target stays.** Now keeps one `Math target` line per such component: the relation, mechanism or bound sought, and its open
  mathematical step. A fitted relation (constants fitted on measured data) is a fact with its criterion and scope:
  never the component's model, never credit toward its goal, and a rival a derivation's predictions are compared
  with. The target changes only by a recorded decision that says so. Predictions name their source: derived (the
  equation), fitted (the facts) or judgment.
- Several derivations of one component may run in parallel (different models, assumptions or routes); the GPU
  lanes do not set their pace ("Idle lanes: report" in "GPU lanes"). A derivation starts because a plan step needs it
  (`Plan step:` in `task.md`), never to keep a math lane busy; an empty lane is no reason to start one.

### Step 1: Repair and re-gate
- **The author repairs**, not the PI (`keys.md` names the source): one repair per candidate, one more only with new
  evidence (an observation, a measurement or a paper the first round lacked).
  - Write `$B/pk_<author>/repair_N/candidate.md` (the `## K<n>` section) and `objections.md` (every gate reason so far,
    all rounds, both gates, quoted); `cp prompts/scout_repair.md $B/pk_<author>/repair_N/PROMPT.md`.
  - Codex scout: a fresh `cxm "$PWD/$R" "$PWD/$B/repair_N_codex.md" "$PWD/$B/repair_N_codex.jsonl"` with
    `R=$B/pk_codex_repair_N`: PROMPT.md, candidate.md and objections.md there instead, plus CHARTER.md, areas.md,
    directives.md, frontier.md and the facts looked up since (two stages and an attack fill the scout's thread: its
    resume is refused, and a fresh call costs the same). Claude scout: `clsr` on its thread with its last .json; a PI or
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
- Explicit bounded user assignments, user-approved milestone acceptance tests and blockers of an unlocked milestone
  ("Project track") keep their exceptions.

### Step 1: Calibration and trial measure
- **Calibration**, every 4th batch (written with that batch's dispositions, not later): put 4 candidates of recent
  batches (2 adopted, 2 rejected, shuffled, verdicts hidden) in one decisions.jsonl row asking the user to rate them
  strong / moderate / incremental / superficial. It never blocks. Where the user and the gate disagree, add the
  pattern to CHARTER.md's "Weak for this project" (ask the user) and note it in process/CHANGELOG.md.
- **Trial measure** (six batches from the kit commit that added it): per batch cohort, followed to closure: reviewed
  experiments launched, results that changed a named choice or retired an option at matched cost, model spend and
  GPU-hours per such result (RESEARCH.md Recent); never the supported fraction.
- **Derivation trial** (the next eight derivation starts from the kit commit that added direct starts and fresh
  revisions): per start one line in `process/derivation_trial.md`: route (direct / gated), hours to disposition, model
  calls, author revision minutes, and the outcome (proof delivered as asked | ready for the named decision | known,
  cited | blocked, with its reopening condition | unresolved). After eight: time and calls per usable answer, known
  and blocked shown apart, in the status summary.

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
- a baseline, or a feasibility count later preregs will cite (a PARK measurement is a probe), is a prereg locked
  with `- Reviewed: none (baseline brief)` / `none (feasibility brief)` instead of a review (packet.py accepts it while no review file exists), then smoke and the pre-launch check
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
  not argued over rounds: `ex $E pN sonnet 3`, brief `calls/exec_pN.PROMPT.md` = `prompts/executor_probe.md` (slimmed
  probe-only executor prompt; full runs keep `prompts/executor.md`) plus
  the facts, how to measure each and the follow-up per possible answer, development units only. A probe that
  compares settings, methods or components carries the `Contrast:` and `Reference:` lines (templates/prereg.md) and
  runs every arm of the comparison in that one call (an idea trial: its scoring; its build may span calls).
- **Slim briefs under an agreed plan** (from `DIET_SINCE`): when a non-retry probe brief names a verified `Plan step:` of an
  agreed plan (not `Plan step: user`), the plan already carries the prose boilerplate; `ex` drops `Analysis:` and `Derivation:`, while keeping all substantive guards (`Plan step:`, `Stop if:`, `Method:`, `Added:`,
  `Prediction:`, `Contribution:`, `Basis:` and `Already measured:` / `Plan:`). Retries keep their own `Failed because:` check.
- **Analysis first.** Every probe brief without an agreed `Plan step:` has `Analysis: <what already follows from the definitions, earlier results,
  derivations and limiting cases; the one quantity still unknown that this probe measures>` and `Derivation: <id>
  A<k> | note <process/notes/id> | none — <why none bears on it>`; a question the analysis cannot settle in a few
  lines gets an analysis note first ("Step 1: Derivation").
- **One call carries every open fact** of the experiment. Every probe brief has `Stop if: <the result of its cheap
  first step, or the data in hand, that cancels each later stage>`: a full evaluation (a benchmark contest) is a later
  stage that runs only when the earlier stages leave its question open. A later probe adds `Already measured:
  <earlier probe files, what each answered, the fact they leave open>` (a re-run says why the earlier one did not
  answer) and its basis: `Basis: reading <process/readings/id>` (a Codex reading of every result since the last,
  "Result reading") whose `plan:` line leads to this step, `committed <exec_pK.PROMPT.md>`
  (an earlier brief that fixed this step and its trigger before the result came), `review <file>` or `retry
  <exec_pK.PROMPT.md>` (with `Failed because: <the cause and its evidence file | unknown: <what was checked>>; changed: <what
  differs now>`; not needed when exec_pK ended `status: launched`: the call that collects and scores a launched run is that retry, and for an
  idea trial it is written with `idea.py brief` like the first, the retry line in its operations); from the fifth on also `Plan: <the facts still open, all in this call, what each answer
  changes>`. One reading backs one brief. `ex` checks these lines (and `Analysis:` / `Derivation:`) and that each
  named file exists. Every probe but a retry names its `Plan step:` ("Joint plan").
- **Variants stop at two.** A probe that changes settings (one or several, the estimator or the window included) of
  an earlier measurement to answer the same decision is a variant, in this experiment or another; execution repairs,
  reproducibility checks and audits are not. The reading packet's `related.md` lists the earlier probes of any
  experiment that served the same decision, one line each with its result. After two variants that left the decision
  open, the next step is a test whose outcomes rule out an explanation or change the design, i.e. a cause analysis, not a
  third variant: the competing explanations, what each predicts on the data in hand, and one test that separates them
  (or a Derivation); the Result reading proposes it (prompts/result_reading.md). A needed fact is still measured, once
  the analysis says which.
- **Setup first.** Before any grid, the executor's smoke shows that the measured path is the path being judged (each
  step of the deployed or reference path vs the harness, every difference named), that the reference against itself
  gives zero, that a no-op arm gives about zero, that the signal is above twice its standard error, and the grid's
  wall clock; a failed check ends the call there (prompts/executor.md "Probe call").
- **Preflight.** Before anything large is built, launched or prepared, one unit goes through the whole path to the final number, in the environment and on the kind of
  machine the run will use (<= 10 min), started by the run's own launch command and configuration (device assignment, precision, parallel count; only the number of units
  is smaller). The brief says so: `Preflight: first stage — <the one unit, where, what it must show>` or `Preflight: ran <file> — <same machine,
  environment and path>` (`ex` checks it). It covers: the software can run the model and setting there (driver, kernels, precision); the teacher, reference and inputs are the
  named ones (path, hash, precision); load and memory on the machine allow the run; a method that rests on low-precision arithmetic gives the same number as a higher-precision reference at the smallest
  signal the decision needs, before the rest of it is built; and every `Stop if:` belongs to this
  question: a condition of deployment never stops a scientific score, and one that recorded numbers already fail is settled before launch.
  The totals of the whole call are planned with it, from a measured rate: `Resources: gpus <host>:<ids> | slurm <n> | none; writes <peak GB, temporary copies included> GB to
  <path>, free <GB> GB (<the quota or df command that showed it>); gpu_h <planned> of <cap> [counting <run_id prefix>, ...]`. `ex` refuses a GPU that an open run or another
  running call holds, more than 90 % of the free space, and a sum over the cap (scripts/budget.py: every attempt so far, failed ones too). The executor repeats the storage and
  GPU-hour part with the unit's measured numbers before each smoke and launch; what no longer fits does not start.
- A call that holds two independent jobs (a scoring path, a set of plans) is split into parallel calls from the start.
- The executor builds it on the family harness, screens every arm first and keeps what later probes reuse
  (prompts/executor.md "Probe call").
- It writes `results/probes/pN.md` (no file = the probe failed); its Result reading comes before the result moves
  the plan (a fact only a review uses is read by that reviewer, "Result reading"); the next review round (or fix check) starts only with that file in its packet, never with the
  measurement promised or argued.
- **Exploratory results.** Record every exploratory comparison, the failed ones and the units looked at included. A
  promising one goes first to the next gate or prereg, citing the result and how it was selected; its confirmation
  uses untouched units, and review, lock and audit rules stay.

### Step 3: Round cap
- **Two design reviews per question** (the same decision and intervention), counted across revisions, `Revises`
  and redesigns, and counting a fix check whose closure needed a new design choice (preregs started before e7a2e8f, 12-14,
  keep four). Blocking means an error shown to change the decision (statistical ones included); anything else is advisory.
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
  `- Fix-checked:` names a file with `ok_to_lock: true` for this version, or the prereg says `- Reviewed: none
  (baseline brief)` / `none (feasibility brief)` (step 3); `ex` refuses every call but a probe `pN` until then.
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
  scripts the PI runs (or a Sonnet-low call, step 5 tier); a higher executor tier only for new logic or a failure.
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
- **Inputs and Keep** (12-18: a confounded comparison, a deleted checkpoint and a drifted control voided results): the
  brief names each input and control by exact path, the control's earlier value and its tolerance, and on a `Keep:`
  line the files a later step will need (a follow-up test, an audit, another experiment); the PI adds each to
  `process/keep.jsonl` (`{"path", "for", "until", "added"}`), which every cleanup honors (`unused.py`), and the
  consumer marks it `"released"` when done. The executor's smoke checks the inputs before any grid.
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
| a probe call (`pN`) | read `results/probes/pN.md`: `prepared` -> the ready buffer (its launch command); `launched` -> its runs come in through the wait; `probed` -> its Result reading; `failed` -> a fix round or drop |

### Step 5: Pre-launch check
Codex, read-only; the prompt holds the checks (it verifies `results/smoke/manifest.md` and still opens the files,
tracing each registered quantity, sign and operand order through the code to the smoke rows).
- `python scripts/packet.py $D/calls/launch_N $D/prereg.md $D/code $D/results/smoke scripts/score.py CHARTER.md`,
  `sed "s/{E}/$E/g" prompts/launch_check.md > $D/calls/launch_N/PROMPT.md` (+ `directives.md`), `cxl` to
  `$D/launch_N.md`.
- **Two checks, then only what is open.** The first check lists every `result` issue; the second covers their fixes, the changed paths and a `result` issue the first missed.
  From the third on only the open `result` issues and those the last diff brought in are looked at, whatever thread answers. A third `ok_to_launch: false` ends the rounds:
  the design is too fragile to launch as written, and the goal's plan makes it simpler or drops it ("Joint plan").
- An unchanged passing check is not repeated. After a failed check, once the fix (code, smoke, configuration or
  prereg) is in, continue the same call: write `$D/calls/launch_1/recheck_N/PROMPT.md` (the `diff` of code/ and
  prereg since that check, the new smoke lines, the issues the last check raised; "check each raised issue and every
  changed function; do not re-trace unchanged code; mark each issue `blocks: result | recovery`, only `result` holds the launch"), copy the changed files into `$D/calls/launch_1/` and `cxlr
  "$PWD/$D/calls/launch_1" "$PWD/$D/launch_N.md" "$PWD/$D/calls/launch_N.jsonl" "$PWD/$D/calls/<last jsonl of this
  thread>" recheck_N/PROMPT.md`. The resume functions refuse a thread that has read over 1.5M input tokens in all (cached ones count):
  then a fresh `cxl` on a new packet (what changed, the open issues).
- Only issues marked `blocks: result` hold the launch. A fix round before it takes the `result` issues and the `recovery` ones
  that are ready with them, never a round for `recovery` alone. After the launch, the open `recovery` issues of the collecting side
  (finalize, validation) are fixed before the outputs are read, with the diff in report.md for the audit, and without changing how a
  registered quantity is computed; files the running jobs use are not edited (such an issue is handled if it happens, by a rerun of
  that job).
- Before launching, read smoke.md's throughput lines (units/s, peak memory per lane, the full run's ETA on the given
  lanes): a lane far below its memory or compute, or an ETA beyond the prereg's expected time, gets a fix round
  first; when another place (dedicated lanes, another partition) would finish sooner, launch there.
- `ok_to_launch: true` for the hash in smoke.md (open `recovery` issues or not) -> you run `bash experiments/<E>/code/launch.sh`, the path written out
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
Codex, blind, once before anything relies on the result (never Claude, even when Codex is at its limit: the audit
waits for the reset).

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
- Never in the packet: report.md, the PI's notes, RESEARCH.md, earlier verdicts or other audits. A re-audit after a
  fix gets its own previous audit and checks its findings and what the fix changed, not everything again. `--blind` also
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
- **runs and processes**: no run of E whose latest jobs.jsonl line with a `status` is `running` (else wait, or end it: confirm the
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
  an experiment whose last audit says `pass: true` (legacy: audit.json), a `valid` reviewed derivation (scoped "under
  A1..An", "Step 1: Derivation"), or a citation in refs.jsonl with `verified: true`; otherwise it stays hypothesized. Claims link the experiment as evidence; kill -> graveyard (next free `G-` id, with `revive_if`).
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
    job, never the login node), `- CPU jobs:` / `- CPU partitions:` / `- CPU fallback:` how CPU work is submitted there (templates/sites.md), its `## <site>` section in site_notes.md (our GPUs here, scratch disks, what must not
    be written to a shared network disk), and process/site_status.<site>.sh when runs here need a probe;
  - `pip install -r <template clone>/requirements.txt`; commit; then continue Now;
  - `away` wakes name runs and calls of the old machine: bring each one's end line and results over as Now says, then
    `--ok` it.
- **A login node is for editing, submitting and watching**: there only serial checks that end within about 10 s. Whole
  test suites, parallel work, builds, preprocessing and analyses over many files or outputs go to a CPU job
  (`- CPU jobs:` in process/sites.md; on Slurm `scripts/cpu_job.sh`: the CPU partitions, or a GPU node when they would keep it
  pending over 10 minutes; keep `-t` tight, such a job holds a card; one still pending after 15 minutes is cancelled by the script and goes to
  the GPU node, then to the login node under a CPU limit: never wait on a pending job, user 12-20); the guard refuses parallel tests and builds
  there. Other servers follow their site notes.
- **A login node stalls or refuses the user**: every 15 min scripts/wake.py records this user's load in
  ~/.cache/rloop/node/<host>.jsonl (7 days; no session prints it). Read it only then, to see which limit was reached
  (`cpu.stat` throttled, `memory.events` high / max) and what piled up (`kinds`: count, age, memory). Ending editor
  servers or shells the kit did not start is the user's: name them with pids and wait for the word (closing the editor
  on the user's computer does not end them: 12-18, servers of 12-14 still ran a day after their last window closed).
- watch.py judges only this machine's pids and Slurm jobs (`pid@host` lines, jobs' `host`); another machine's, and
  Slurm when it is not reachable here, wake as `away` lines; one with an unchanged message wakes again only after 2 h
  (it rides along with other wakes meanwhile). Codex / Claude session ids (`cxr`, `clr`) do not resume on
  another machine: start a new call from the brief.
- One PI at a time per project: the leaving session ends before the arriving one acts. Two machines on one shared
  checkout (a network disk) are still one PI; the other machine runs jobs only.
- Nothing durable waits for the move: `wrap.py` commits and pushes the records at every wake, so a container that disappears
  loses at most the last wake's.

## Context
- Read short outputs only: report.md, review_N.md, audit_N.md, verdict.json, scout lists, with `head` / `grep` on the
  lines needed, never `cat` of a whole file or log. Logs: only the last lines that confirm a stall, an eta or an end;
  code and diagnosis go to an executor (fix round) or the auditor.
- Packets: a fact goes into a packet once (never the same facts through HISTORY.md, an index and a PI summary); a
  call reads each file once and greps large records (the call helpers' prompt says so).
- The PI cannot run `/compact`; the session compacts itself when the context is full (.claude/settings.json:
  `CLAUDE_CODE_AUTO_COMPACT_WINDOW=400000`, for a session opened at the project root, from its next start).
- Records are current before every turn ends, and Now opens with seven short lines a summary loses: `Goal status` (per
  active goal: criterion met / not met, best result against the reference credited to what produced it, candidates
  closed since its last strategy review, what the next result must establish, the next authorized action or its
  blocker), `Plan` ("Portfolio"), `Method in use`, `Reply owed` (or none), `Running` (and what to do when each ends), `Next` (and why),
  `Ruled out` (with why); the Resume names a missing one (`NOW INCOMPLETE`).
- After a start or a compaction the hook prints the Resume, in this order and under 9,000 characters (a longer output
  reaches the model only as a 2 KB preview): Now, the active directives (rejections always, omitted ids named), the
  Queue, open runs, open decisions, the goal, the site and memory. No `# Resume` block above, or one that says entries
  were omitted -> the first action is `bash hooks/session-start.sh .`. `hourly.py` shows the hook's last runs.
- Numbers you report come from report.md / verdict.json, never from the summary.
- **Fewer calls per turn.** Every tool call re-reads the whole context: collect independent facts in
  one Bash call (label each part, keep each exit status visible) and batch independent record edits and launches once
  decided; never batch across a step whose command depends on an earlier result.
- **Short output.** Records change by small edits (Edit, appended lines), not by rewriting a file you have not
  changed; a fact is written once, in its one record, and Now, briefs and packets point to the file. Replies: a wake with
  nothing to decide has no text or one line; a result or decision at most 5 lines; the full summary only at the regular
  check; a user's question is answered first, in about 15 lines unless they ask for more; no narration between tool
  calls. In the files, hypotheses, alternatives, uncertainty and decisive tests are never cut short.

## Keeping up with the kit
The template publishes; the hourly script check brings this project up to date by script (`scripts/kit_sync.py --auto`).
- It runs every hour (at once when a new UPGRADING.md row is marked `URGENT`); the user asks for an update -> `python3 scripts/kit_sync.py` at once. CLAUDE.md lines
  it changed come once in your next wake (`KIT RULES`): they hold from then on.
- It replaces the kit files this project never changed, merges the ones it did, rebuilds CLAUDE.md with the `project:`
  fields kept, sets `Kit:`, and prints what is new. You copy nothing by hand and do not read UPGRADING.md.
- What needs you (a conflict, a row that asks for more than files) is in process/kit_todo.md, shown at every regular
  check: do it in that check, then delete its line.
- Never run the kit's own test suite (tests/): the template runs it before every push (user 12-20).
- `watch.py --lanes` prints `KIT BEHIND` only when no sync ran for 26 hours: run it and read its error.

## Problems with the kit itself
Report every kit gap at once: a kit file that misbehaves; a helper script, workaround or standing rule you are
about to add because the kit lacks it; a bottleneck a kit rule, prompt or script puts on the research (GPUs idle or
work waiting because of how the kit sequences steps, holds lanes, gathers wakes or routes calls; calls or rounds that
add nothing; a check that blocks valid work). `python scripts/issue.py report "title" --body-file f.md`: what happened,
the rule or file, the evidence (run ids, timestamps, time or GPU-hours lost) and the smallest fix; then work around it
locally. The template session answers with `fixed`; adopt it, then `python scripts/issue.py done <id>`.

## Research review (the project's own)
Three reviewers read this project's raw records blind and review the research itself (`prompts/review.md`, user 12-20): Codex astra medium,
Claude Opus medium and Gemini Neon medium when kit.json turns Gemini on (off by default since 12-20; it also sits out while its weekly quota left is
under 20 %); with two, the review says so and splits every item between them.
Each answers items 1 (the research: where the chain stands, whether the work in progress can win and be resolved, results nobody follows, one
new idea with its smallest test) and 6 (validity, the user's requests), plus one rotating item (process / models and roles / operation and usage).
- `scripts/review.py tick` (run by the hourly script check) starts it: at once when the kit first brings it, then every 6 hours (user 12-20; no
  plan, trial or result starts one), none while `process/review/pause` exists. You start nothing and write no packet; you never choose the
  reviewers or their items.
- `process/review/<id>/findings.md` lists the findings shuffled, authors hidden (`authors.json`). The hourly script check wakes you with `REVIEW <id>` (again after 12 h) until
  one decisions.jsonl row answers every finding: `{"review": "process/review/<id>", "taken": ["F1"], "not": {"F2": "why, with the file"}}`.
  A finding taken changes the next step; one not taken goes with your reason to `process/review/open.md`, which both plan authors and the
  referee read. A finding marked NOW (a fact on file shows the running step invalid) wakes you: check it in the files at once and handle it as
  any validity problem. Nothing else wakes you.
- The template session checks once a day, across projects, whether these reviews work (their findings against the raw records, what all
  reviewers missed); a point they missed comes back as a `[review input]` in the inbox, which review.py gives one reviewer in turn, after its own
  reading, to check in the records and answer by id (`inputs:`); answered inputs are closed by the script, others go to the next review. The PI
  does nothing with them. Ask for that check with `python scripts/issue.py report "[review request] <why>" --body-file f.md`.
