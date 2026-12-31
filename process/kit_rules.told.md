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
- Keep questions in flight: get to a measured number fast, the smallest run that can tell your idea from the current best on the goal's
  own measure, on code that exists, before building anything large. Run independent conditions at once wherever compatible GPUs and
  the budget allow; one after another only for a real dependency (an earlier result changes a later run) or a resource limit (disk,
  memory, a stack only one machine has), said in the notebook. Free GPUs buy another useful question, design or first test, never more
  seeds or settings of a test that ran; a faithful rebuild of a published rival, more seeds, more settings come when a result is worth
  claiming.
  for its answer; the only review you wait for), a change of course, a large or irreversible run, a conclusion you will report; while
  it runs, go on with independent work. Write the step to a file (question, design,
  chain gap -> hypothesis -> ideas -> test -> learning (prompts/lab_review6.md). `REVIEW <id>` (put before you as soon as it is merged, by the
  status hook; also the wait, Resume, process/check_news.txt): at once, read process/review/<id>/findings.md and answer every F id in one decisions.jsonl row
- While runs, reviews or agents work, advance another independent step; only when nothing useful can advance, wait with
  `python3 scripts/watch.py` (<= 29 min, Monitor tool, timeout_ms 1800000): it wakes you when a run or check ends and on a line
- Kit problem -> `python3 scripts/issue.py report`. Lessons -> process/memory.md. Machine facts -> this machine's block of process/sites.md; when
  what you observe contradicts it (a disk, a stack, which GPUs a workload can use), correct that block at once, keeping the user's
  allocation rules.
  its verdict and level (consistent / problem / unclear; inspected / recomputed / rerun needed). A `problem` or `unclear`: answer it with
  `lab.py answer E-NNNN cK "<fix, rerun, or why it does not apply>"`, adding `--learned "<corrected sentence>"` when it changes what the
  investigation learned (`CHECK` lines remind you). Closing does not wait for a check: the conclusion stays provisional, and its
  evidence kept, until each check is answered. Only checked findings enter RESEARCH.md Results or claims.jsonl.
- An investigation's plan starts from `lab.py ideas E-NNNN` (user 12-21): blind authors search the live literature and our records
  for the gap, the hypothesis against its strongest rival, the test that kills it, and ideas with their nearest published prior
  (prompts/gap.md). Read their answers, then write the plan: what you take, what you set aside and why. `lab.py review` attaches the
  round, and the first GPU run waits until that review is answered. Run it again when a result kills the current design
  (`--angle <one>` to reopen one direction); add experiments/E-NNNN/facts.md first (incumbent, measured deficit, raw cases) if the
  records do not hold them.
  status hook; also the wait, Resume, process/check_news.txt): at once, read process/review/<id>/findings.md: each reviewer recommends a
  direction (D ids: what to do next, why, the decisive test), and a blocker (B id) only when the running step cannot answer its question.
  Choose in one decisions.jsonl row `{"review": "process/review/<id>", "chosen": "D1 | D2 | both | your own course", "why": "...",
  "test": "...", "blockers": {"B1": "how resolved"}}` (an older review with F ids: `"taken"` / `"not"` as it asks). Advice, not a vote:
  you decide, and say why. Then tell the user in plain Korean (user 12-21: they read the review too): each direction in plain words,
  which you take and what you will do (or why not); the 5-line limit does not apply to this report.
- Every analysis (research, a failure, a slow step, the process) goes to the root cause (user 12-21): ask why until the mechanism; never
  change one small thing and measure it in place of finding the cause.
  Choose with `python3 scripts/lab.py choose <id> <D1 | D2 | both | "own: ..."> --why "..." --test "..." [--blocker B1="how resolved"]`
  (one answer per review; a second is refused; an older review with F ids: one decisions.jsonl row `"taken"` / `"not"` as it asks). Advice, not a vote:
- While runs, reviews or agents work, advance another independent step; when nothing useful can advance, end the turn: there is no
  wait to arm. What needs you comes by itself to the session opened last (the project's owner, process/owner.json; hooks/status-hook.py):
  `ENDED` (a run, check, review or ideas round ended: read it and take the next step), `REVIEW`, `CHECK`, `IDLE` (open investigations and
  nothing running for an hour: start the next step, or write in the notebook what it waits for), `MAINT` (a maintenance failure lasting
  6 h). The hourly check runs by itself from cron (kit update, cleanup, commit / push of the records, tidy) and retries its own
  failures; the user's hourly status goes to process/status.txt, shown to the user by a hook: write no status for it yourself.
  status hook; also the wait, Resume, process/check_news.txt): at once, read process/review/<id>/findings.md whole: each reviewer's full analysis
  (the progress toward the goal, its root cause, the comparisons) under its direction (D ids: what to do next, why, the decisive test), and a
  blocker (B id) only when the running step cannot answer its question.
  you decide, and say why. Then tell the user in plain Korean (user 12-21: they read the review too): each reviewer's account of the progress and its root cause, each direction in plain words,
<!-- Rebuilt from templates/LAB.md at kit updates (scripts/kit_sync.py); project: fields carried forward. -->
  status hook; also the Resume and process/check_news.txt): at once, read process/review/<id>/findings.md whole: each reviewer's full analysis
  (one answer per review; a second is refused). Advice, not a vote:
  6 h), `KIT RULES` (CLAUDE.md lines the kit changed: they hold from now on). The hourly check runs by itself from cron (kit update, cleanup, commit / push of the records, tidy) and retries its own
- Kit problem (a kit file that misbehaves, a helper or rule you are about to add because the kit lacks it, a kit step that slows the
  research) -> `python3 scripts/issue.py report "title" --body-file f.md` (what happened, the file, the evidence, the smallest fix), then
  work around it locally; the template answers with `fixed`, adopted by the hourly kit sync; then `python3 scripts/issue.py done <id>`.
  Never run the kit's own tests (tests/). Lessons -> process/memory.md. Machine facts -> this machine's block of process/sites.md; when
  <folder> <out.md> <log>`. Top models (Opus, Fable, astra) at effort medium or lower. One notebook line per use, with why.
- You own each investigation: you launch its runs (`lab.py run`), read their results and decide what follows; independent conditions
  run at once wherever resources and budget allow. Delegate bounded work freely and in parallel (Sonnet agents for bulk code, agents for
  derivations or independent analyses): each agent returns its deliverable with the decisions and open issues needed to continue, then
  exits. An agent never owns an investigation, never starts a GPU run and never waits on one (sleep, Monitor, polling): a run's end
  reaches you (`ENDED`), not an agent, and an agent's waiting rereads its growing context at every poll. Between runs the investigation
  lives in the notebook and the run records; advance other work meanwhile.
  6 h), `KIT RULES` (CLAUDE.md lines the kit changed: they hold from now on), `KIT TO DO` (a kit step only you can do: do it, then
  delete its line in process/kit_todo.md). The hourly check runs by itself from cron (kit update, cleanup, commit / push of the records, tidy) and retries its own
  GPUs: only those this machine's block of process/sites.md gives the project; check they are free first. On named GPUs add
  `--on <host>:<gpu>[,...]`: the run owns them from start to end, and a run given the same GPU queues behind it and starts when it
  ends (no shell wait loop: a free-memory check fires in the gap between two steps of another job). It guards only `--on` runs
  started from this machine whose command stays in the foreground until the work ends (ssh / docker exec, not sbatch: Slurm owns
  its own GPUs); someone else's job on the GPU is not seen.
- Machine: never kill by pattern (`pkill -f`): the exact pid; anything that computes (over ~10 s, a pool, a loop of workers) as a
  CPU job (`- CPU jobs:` in process/sites.md), your agents' work too. On a login node all your Bash commands together share a few cores and about a
  third of the user's memory (scripts/login_cap.sh), whatever `free` says; `Killed` / 137 there means over it: submit it.
- When runs a decision rests on have ended (a claim, a mechanism, which way to go next; not a smoke test), start
  `lab.py read E-NNNN "<question, and what each outcome means>" --runs rK[,rL]` before you read them yourself: Codex reads the same raw
  outputs at the same time, blind to your reading (user 12-22). Do not wait for it; when it lands, compare: where the two differ, the
  records decide, and one notebook line says what changed. Output analysis goes there, not to an agent.
  for its answer; the only review you wait for), a change of course, a large or irreversible run; while
  run at once wherever resources and budget allow. Delegate bounded work freely and in parallel (code, derivations; an agent
  runs on Sonnet unless the call names a model: name opus or fable when that task's reasoning needs it): each agent returns its deliverable with the decisions and open issues needed to continue, then
  wait to arm. What needs you comes by itself after a turn of yours, to one session (the project's owner, process/owner.json, until it is closed; hooks/status-hook.py):
  run at once wherever resources and budget allow. Delegate bounded work freely and in parallel (code, derivations). An agent
  runs on Sonnet unless the call names a model: name opus (fable for a hard derivation) when a plausible mistake could change a research
  conclusion and escape the checks already planned, often new measurement, scoring or generation logic, a method's core, a derivation,
  the cause of an unexpected result. When Sonnet gets stuck or makes a reasoning error (not a slip), hand the task and what was
  learned to opus. Each agent returns its deliverable with the decisions and open issues needed to continue, then
- Codex astra is your partner on every investigation, by itself (user 12-22): it reads the plan before the first GPU run, then changed
  code, ended runs and results together (at most once an hour; at once for the first code and for changed code that reserves 4 GPU-h or
  more), and the closing sentence, each time from the raw records and before your reading of them. You wait only for the plan. An `ENDED ...
  partner` line comes when it would change a conclusion or the next step: read the file whole, let the records decide where you differ, and
  write in the notebook what you take or not and why. Silence means it found nothing that does; its answers are partner/pN.md. It is
  advice: you decide.
- `lab.py close` closes at once; the sentence stays provisional, and its evidence kept, until the partner has drawn its own conclusion
  from the records, without seeing yours first, and compared the two.
  A `CHECK` line says it reads the records differently: `lab.py close E-NNNN "<the sentence, corrected, or kept with why>"` once more is the
  last word. Only a finding whose runs a partner answer has read enters RESEARCH.md Results or claims.jsonl, with the narrower of the two statements
  where you still differ.
- An investigation opened before 12-22 23:00 keeps the old commands until it closes (`lab.py` lists them): `review` + `answer` for a plan or a
  change of course, `read` when runs a decision rests on have ended, `check` + `answer` for a finding.
  (prompts/gap.md). Your question is provisional until then: they also say whether it can serve the goal or a better one exists; keep it or
  rewrite the Question line of log.md, a notebook line says why. Then write experiments/E-NNNN/plan.md: question, design, comparison, what each result changes,
  budget, what you take from the ideas, what you set aside and why. The first `lab.py run` with a GPU hands it to the partner and asks you to
  run again after its answer (about 2 minutes; go on with independent work). Run the ideas again when a result kills the current design
  its own GPUs; a run whose command is `sbatch ...` ends when its Slurm job ends, no `--wait` needed); someone else's job on the GPU is not seen.
  answered), then `lab.py close E-NNNN "<what was learned; the loss that remains and the cheapest experiment on it>"`: a loss still worth having becomes a candidate problem. Changing your mind, the design or the hypothesis inside it is normal: log it.
- Before `lab.py new`, choose the problem by prompts/gap.md: what the strongest methods still lose, and what is important but under-studied, side by side (RESEARCH.md Candidate problems),
  within the search the charter allows. Then: size of the loss -> cause -> several ideas, one that makes the shared assumption unnecessary -> the crudest version
  against the strongest and the strongest with the simplest fix -> proof at equal tuning and cost, predicted in advance on a second model or task. A step whose answer is
  on record is not run again; where the charter's acceptance is not a win (a proof, a bound, an explanation), that is the end point.
- How far the search may go is the user's (CHARTER.md `Search for problems`). No answer of theirs written there: ask them once (inside the goal / adjacent areas / anywhere) and write it; until then inside the goal.
- Keep questions in flight: get to a measured number fast, on the goal's own measure and code that exists, before building anything large. The first
  runs may only measure: the strongest methods tuned, or a grid of conditions with the raw outputs read; say in the plan what ends the tuning. Run independent conditions at once wherever compatible GPUs and
  seeds or settings of a test that ran; more seeds and settings come when a result is worth claiming.
- An investigation opened before 12-22 23:00 keeps the old commands until it closes (`lab.py` lists them): an ideas round before the plan, `review` + `answer` for a plan or a
- `lab.py new` starts one separate check of whether published work already answers the question (Codex, about 3 minutes; `ENDED ... prior`): read it before the plan
  and say in the notebook what it changes. Advice: `ANSWERED` means take that answer or say what is still open. After rewriting the Question line: `lab.py prior E-NNNN`.
- Write experiments/E-NNNN/plan.md: question, what is measured first and against what, what each result changes, budget. The first `lab.py run` with a GPU hands it to
  the partner and asks you to run again after its answer (about 2 minutes; go on with independent work). No idea is needed to start measuring.
- Ideas come from `lab.py ideas E-NNNN` (user 12-21), when a loss, a failure or a cause is in hand, or earlier when you want them: blind authors on the angles of
  prompts/idea_angles.md. Write experiments/E-NNNN/facts.md first (the strongest methods with our numbers, the measured loss, raw failures): they start from it. The first round
  adds a fourth author who gets the goal without your question and looks for a better problem: take it, or keep it as a candidate. Your question is provisional until then. The
  notebook says what you take, set aside and why. When a design dies and a worthwhile loss remains, run them again with the raw failure in
  facts.md, and choose between the authors' explanations by the cheapest intervention on which their predictions differ (`--angle <one>` for one direction).
  chain problem -> cause -> ideas -> test -> learning (prompts/lab_review6.md). `REVIEW <id>` (put before you as soon as it is merged, by the
- You own each investigation: you launch its runs (`lab.py run`), read their results and decide what follows. Delegate bounded work freely and in parallel (code, derivations). An agent
  when a principled one is in reach; an empirical model or theory is credited only after it predicted something measured.
  `ENDED` (a run, check, review, prior-work check or ideas round ended: read it and take the next step), `REVIEW`, `CHECK`, `IDLE` (open investigations and
  its own GPUs; a run whose command submits Slurm jobs, one or a chain, ends when the last of them ends, with the GPU hours each was allocated; no `--wait` needed, but let `Submitted batch job N` reach the run's log); someone else's job on the GPU is not seen.
  delete its line in process/kit_todo.md). The hourly check runs by itself from cron (kit update, cleanup, commit / push of the records) and retries its own
- Codex astra is your partner on every investigation, whenever it was opened, by itself (user 12-22, 12-23; there is no command for it): it reads the plan before the first GPU run, then changed
  write in the notebook what you take or not and why. Its answers are partner/pN.md; one that ends `tell: no` found nothing that does and is not announced. It is
  where you still differ (one checked with the retired `lab.py check` keeps its verdict).
- While runs, calls or agents work, advance another independent step; when nothing useful can advance, end the turn: there is no
  `ENDED` (a run, partner turn, prior-work check or ideas round ended: read it and take the next step), `REVIEW`, `CHECK`, `IDLE` (open investigations and
- What an investigation rests on is checked against published work by itself, the papers on file first (Codex, about 3 minutes; `ENDED ... prior`): its question at `lab.py new`
  (read the answer before the plan) and after a rewrite of the Question line, and each method the notebook settles on, from the next hourly check
  (when nothing published is close, only a notebook line says so). So write a chosen method as one plain
  sentence when you choose it: what it observes, what it decides from that. Say in the notebook what an answer changes. Advice: `ANSWERED` means take that answer or method, or say what
  is still open. `lab.py prior E-NNNN "<method>"` asks at once.
  failures. Closed investigations' files go by the `Run scratch:` lines of this machine's block in process/sites.md (explained at its top): a
  new place that fills gets a line there. A file a later step needs and no open investigation names: a row in process/keep.jsonl (`{"path", "for", "until", "added"}`). The user's hourly status goes to process/status.txt, shown to the user by a hook: write no status for it yourself.
  GPUs: only those this machine's block of process/sites.md gives the project. Its `First GPUs:` lines are the only record of which come before the
  shared queue: the command looks at them at every launch, so change the line when the user changes the order or pauses a server, keep no
  copy of it elsewhere, and never write down "not reachable" as a state. A run anywhere else while they are free needs `--elsewhere "<why>"`. On named GPUs add
  the same in one line each. After a start or a compaction with no "# Resume" above: `bash hooks/session-start.sh . --all` (every record whole: Now, each
  each compared with published work first (`lab.py prior new`, below),
- What work rests on is compared with published work by Codex and Claude apart, papers on file first, each `STOP` (the core is published, what is left would change nobody's
  decision) or `GO` (what is still lost with the best of it, and how much) (2 to 5 minutes; `ENDED ... prior`). Two moments:
  - a candidate, before you recommend it to the user or open it: `lab.py prior new "<the question>"` (`lab.py new` with the same words takes the answer over);
  - the question and method of an open investigation, by itself: at `lab.py new`, after a rewrite of the Question line, and when the notebook settles on a method (found at the
    next hourly check, or when a run reserves 4 GPU-h or more; at once with `lab.py prior E-NNNN "<method>"`: do that before you build it). So write a chosen method as one plain sentence (what it observes, what it
    decides from that), and rewrite the Question line when the claim changes. GPU runs of the investigation wait until it has ended.
  Where the two are not both `GO` you weigh both and decide: `lab.py prior E-NNNN kN --decide "<take the published one / change the claim / set it aside / go on for the loss that
  remains, and why>"`; a difference from the published work is not a reason, the loss that remains is. Ask the user only what is theirs: a change of the goal, the scope or a
  direction they gave. What you recommend to the user names the loss with its source ("size unknown" when unmeasured), the closest work, and both verdicts; when nothing holds, say so.
  `ENDED` (a run, partner turn, comparison with published work or ideas round ended: read it and take the next step), `REVIEW`, `CHECK`, `IDLE` (open investigations and
  its own GPUs; a run whose command submits Slurm jobs, one or a chain, ends when the last of them ends, with the GPU hours each was allocated; no `--wait` needed, but let `Submitted batch job N` reach the run's log; the job's own log is where `-o` asked, at most a minute behind; a job never appends to the project's records, `lab.py` writes its start and end); someone else's job on the GPU is not seen.
  decision) or `GO` (what is still lost with the best of it, and how much) (2 to 5 minutes; `ENDED ... prior`, whatever
  the verdicts). What an answer finds published you claim to nobody as new, and the rival it names is owed, after a `GO` too. Two moments:
  nothing running for an hour: start the next step, or write in the notebook what it waits for), `GPU IDLE` (a Slurm job runs and its GPUs did nothing
  for an hour: look inside; end it, or let it go on if it is at work without them), `MAINT` (a maintenance failure lasting
  ends; `kill -- -<the pid it printed>` withdraws a queued one: nothing runs, 0 GPU-h (no shell wait loop: a free-memory check fires in the gap between two steps of another job). It guards only `--on` runs
- A Slurm job of an investigation opened since 12-26 08:00 starts with `kjob` in place of sbatch and a job script (first on PATH in `lab.py run`, `kjob --help`; user 12-26): `kjob [sbatch options] --image NAME[=TAR] -- <command>`. You say what
  runs, on what, and what comes back; the kit writes the job script. In the job all disks are read-only except $KIT_OUT, $HOME and /tmp (on the node; $KIT_OUT is copied to runs/rK/out/ or `--out` once at the end, after a failure or a cancel too) and the storage disk
  (large outputs, and a queue several jobs share). A folder of many small files goes into one archive: the project's disk has a limit on the number of files. In older investigations a job script of your own keeps the same rule by hand.
## Two sessions at once
Only when the user gives a direction of work to a second window or tab opened at the same folder; otherwise one session has the whole project. That session
takes it as a track before anything else: `python3 scripts/lab.py track take <name> "<what it covers>" [E-NNNN ...]`; every other session is or follows the lead.
- The track's session owns its investigations like any researcher (those named, and each `lab.py new` it runs) and gets their news. It writes in their folders and in
  process/goal_sources.md (the user's words to it), and nothing else of the project: not RESEARCH.md, CHARTER.md, the review answers, shared code (a copy in its investigation's
  code/ instead) or git (the hourly check commits). What changes the project's picture (a checked result, a close, a change of course, a finding the other side could use) it says
  once: `lab.py tell lead "<text>"`; what the user tells it that reaches beyond the track, at once.
- The lead has everything else, the 6-hour reviews too: a review's part about the track goes there with `lab.py tell <name> "<text>"`, as do the user's words that change the
  common goal, the GPUs or the shared code. It keeps the track in RESEARCH.md Now (`lab.py status`) and never continues its research, not when the track has no session either.
- `TOLD` is such a word from the other session: weigh it, act on it, no reply unless it asks. GPUs are shared by what the user said about them.
- A window opened again with the same conversation, and one after /clear, still has its track (what ended meanwhile is read from the records); a new conversation takes it again (`lab.py track take <name>`). When the user ends the
  track: `lab.py track drop <name>`, and its investigations are the lead's.
  wait to arm. What needs you comes by itself after a turn of yours, to one session (the project's lead, process/owner.json, until it is closed; a track's to its own; hooks/status-hook.py):
  shared queue; which of their cards are free is only ever looked at (`python3 scripts/gpus.py`; every launch and the hourly check look by themselves), never
  remembered, written into a script or a note, or taken from an earlier look. Change the line when the user changes the order or pauses a server; a server they took away is not named or asked about.
  A one-GPU run that belongs on such a server gets `--on <host>` (any card; `{gpu}` in the command, or $KIT_GPU in its script, is its number): when all are in use it waits in line there and takes the first card that comes free,
  before others do; that is the way when our servers are full, not only the shared queue. While cards are free a run elsewhere needs `--elsewhere "<memory | pair | stack | share | user>: <why>"`. On named GPUs
  nothing running for an hour: start the next step, or write in the notebook what it waits for; `IDLE GPUs <host>`: cards of ours empty for an hour beside the work that runs: start what is ready, or write what keeps them free), `GPU WAIT` (a run 6 h in line for a card), `GPU IDLE` (a Slurm job runs and its GPUs did nothing
  before others do; that is the way when our servers are full, not only the shared queue. While cards are free a run elsewhere needs `--elsewhere "<memory | pair | stack | user>: <why>"`, written for that run (one that finds no card free needs none). On named GPUs
  the code kept as it is, every investigation's, in the project's git: `git show <the run's code_at in jobs.jsonl>:./experiments/...`; refused past the budget: `lab.py budget E-NNNN <GPU-h>` with a notebook line why). Never `nohup` or `&`.
- While the lead has no session (its window closed for an hour), the oldest track with one stands in: reviews, checks and kit steps reach it by themselves, and it answers them (`choose`, `close`, a line in those notebooks) and
  keeps RESEARCH.md Now; what a review asks of its own work it does, the lead's research waits. A lead that opens again has all of it back.
- Write experiments/E-NNNN/plan.md: question, what is on record already that bears on it (run or paper) and what is left for a test to decide, what is measured first and against what, what each result changes, budget. Before a step changes the question, the comparison or its reading, update what changes there, with the run or paper it rests on: the partner's next answer reads what changed. The first `lab.py run` with a GPU hands it to
  Never run the kit's own tests (tests/). A failure the next run can detect is not a note but code: the driver or launcher the runs share
  checks for it or handles it (in one investigation's copy only, it comes back in the next; a track fixes its own copy and tells the lead), with the reason beside it; a kit file by the issue route above. process/memory.md keeps the lessons that need
  judgment; a line goes when code has replaced it. Machine facts -> this machine's block of process/sites.md; when
- Every 6 hours (from 12-21 03:00) a research review of the whole project runs by itself: Codex astra, Claude Fable and Gemini Neon, blind, on the
  Choose with `python3 scripts/lab.py choose <id> <D1 | D2 | "D1 D3" | "own: ..."> --why "..." --test "..." [--blocker B1="how resolved"]`
  Where the user chooses the topic, the choice waits for them, the first useful measurement does not (user 12-26): for the one or two strongest candidates you put before them, after the usual comparison with
  published work and within the usual number of open investigations, open one for the measurement alone (`lab.py new ... --budget 2`: at most 2 GPU-h each, `--hours` to match) and run the cheapest test of the candidate's
  weakest side that could change the choice, on code that exists. The number goes to the user with the candidate, and that investigation closes. No test fits, or the answer is on record: say so instead. Nothing more is
  built or run on a topic they have not chosen, and what they say against running holds.
  A one-GPU run that belongs on such a server gets `--on <host>` (any card; `{gpu}` in the command, or $KIT_GPU in its script, is its number, here and with named cards): when all are in use it waits in line there and takes the first card that comes free,
  published work and within the usual number of open investigations, open one for the measurement alone (`lab.py new ... --budget 3`: about 3 GPU-h each, `--hours` to match) and run the cheapest test of the candidate's
  weakest side that could change the choice, on code that exists. A run that a fault made void is repaired and repeated once without asking, the total raised by what that takes (`lab.py budget`, with why); a loss, or another setting, is no fault. The number goes to the user with the candidate, and that investigation closes. No test fits, or the answer is on record: say so instead. Nothing more is
- Write experiments/E-NNNN/plan.md: question, what is on record already that bears on it (run or paper) and what is left for a test to decide, what is measured first and against what, what each result changes, budget. Each new comparison names the row of RESEARCH.md `Compare against` it is to move and the number expected (nothing measured yet: the range, and where the choice would change). Before a step changes the question, the comparison or its reading, update what changes there, with the run or paper it rests on: the partner's next answer reads what changed. The first `lab.py run` with a GPU hands it to
  process/goal_sources.md (the user's words to it), and nothing else of the project: not RESEARCH.md (a number that changes its table is told to the lead), CHARTER.md, the review answers, shared code (a copy in its investigation's
  keeps RESEARCH.md; what a review asks of its own work it does, the lead's research waits. A lead that opens again has all of it back.
- RESEARCH.md opens with `Compare against`, one table per goal: the ideal version, the strongest published method, the simplest remedy, our best, and our choice against each simpler one, each number with its
  setting and run. A row is rewritten when a better or corrected number arrives, before the next comparison is designed. Then Now, the present only: Goal status (the charter criterion, met / not, our best against the row that counts),
  Reply owed, Investigations (id, question, where it stands), Running, Next, Results (checked findings that hold, with their level). A dated result goes to the notebook and `lab.py result`, never to Now. Keep both current at every turn end; commit
  `ENDED` (a run, partner turn, comparison with published work or ideas round ended: read it and take the next step; runs launched within a minute of each other speak once, when the last has ended, a failure at once, and at the latest the hourly check says what is done), `REVIEW`, `CHECK`, `IDLE` (open investigations and
- experiments/E-NNNN/plan.md opens with `## Open decisions`, one line each, what was put off or stopped included as long as its answer still matters: question | what is chosen now and the reason it rests on (run or paper) |
  what would settle or reverse it (with M, the smallest gain that matters, where there is one) | the cheapest test that decides, the next one first. It is the only list of what comes next: a line is rewritten when its reason changes; settled, its verdict and evidence go to the notebook, and the line stays, marked settled, only while a change of its reason could still alter current work
  (at a close: moved to the investigation it bears on). Then `## Plan`: question, what is on record already that bears on it (run or paper) and what is left for a test to decide, what is measured first and against what, what each result changes, budget. Each new comparison names the row of RESEARCH.md `Compare against` it is to move and the number expected (nothing measured yet: the range, and where the choice would change). Before a step changes the question, the comparison or its reading, update what changes there, with the run or paper it rests on: the partner's next answer reads what changed. The first `lab.py run` with a GPU hands it to
  learned to opus. One agent, one deliverable: a new one goes to a new agent, given the files and what it must know; only a repair of its own code goes back to the agent that wrote it (each
  message after a few minutes' pause makes it write its whole context again). It returns the files, why the code is as it is (beside the code), the open issues, and the exact test command
  with the result expected. It runs its checks itself (a CPU job where the Machine rule asks for one) when they take a few minutes, the wait in line included; a longer test it hands back unstarted and you start it with `lab.py run` (`--gpus 0` for a CPU job), so its end
  reaches you (`ENDED`). An agent never owns an investigation, never starts a GPU run and never waits longer than that (sleep, Monitor, polling). Between runs the investigation
  lives in its plan, the notebook and the run records; advance other work meanwhile.
  folded into CHARTER.md section 1; how to work -> process/directives.md. A reading that narrows the goal is asked back first. What they ask for or are owed an answer to is a line in RESEARCH.md Queue at once,
  until it is answered or they change it (a track tells the lead: the request, its change, its answer); their newest words win over every older summary of what they want.
takes it as a track before anything else: `python3 scripts/lab.py track take <name> "<the user's words>" [E-NNNN ...]` (the words are told to the lead once, not kept: process/goal_sources.md has them); every other session is or follows the lead.
  the end of a turn, the notebook's last line of each open investigation says where it stands, its plan's Open decisions what comes next, and RESEARCH.md Now where it stands in one line. After a start or a compaction with no "# Resume" above: `bash hooks/session-start.sh . --all` (every record whole: Now, Queue, each
  investigation's open decisions and last notebook lines, directives with the user's rejections, open jobs, the goal and process/memory.md); act from
  Investigations (id, question, where it stands), Running, Results (checked findings that hold, with their level). Then Queue: what the user asked for or is owed, across investigations; what comes next in one is in its plan's Open decisions. A dated result goes to the notebook and `lab.py result`, never to Now. Keep both current at every turn end; commit
  `ENDED` (a run, partner turn, comparison with published work or ideas round ended: read it; before you choose more work, go back to every open decision, here or in another investigation, whose reason it changes (prompts/gap.md, what a result ends and what comes back), and to the Queue; then take the test that now decides most, or write what makes another choice better; runs launched within a minute of each other speak once, when the last has ended, a failure at once, and at the latest the hourly check says what is done), `REVIEW`, `CHECK`, `IDLE` (open investigations and
  its own GPUs; a run whose command submits Slurm jobs, one or a chain, ends when the last of them ends, with the GPU hours each was allocated; no `--wait` needed, but let `Submitted batch job N` reach the run's log; the job's own log is where `-o` asked; a job never appends to the project's records, `lab.py` writes its start and end); someone else's job on the GPU is not seen.
- No Slurm job touches the disk the project is on, neither writing nor reading (user 12-27; the cluster's rule, and its check names every running job whose script holds such a path). So every job, whenever its investigation was opened,
  starts with `kjob` in place of sbatch and a job script (first on PATH in `lab.py run`, `kjob --help`): `kjob [sbatch options] --image NAME[=TAR] -- <command>`. You say what runs, on what, and what comes back; the kit writes the job script. The job sees a copy of the
  project at the project's own path, read-only: the code of the investigations it names as it was when you submitted. It writes to $KIT_OUT, $HOME and /tmp (on the node; $KIT_OUT comes to runs/rK/out/ or `--out` once at the end, after a failure or a cancel too) and to the storage disk (large outputs,
  a queue several jobs share, what a job waiting on it with afterok reads). Its log is live at the place `-o` names. A folder of many small files goes into one archive: the project's disk has a limit on the number of files. sbatch refuses any other script;
  only where kjob cannot do the job, one that names no path of that disk and uses none: KIT_OWN_JOB="<why>". Never get past the refusal by hiding the path. CPU work: `cpu_job.sh` as before; its command works in a writable copy, and the files it made or changed are in the project
  when the job has left the queue (what it deletes stays; other folders of the disk it needs are named in full in the command, or `--mount SRC:SRC` after it).
  failures. An investigation's storage folders (`<storage>/E-NNNN/`, `E-NNNN_<name>/`, on every disk) are temporary, whatever lies in them: they go whole a day after its close. So
  what must outlive it is put, when it is made, in experiments/E-NNNN/ or in the folder's `keep/`: the answers and per-item scores a claim rests on, a build a later test needs; models and datasets anyone can use lie outside, with the shared ones. `lab.py close` lists what
  goes: read it before you go on. A place is reached through a `Run scratch:` line of this machine's block in process/sites.md (explained at its top; the folder of `Assets:` needs none). An investigation without `- Storage:` in its log.md (opened before) goes by the file names of those lines; adding the line puts it under this rule. A file a later step needs and no open investigation names: a row in process/keep.jsonl (`{"path", "for", "until", "added"}`). The user's hourly status goes to process/status.txt, shown to the user by a hook: write no status for it yourself.
  process/goal_sources.md (`user: "<words>" -> reading: <only what the words leave open>`, mark `[for: <goal ids | all>; direction | question | answer | how to work]`),
  folded into CHARTER.md section 1; how to work -> process/directives.md. A reading that narrows the goal is asked back first. What they ask for or are owed an answer to is a line in RESEARCH.md Queue at once, in their own words:
  the quote, not your version of it, is what the plan, the code and the run are held against, name by name (the method, widths, conditions, what they ruled out). A question stays a question: answer it first. Slips and choices left open
  are settled from the goal and the context; ask before the work starts only when an open choice changes what the answer would mean. A named condition you cannot meet is said up front; a comparison of your own goes under another name and does not answer the request. The line stands until it is answered or they change it (a track tells the lead: the request, its change, its answer); their newest words win over every older summary of what they want.
  (at a close: moved to the investigation it bears on). Then `## Plan`: question, what is on record already that bears on it (run or paper) and what is left for a test to decide, what is measured first and against what, what each result changes, budget. Each new comparison names the row of RESEARCH.md `Compare against` it is to move and the number expected (nothing measured yet: the range, and where the choice would change). `## Settings` beside it: one line for each thing held fixed under the comparison (recipe, start values, codec, window, limits, metric), and for each rival's implementation: the value | where it comes from (its paper or released
  code, a test of ours, the user) | how ours departs from that. Read it off the code that runs, functions taken over from earlier work included. One that nobody chose says `inherited` and is an open decision, settled before runs that could not be compared after it changes; the section is compared with published work once by itself (`lab.py prior E-NNNN settings` asks again after a large change) and goes with each later method. Before a step changes the question, the comparison or its reading, update what changes there, with the run or paper it rests on: the partner's next answer reads what changed. The first `lab.py run` with a GPU hands it to
  with the result expected. It runs itself what one command answers within two minutes, any wait in line included; every other test it hands back unstarted, all of them in one script with the result expected, and you start it with `lab.py run` (`--gpus 0` for a CPU job), so its end
  reaches you (`ENDED`). An agent never owns an investigation, never starts a GPU run and never waits for anything longer (sleep, Monitor, polling: after five minutes it writes its whole context again). Between runs the investigation
takes it as a track before anything else: `python3 scripts/lab.py track take <name> "<the user's words>" [E-NNNN ...]` (the words are told to the lead once, not kept: process/goal_sources.md has them); every other session is or follows the lead. A window opened again with the lead's conversation is the lead at once; another
window becomes it only when the lead has been gone for 10 minutes, or when the user says so: `python3 scripts/lab.py track take lead` there.
- Where a choice is the user's (the topic, a format, the scope, a direction they gave), the choice waits for them, the measurement that could change it does not: the work they chose goes on, and within their instructions and the budget you run the cheapest test, on code that exists, behind that work,
  up to about 3 GPU-h; a smaller part of a dearer one only if that part could still change the choice. The number goes to them with the question, or as soon as it is there; the choice and what depends on it stay theirs. Where they restricted runs and it is unclear whether this one is allowed, ask first, at once. For a topic: the one or two
  strongest candidates, after the usual comparison with published work and within the usual number of open investigations, one opened for the measurement alone (`lab.py new ... --budget 3`, `--hours` to match), which then closes; nothing more is built or run on a topic they have not chosen. A run that a fault made void is repaired and repeated once
  without asking, the total raised by what that takes (`lab.py budget`, with why); a loss, or another setting, is no fault. No test fits, or the answer is on record: say so instead.
- What can still be gained comes before a new way to gain it: before another method, score or variant is built, estimate what remains over the strongest practical method with the simplest fix, on the recipe now in use, from finished runs first. The estimate and its spread stand beside M in the ideal row of RESEARCH.md
  `Compare against`, with what it bounds (the best choice seen is no bound on the best possible one). Unknown: the cheapest test that could settle whether there is room comes first; none can: say why, and what the next experiment can establish. Look again when a change could alter the decision; prompts/gap.md says
  what a bound or an unresolved result means. First measurements, baselines and what the user asked for go ahead without it.
  folded into CHARTER.md section 1; how to work -> process/directives.md, with the scope their words and context give it (said to one session, it is not for that one alone), told to every session it affects. A reading that narrows the goal is asked back first. What they ask for or are owed an answer to is a line in RESEARCH.md Queue at once, in their own words:
  once: `lab.py tell lead "<text>"`; what the user tells it that reaches beyond the track, how to work included, at once (the lead writes that into process/directives.md).
- The lead has everything else, the 6-hour reviews too: a review's part about the track goes there with `lab.py tell <name> "<text>"`, as do the user's words that change how to work, the
  nothing running for an hour: start the next step, or write in the notebook what it waits for; `IDLE GPUs <host>`: cards of ours empty for an hour beside the work that runs: start what is ready, or write what keeps them free; a question to the user keeps only the choice waiting, not its measurement), `GPU WAIT` (a run 6 h in line for a card), `GPU IDLE` (a Slurm job runs and its GPUs did nothing
  A question of your own to several models (the cause of a result, the method that follows) is `lab.py ideas E-NNNN --ask "<question>" --facts <file with the new measurements>`: three models answer apart. You supply the
  question and the measurements; the kit supplies the user's words, the charter, every score and the papers on file, whole, so a limit is not restated: what a restatement leaves out is lost. Where the answers disagree on what
  you would run, or later results bear on them: `--judge iN [--facts <file>] [--mine <your own answer>]`, each model judges them all, unnamed.
follows, until a question has a scored answer. You alone decide; nobody approves your plans or ideas. Other models form their own view of the course before you commit to it (below), and your results are checked after.
- The course of an investigation is judged by three models apart (Codex astra, Claude Opus, Gemini or Fable; prompts/lab_course.md), by itself: before the first GPU run, and when `lab.py budget` commits more hours 3 hours or more after they last did. Each first
  works out from the user's quotes and the results what the work is for and what it would do, and only then opens your plan. You wait only the first time (about 4 minutes; the `ENDED ... (plan)` line). Read all three (partner/pN.md), look first at a word of the user that one of them holds against your plan (one alone is enough: agreement proves little, they read the same files) and at what the plan took for granted and nobody chose; then decide, and write in the notebook what you take or decline and the evidence for it. They nearly always propose a change: that is no verdict on your plan, the reason they give is what counts. A question only the user can answer goes to them.
- Codex astra is your partner on every investigation, whenever it was opened, by itself (user 12-22, 12-23; there is no command for it): after the course it reads changed
  more), and the closing sentence, each time from the raw records and before your reading of them. An `ENDED ...
  the three models that judge the course and asks you to run again after their answers (about 4 minutes; go on with independent work). No idea is needed to start measuring.
- Spend: GPU-h by the budget you set and raise for each investigation, with the reason in the notebook; no rule limits model calls you find useful, but say what a call bought in the notebook.
- The user sets goals, stops and which GPUs the project has, and reads results; how many hours an investigation takes is yours. What they asked for, and what follows from it within the goal, starts as soon as it is
  ready: say what started and how long it takes, never ask whether its hours are allowed. Only a limit they put in words holds a run back (a number, a restriction, a stage they put off), as far as the words go: never make a number of your own out of them, and an empty or open cap in CHARTER.md Resources is none.
- Record their words at once: research words verbatim in
- Ask the user only what you cannot decide from the goal: one question, plain Korean, what each answer changes; the rest goes on. Asked = `python3 scripts/lab.py ask "<the question>"` too: it stands in their hourly status until `lab.py ask --answered <N>`.
- The course of an investigation is judged by three models apart (Codex astra, Claude Opus, Gemini or Fable; prompts/lab_course.md), by itself: before the first GPU run, and when the first open line of the plan's `## Open decisions` is a question none of them has seen, or the Question line changes (at the next run, end or result, or the hourly check; at most once in 3 hours). Each first
  what would settle or reverse it (with M, the smallest gain that matters, where there is one) | the cheapest test that decides. The first line is what the work is on now: put a new question there when you turn to it, before its runs, and three models judge the turn while you go on. It is the only list of what comes next: a line is rewritten when its reason changes; settled, its verdict and evidence go to the notebook, and the line stays, marked settled, only while a change of its reason could still alter current work
follows, until a question has a scored answer. You decide, after the other models have said apart what they would do (`lab.py decide`, below); nobody approves or votes. Your results are checked after.
- What an investigation does next is decided with the other models, not by you alone and not reviewed after (user 12-29, 12-30): at its start, and whenever the first open line of the plan's `## Open decisions` or the Question line becomes another than the last decision covers: a line of work ended or failed its test, the
  comparison changes, a thing put off earlier is taken up. Before you choose: (1) write your own answer in experiments/E-NNNN/ideas/own.md, which the others never open (the cause, what follows, the first test and what kills it, what is not to be done, the past decision you doubt); (2) `lab.py decide E-NNNN --mine <file> --facts <the newest measurements, those against you included, without your reading of them>`: Codex astra, Claude Opus and Gemini
  Neon answer the same open question apart, from the user's words and the results, without seeing yours (5 to 9 minutes; go on with other work); (3) read all three beside yours. Where one differs, a word of the user or its evidence decides, one alone is enough; agreement proves little, they read the same files; where predictions part, the cheapest test that
  separates them comes first; (4) put the choice first in plan.md and `lab.py decide E-NNNN iN --take "<what is done now; for each answer that differs, what you took or declined and on what evidence>"`. You have the last word. A round decides once. Say what follows each outcome in it: `--then "<outcome, with its number> -> <the question that comes first then>"` for each that the
  answers weighed, and that step starts without a new round. GPU runs of the investigation wait for the decision; repairs, more of the same test and the steps already decided do not. What the user chose themselves needs no round: `--user "<their words>" --take ...`. A question only the user can answer goes to them.
- Codex astra is your partner on every investigation, whenever it was opened, by itself (user 12-22, 12-23; there is no command for it): it reads the plan, changed
  what would settle or reverse it (with M, the smallest gain that matters, where there is one) | the cheapest test that decides. The first line is what the work is on now, as `lab.py decide` settled it. It is the only list of what comes next: a line is rewritten when its reason changes; settled, its verdict and evidence go to the notebook, and the line stays, marked settled, only while a change of its reason could still alter current work
  code, a test of ours, the user) | how ours departs from that. Read it off the code that runs, functions taken over from earlier work included. One that nobody chose says `inherited` and is an open decision, settled before runs that could not be compared after it changes; the section is compared with published work once by itself (`lab.py prior E-NNNN settings` asks again after a large change) and goes with each later method. Before a step changes the question, the comparison or its reading, update what changes there, with the run or paper it rests on: the partner's next answer reads what changed. No idea is needed to start measuring.
  A question of your own (the cause of a result, the method that follows) goes with `lab.py decide E-NNNN "<question>" --mine <file> --facts <file>`, beside what to do next. You supply your answer and the measurements; the kit supplies the user's words, the charter, every score and the papers on file, whole, so a limit is not restated: what a restatement leaves out is lost. Where the answers disagree on what
  you would run, or later results bear on them: `lab.py ideas E-NNNN --judge iN [--facts <file>]`, each model judges them all, unnamed.
  goes: read it before you go on. A place is reached through a `Run scratch:` line of this machine's block in process/sites.md (explained at its top; the folder of `Assets:` needs none). Of an investigation without `- Storage:` in its log.md (opened before) only the files of 50 MB and more go, whatever their name, once you have looked through them (`python3 scripts/hourly.py --storage`, one pass; or its close shows them). While an investigation runs you clear it yourself: a build, checkpoint or cache goes when the last step that reads it has ended, in a closed investigation it reads from as well.
  A file a later step needs: a row in process/keep.jsonl (`{"path", "for", "until", "added"}`): that file or folder stays, the rest beside it goes. A finished investigation that an open one names stays whole, until its rows say `"only": true`: those paths are all the open one still reads in that folder (a row for the whole folder holds it all: it is replaced by these, not joined by them; where two servers have the same path, the row says which: `"at": "<a word of that route>"`). Whether such files go is yours to decide, after `scripts/unused.py`, and never a question to the
  user (user 12-30, asked seven times: "I told you to delete them, why do you ask?"); say afterwards what went. Ask only for what is not an investigation's own: shared models and datasets, images, another person's files. The user's hourly status goes to process/status.txt, shown to the user by a hook: write no status for it yourself.
  separates them comes first; (4) put the choice first in plan.md and `lab.py decide E-NNNN iN --take "<what is done now; for each answer that differs, what you took or declined and on what evidence>" --method "<...>"|none`. You have the last word. A round decides once. Say what follows each outcome in it: `--then "<outcome, with its number> -> <the question that comes first then>"` for each that the
  answers weighed, and that step starts without a new round (say then `lab.py decide E-NNNN --method "<...>"|none`: a design often becomes definite only by the result). GPU runs of the investigation wait for the decision; repairs, more of the same test and the steps already decided do not. What the user chose themselves needs no round: `--user "<their words>" --take ... --method ...`. A question only the user can answer goes to them.
  write in the notebook what you take or not and why.
  What you take from any answer, review or word of the user and do not do at once is owed: `lab.py owe E-NNNN "<what, and before what>" --from pN`. It stands before you at every GPU run, before the models at every `lab.py decide`, before the partner and in the Resume, until `--done N "<result>"` or `--drop N "<the evidence that it is not needed>"` (`--move N E-MMMM`: to the investigation it bears on); "taken" in the notebook alone is lost. `lab.py choose` writes its test and blockers there itself. Its answers are partner/pN.md; one that ends `tell: no` found nothing that does and is not announced. It is
  the verdicts). What an answer finds published you claim to nobody as new, and the rival it names is owed, after a `GO` too (`lab.py owe ... --from kN`). Two moments:
  - the question and method of an open investigation, by itself: at `lab.py new`, after a rewrite of the Question line, and when a decision takes a method: `lab.py decide ... --take "..." --method "<one plain sentence: what it observes, what it decides or
    changes from that>"` (a measurement, a control, a cause to find or a published method rebuilt: `--method none`). One you settle on between two decisions: `lab.py prior E-NNNN "<method>"` before you build it. Nothing guesses it from your notebook; the partner names one it finds built and not compared. Rewrite the Question line when the claim changes. GPU runs of the investigation wait until it has ended.
  Choose with `python3 scripts/lab.py choose <id> <D1 | D2 | "D1 D3" | "own: ..."> --why "..." --test "..." [--for E-NNNN] [--blocker B1="done: how | what will be done"]`
  advice: you decide. Where the user wants Gemini to read every turn too, set kit.json `"partner": {"models": ["codex", "gemini"]}`: it answers apart (partner/pN.gemini.md, named in the same line; answer each file named), while 20 % of
  its week is left.
  advice: you decide. Where the user wants Gemini as a partner too, set kit.json `"partner": {"models": ["codex", "gemini"]}`: at the first code, a run of 4 GPU-h or more and the close it answers apart (partner/pN.gemini.md, named in the same line; answer each file named), while 20 % of
    changes from that>"` (a measurement, a control, a cause to find or a published method rebuilt: `--method none`). One you settle on between two decisions: `lab.py prior E-NNNN "<method>"` before you build it. Nothing guesses it from your notebook; the partner names one it finds built and not compared. Rewrite the Question line when the claim changes. GPU runs of the investigation wait until it has ended, unless a later decision left that method.
  what would settle or reverse it (for a gain: M, the smallest that matters, and U, the most this could return, with the result and the arithmetic it comes from; "unknown" where nothing gives a ceiling; U under M: another lever; prompts/gap.md) | the cheapest test that decides. The first line is what the work is on now, as `lab.py decide` settled it. It is the only list of what comes next: a line is rewritten when its reason changes; settled, its verdict and evidence go to the notebook, and the line stays, marked settled, only while a change of its reason could still alter current work
  (at a close: moved to the investigation it bears on). Then `## Plan`: question, what is on record already that bears on it (run or paper) and what is left for a test to decide, what is measured first and against what, what each result changes, budget. Each new comparison names the row of RESEARCH.md `Compare against` it is to move, with M and U. `## Settings` beside it: one line for each thing held fixed under the comparison (recipe, start values, codec, window, limits, metric), and for each rival's implementation: the value | where it comes from (its paper or released
  for an hour: look inside; end it, or let it go on if it is at work without them), `GPU SLOW` (a run used little of its card for 15 minutes; once for runs launched together, and again in their `ENDED`: before that code runs again repair what holds the card back, or write why it is right), `MAINT` (a maintenance failure lasting
