# ai-research-loop-template

**A GitHub template for an evidence-driven research loop run by two independent AI agents (Claude × Codex).**
The two models independently find problems and form hypotheses, blind-review each other's work, and pick the next step
by fixed rules. The loop is tuned to **kill bad ideas early** rather than to generate many ideas.
Only Claude writes and runs code; Codex audits. The human (PI) writes the charter and answers only when a human
decision is genuinely needed.

The engine lives in the `rloop/` folder (*research loop*): the orchestrator code, the prompts, and the rulebook ([rloop/PROCESS.md](rloop/PROCESS.md)).
You run it with `python -m rloop ...` from the repository root. It is not a separate package — every project gets its
own copy and can change it freely.

## How to use
1. Mark this repository as a template on GitHub (Settings → Template repository).
2. For each research project, click **Use this template** to create a new repository. That repository is the whole
   project: engine (`rloop/`), prompts, rules and data all live in it, and each project edits them freely.
3. In the project repository:
   ```bash
   pip install -r requirements.txt                 # only PyYAML (Python 3.10+)
   git switch -c rloop/<charter-name>                 # run the loop on a work branch
   # fill in CHARTER.md, context/, STATE.yaml (budget), rloop.json (executor/git/notify)
   python -m rloop cycle --max-iters 1
   python -m rloop status
   ```
Later changes to the template do not flow into existing projects. The template is a starting point and an operating
guide for new projects.

```
CHARTER ─► S0 Calibrate ─► S2 Problem ─► S3 Hypothesis ─► S1 Diagnose ─► S7 Execute ─► S8 Analyze ─┐
                             ▲                                                                       │
                             └─── S4 Solution ◄─ (supported) ─ S5 Adversarial ─► S6 PoC prereg ─► S7 ┘
think/design stage: A independent work → B blind cross-review → C alternating synthesis + faithfulness check → D independent votes + rules
exec stage:         Claude runs (measured via the job command) → Codex audits → fix and re-audit on failure → prereg hash check → D
```

## Repository layout
```
CHARTER.md  STATE.yaml  rloop.json   ← written by the human: goal, budget, settings
context/                                 ← raw material from the human: failures, anomalies, logs, paper notes
knowledge/                               ← accumulated memory: claims.jsonl, graveyard.jsonl, literature/
iterations/NNNN-Sx/                      ← raw record of each step: prompts, both outputs, reviews, synthesis, votes, decision.yaml
experiments/E-NNNN/                      ← prereg (locked), code, results (raw + jobs.jsonl), audit
process/                                 ← directives (PI instructions), CHANGELOG, ROADMAP, retros, metrics.jsonl, report.html (local)
ESCALATIONS.md                           ← items raised to the human
RESEARCH.md                              ← plain-language research overview, rewritten by the S3/S4/S8 syntheses
HISTORY.md                               ← one screen, rewritten every iteration: needs you · where we are · live ideas · next · chapters
history/                                 ← chapters.md (iterations by chapter + briefs) · ideas.md (one graph per problem) · records.md
rloop/                               ← engine code + prompts/ + PROCESS.md + config.default.json
examples/toy-multitask/                  ← CPU-only example for the first run with the real CLIs
tests/                                   ← unit tests, smoke test, fake CLIs
```

## Commands (`python -m rloop ...` from the repository root)
| Command | |
|---|---|
| `cycle [--max-iters N]` / `step` | run until a human is needed or N iterations finish / run one phase |
| `status` · `config` | state and budget (GPU-h, API $, tokens, agent time) · effective settings |
| `resolve "<directive>" [--next Sx]` | clear escalations, append the directive to `process/directives.md` |
| `job [--exp E] [--gpus N] -- CMD` | run an experiment (local or SLURM `sbatch --wait`) and record measured GPU-h |
| `retro [--last N]` | independent process retros by both models (also runs automatically every `retro_every` iterations) |
| `roadmap list` · `signals` · `implement ID` | deferred tooling · the numbers its triggers use · build an approved item (committed only if tests + review pass) |
| `history [--stage Sx] [--issues] [--last N]` · `show N [--full] [--doc NAME]` · `diff A B` · `report [--open]` | previous attempts (see below) |
| `verify` · `validate` | re-verify citations · check the ledger and prereg locks |
| `--root DIR` · `--mock` | run another project folder (e.g. the toy example) · test the pipeline without model calls |

## Reading the research (written for you)
**Everything is written for an outsider.** The reader the prompts target is a capable ML researcher who has not
followed the project (a labmate, your advisor, or you months later). Every answer, review, synthesis,
preregistration, execution report, audit and retro starts with a short summary, explains each ID and abbreviation
the first time it appears ("C-0007 (rank-1 bottleneck in the task-B head)"), gives numbers with units, baselines and
seeds, and restates points instead of pointing ("A's point 3"). Ledger text — claim statements, predictions,
graveyard reasons, vote reasons, audit findings — must make sense on its own months later. Reviews list unclear
passages, and the faithfulness check **rejects** a synthesis whose body or new ledger entries an outsider could not
follow. Evidence tags (`[INFER]`, `[SPEC]` …) stay, at the end of the sentence they qualify.
(Rules: "Writing so others can understand" in [rloop/prompts/_common.md](rloop/prompts/_common.md).)

On top of that, two kinds of text are written for the PI to read instead of the working documents:

| Text | Written by | When |
|---|---|---|
| **Brief** (`iterations/NNNN-Sx/brief.md`): question · result · why we think so (and how strongly) · what would prove it wrong · disagreements · next step and cost | the synthesizer; in S0/S7 the executor (facts only), with the audit result appended by the engine | every iteration |
| **Research overview** (`RESEARCH.md`): problem · what is established · current hypotheses · tried and dropped · open questions | the synthesizer, replacing the previous version; the engine appends the authoritative claim table from the ledger | S3, S4, S8 syntheses |

Extra rules for both: no tags, JSON or A/B labels, and the strength of support said in words. The other model's faithfulness check **rejects** a brief or overview that is
unreadable or states anything more strongly than the evidence — the same rule that guards the ledger.

Everything is written in English by default. `"human_language"` in `rloop.json` (e.g. `"ko"`) switches only the
PI-facing text — briefs, the overview, vote reasons and the status pages — to another language; the analysis
between the two models stays in English.
Briefs head HISTORY.md, `python -m rloop show N`, and each iteration in the HTML report (whose first tab shows the
overview); hover a claim ID in the report to see its statement.

## Idea engine and experiment engine
Thinking and running are separate, connected by a first-in-first-out **experiment queue**:

```
Idea engine (model calls, no GPU)                           Experiment engine (Claude runs, Codex audits)
S2 gaps -> S3 hypotheses -> S5 adversarial -> S1/S6 design  ->  [ E-0012 | E-0013 | E-0014 ]  ->  run, audit, PoC page
      ^                                                                                              |
      +----------------------- S8 analyzes every result in its inbox, cancels pointless tickets <-----+
```

- **More checking before running.** An S1/S6 synthesis may preregister up to 3 experiments (`experiments.max_tickets_per_synthesis`);
  the other model's faithfulness check is the admission review (runnable, predictions block, budget). Each becomes a
  ticket; `- Depends on: E-xxxx` makes one wait for another's result.
- **The idea engine does not wait.** While experiments run it keeps finding gaps, pruning hypotheses and designing;
  it pauses (no model calls) only when it would design more experiments into a full queue (`experiments.backlog_max`)
  or when it is at S8 waiting for its own results.
- **FIFO, nobody reorders.** Tickets run in arrival order as executor slots free up (`threads.exec_slots`). Before a run,
  if a target claim's status changed since preregistration, Codex decides in one call whether it is still worth running.
- **Results feed new ideas.** Each result lands in the inbox of the thread that asked for it; that thread's S8 analyzes
  all of them together, updates the ledger, and may cancel queued tickets that became pointless (applied only if the
  other model approves the synthesis). The PI can cancel too: `python -m rloop queue cancel E-0014 "reason"`.
- `python -m rloop queue` lists it; HISTORY.md shows running / ready / waiting / awaiting-analysis tickets.

## Parallel research threads (a queue, managed by the models)
Ideas do not wait in line behind each other. When the two voters `split` a problem or hypothesis off, it gets its
own **thread** — its own stage machine (a problem starts at S3, a hypothesis at S1), its own experiment — and every
active thread advances at the same time through one work queue. There is no cap on threads; what is limited are the
real resources, and those are queues ordered by priority:

| Resource | Setting | Default |
|---|---|---|
| Experiments running at once (GPUs / executor) | `threads.exec_slots` | 1 for a local executor, 4 for SLURM |
| Model calls at once per CLI (rate limits) | `threads.max_concurrent_calls` | 4 for Claude, 4 for Codex |

How the models manage the queue:
- **Every decision** sets its thread's `priority` (high / normal / low) — applied when both voters agree — and may
  `split` new threads off.
- **Every `threads.coordinate_every` decisions** (default 5), both models independently review all threads (their
  progress, last briefs, RESEARCH.md) and propose priority / pause / resume / stop for each; only identical proposals
  are applied (`process/queue/iterNNNN/`). `main` can't be stopped this way.
- **You** can override any time: `python -m rloop thread pause|resume|stop T02`, `python -m rloop thread priority T02 high`.

Threads share the ledger, graveyard, literature, budget and escalations (writes are serialized). If two syntheses run
at once, the claims one adds are renumbered at apply time so ids stay unique and consecutive. `python -m rloop status`
lists the threads; HISTORY.md and the report show each thread's running loop inside its research-thread card, and the
timeline tags iterations with their thread (`0012-T02-S7`).

## Following the flow of ideas
Reading depth is layered so that more iterations never mean a longer first page:
**HISTORY.md (one screen) → chapter (one digest) → iteration brief → full documents.**
`HISTORY.md` shows what needs you, then one card per **research thread** — a gap found in the context and what grew
from it: `Gap → Key hypothesis → Test → PoC → Result`, each step marked done / in progress / not started, with the
single most important item per step (the gap and its source file, the key hypothesis with its ledger status and how
its competitors fared, the experiment that decided it, the PoC and its run). The thread being worked on is first;
finished or dropped threads fold into one line. The S3/S4/S8 syntheses name the key hypothesis and solution per
problem (`threads` block → `knowledge/threads.json`); the engine keeps only ids of the right kind and always shows
their status from the ledger. Below the threads: where the project stands (latest digest), the next step with both
models' reasons, and the latest chapters. Iterations are grouped into chapters (one per digest, titled by it) in
`history/chapters.md` and in the report's timeline (older chapters collapsed). Ideas are labelled by a short `title`
(≤ 8 words, written with each claim) instead of the full statement; `history/ideas.md` and the report's *Flow* tab
draw **one small graph per problem** with dropped and refuted branches folded into a single node (the report has
a "live only" switch and a focus mode: click an idea to see only its chain).

All of these are rebuilt every iteration:

| View | What it answers | Source |
|---|---|---|
| **How the ideas connect** (per-problem Mermaid graphs + lists in `history/ideas.md`, *Flow* tab in the report) | observation → problem → hypothesis → solution, the experiments that tested each (with audit result), and why dropped ideas died | claim `parents`, experiments' target claims and evidence, graveyard — no model call |
| **Hypothesis board** | where each hypothesis / solution stands now: proposed · testing · supported · refuted · dropped | the ledger |
| **What changed** column (HISTORY timeline, report, `python -m rloop history`) | one line per iteration on how understanding moved, so the timeline reads as a story | first line of each checked brief |
| **Digest** (`process/digests/iterNNNN.md`, top of HISTORY.md and the report) | every `digest_every` iterations (default 5): what was tried, learned, dropped, which way the plan turned, what needs you | one model call, summarizing only the checked briefs since the last digest |

`python -m rloop flow` prints the latest digest, the idea tree, the board and the change line per iteration in the
terminal; `python -m rloop digest` writes a digest now. Set `"digest_every": 0` to turn digests off.

## Understanding one PoC (figures, no extra model calls)
Every experiment gets a one-page explanation, `experiments/E-NNNN/poc.md` (rendered on GitHub, and in the report's
Experiments tab), built from pieces produced inside calls that happen anyway:

| Figure | Made by | When |
|---|---|---|
| **What the idea changes** — a small Mermaid diagram (`concept.mmd`) | the synthesizer (`concept` block), checked by the other model | S1/S6 synthesis |
| **Prediction vs result** — per-seed dots, group means, the preregistered threshold, met / not met | the engine, from the prereg's `predictions` block and `results/metrics.json` | after the audit |
| **Figures from the run** (≤ 3, e.g. curves, the mechanism measurement), each with a caption and "how to read" | Claude, by script from the raw results, listed in `results/figures.yaml`; Codex audits them against the raw data (a misleading figure is blocking) | while running the experiment |

The page also lists the claims tested and the alternatives ruled out on the way. HISTORY.md links each thread's
test / PoC to its page.

## Model usage (Claude and Codex)
Every model call is recorded in `process/metrics.jsonl` with its tokens (input, of which cached, and output), agent
time, and what it worked for: iteration, loop, stage, step (independent answer / review / synthesis / vote / exec /
audit / …) and experiment. Usage comes first; ≈$ is only an API-equivalent estimate (subscriptions are not billed per
call): Claude's from the CLI, Codex's only if you set `pricing.codex` (USD per million tokens) in `rloop.json`.

| Where | What |
|---|---|
| HISTORY.md | last 5 hours · last 7 days · total, per model; a usage row in each research-thread table |
| `experiments/E-NNNN/poc.md` | the calls that ran and audited it, and the iteration that designed it |
| report → **Usage** tab | by engine (idea / experiment / upkeep), research thread, experiment (design vs run), stage, step, loop, day |
| `python -m rloop usage --by engine\|research\|experiment\|stage\|phase\|thread\|day` | the same in the terminal |

## Models, effort and lean inputs (keeping model usage down)
Each job gets one tier and effort, applied to **both** models so they always work at the same level (top = Claude
`opus` / Codex `gpt-6.2-astra`, standard = `sonnet` / `gpt-6.2-sol`, light = `haiku` / `gpt-6-luna`;
`rloop/models.py`, see them with `python -m rloop models`):

| Job | Tier · effort |
|---|---|
| Independent answers in the judgement stages S3/S5/S8 | top · high |
| Cross reviews and syntheses in S3/S5/S8 · faithfulness checks in S1/S6 (queue admission) and S8 | top · medium |
| Independent answers in S1/S6 (experiment design) | top · medium |
| Answers, reviews, syntheses in S2/S4 · reviews and syntheses in S1/S6 | standard · high |
| Other faithfulness checks · queue review | standard · medium |
| Round-2 votes · digest | standard · low |
| Format repair | light · low |
| Run the experiment (Claude) / fix rounds | top · medium / high |
| Audit (Codex) / pre-run check (Codex) | top · medium / standard · low |
| Retro | top · high |

Fewer calls per iteration: each model **cross-reviews** only the other's answer (the synthesizer still sees both,
anonymized as A/B); round-1 **votes are written at the end of the synthesis and of the faithfulness check** (a separate
vote call happens only for a round 2); every prompt ends with a one-line reminder of the blocks it must contain (fewer
format repairs); and before the Codex audit the engine **pre-checks** the run (sanity test reported, metrics.json has the
predicted metrics, listed figures exist) and sends cheap problems straight back to Claude without an audit call.

Tiers are the only place model names live: Claude `top = opus`, `standard = sonnet`, `light = haiku` (aliases, so they
follow the latest release; Fable is off by default because `claude -p` may bill it to usage credits); Codex
`top = gpt-6.2-astra`, `standard = gpt-6.2-sol`, `light = gpt-6-luna`. **When a new model ships, change one line**:
`"models": {"tiers": {"codex": {"top": "<new id>"}}}` in `rloop.json`. Routes can be overridden the same way
(`models.routes`), and `models.args` changes how a CLI receives them (e.g. Codex effort through `--profile` if your CLI
has no `-c`). `python -m rloop models --check` reads both CLIs' `--help` to confirm the flags. The engine clears
`CLAUDE_CODE_EFFORT_LEVEL` for agent calls (it would override `--effort`). Usage → "By model and effort" shows the result.

Inputs are kept small (`bundle` in the config): a thread receives full claim statements only for its own chain of
claims plus a one-line `knowledge/INDEX.md` of all claims; raw `context/` files only in the discovery stages S0–S2 (an
index elsewhere; files over 200 KB cut to head and tail); the executor is told to read only its experiment and send long
output to files. Each call records its input size (`bundle_kb`).

## Viewing previous attempts
Nothing is overwritten: every iteration keeps its own folder (`iterations/NNNN-Sx/`), and four views read from it.

| View | What you get | Where |
|---|---|---|
| **`HISTORY.md`** | one row per iteration (stage → next, rule, both votes, outcome), experiments with audits, claims by status, graveyard with *revive if*, escalations. ⚠ marks iterations worth a second look (disagreement, kill, failed audit, rejected synthesis or claim, guard note, human input) | rewritten after every iteration and committed with it, so it reads on GitHub, phone included |
| **`process/report.html`** | one offline page: stage track and cumulative spend charts; per iteration, Claude's and Codex's documents **side by side** (independent answers, blind reviews with the A/B mapping revealed, synthesis and rejected attempts, votes, execution and audit rounds); experiments, claims, graveyard, escalations, retros; search and an "issues only" filter | `python -m rloop report --open`; rebuilt automatically each iteration; gitignored (each document is capped at `history.max_doc_chars`) |
| **`python -m rloop history`** | the timeline in the terminal; `--issues`, `--stage S3`, `--last 20` | terminal |
| **`python -m rloop show N`** / **`diff A B`** | one iteration in reading order (`--full`, `--doc synthesis`) / what changed after iteration A up to B: stage path, applied claim changes, experiments, graveyard, spend | terminal |

Turn the automatic rebuild off with `"history": {"auto": false}` (or only the HTML with `"html": false`) in `rloop.json`.

## Key safeguards
| Safeguard | Failure it prevents |
|---|---|
| Claims ledger + **agreement alone can never make a claim `supported`** (needs an audited experiment or a verified citation) | mistaking two LLMs' correlated errors for evidence |
| Automatic citation verification (doi.org / arXiv, title match) | fabricated citations, titles attached to the wrong paper |
| Independent work in isolated temp folders, cross review by the other model, anonymized A/B synthesis | anchoring, favoring one's own output |
| Alternating synthesizer + faithfulness check by the other model | dropping or distorting the other model's points while merging |
| Guard: no solution stage before a hypothesis is supported by an experiment | combining methods without a mechanism |
| Hash-locked preregistration (line-ending safe), independent interpretation of results, Codex audit, compute measured by the job command | executor bias, HARKing, mistaking bugs for findings, self-reported compute |
| Graveyard + `revive_if` | the same idea coming back again and again |
| Format repair (one retry when a required block is missing) | the loop stalling or misjudging because of an output-format slip |
| GPU / API cost / token caps → hand over to the human and stop | runaway spending during unattended runs |
| Prompt fingerprint (`prompts_sha`) in every `decision.yaml` | not knowing which prompts produced a decision after you edit them |

## Unattended operation (`rloop.json`; defaults in `rloop/config.default.json`)
```jsonc
{
  "executor": {"type": "slurm", "gpus": 1,
               "slurm": {"partition": "gpu", "time": "04:00:00", "setup": ["source ~/.bashrc", "conda activate exp"]}},
  "git": {"commit": "iteration", "push": true, "pr_on_blocking": true},   // push the work branch + open a PR when a human is needed (needs gh)
  "notify": {"type": "ntfy", "url": "https://ntfy.sh/<private-topic>"},  // or a Slack webhook / a command
  "human_timeout_h": 0                                                    // non-blocking items: notify and continue
}
```
- Claude's execution permissions (`agents.claude.exec_cmd`) allow all of Bash by default. Narrow them once you know what your experiments need.
- API cost (`usd_used`) is the cost reported by Claude. Codex usage is counted in tokens only (`tokens_cap` is available).
- CLI flags can differ between versions. Check `claude --help` and `codex exec --help`, and override in `rloop.json`.

## Changing the process
- Directives: add to `process/directives.md` or run `python -m rloop resolve "<directive>"`. Both models read it from the next phase on.
- Prompts and rules: edit `rloop/prompts/*.md` and `rloop/PROCESS.md` directly, and record why in `process/CHANGELOG.md`.
  Retros (automatic, or `python -m rloop retro`) write both models' independent improvement proposals to `process/retros/`.
- **Tooling built only when needed:** [process/ROADMAP.md](process/ROADMAP.md) holds deferred items — auto-applied prompt
  patches, replay-based prompt regression checks, a pairwise tournament, aggregate metric charts — each **with a trigger**.
  When the project's data meets a trigger and both retros agree, you get a notification; approve with
  `python -m rloop roadmap implement <ID>` and Claude builds it. It is committed only if the tests and Codex's review both pass.

## Tests
```bash
pip install -r requirements-dev.txt
python -m pytest -q        # rules, parsers, locks, budgets, jobs (local/SLURM), notify, format repair, roadmap, history views
python tests/smoke.py      # fake claude/codex/gh through the real subprocess path + git push + PR + Korean/space paths
```
CI (`.github/workflows/ci.yml`) runs only when `rloop/`, `tests/` or `examples/` change (not on the loop's iteration commits).

## Status
- Unit and smoke tests pass on Windows 11 + Python 3.10 and Ubuntu (WSL2) + Python 3.12.
- **Not yet validated with the real `claude` and `codex` CLIs.** Do the first run with the [toy example](examples/toy-multitask/README.md).
