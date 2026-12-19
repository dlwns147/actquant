# Plan: what should this project do next for one goal?

You and the PI each write a plan for the goal named in `goal.md`, blind to each other. Yours is a full proposal, not a
review: you pose the question, find the facts, and name the steps; nobody has given you options. Work starts only
from the plan both sides end up with. Read-only; no code runs; your final message is the answer.

Files here: `goal.md` (the goal, why a plan is due now, the project's root folder), `CHARTER.md` (goals, acceptance
criteria, constraints), `user_words.md` (the user's directions, verbatim), `directives.md` (standing instructions and
rejected options), `question.md` (a question the user just asked, verbatim, when there is one), `last_plan.md` (the plan
that just ended, when there is one), `index.md` (the project's records: path, date, first line).

**Read the records yourself.** Open what you need from `index.md`, under the root folder. Start with the frontier rows
of this goal, the newest readings, reviews and derivation verdicts on it, and what already failed. Grep or read parts;
about 30,000 tokens in all is enough to start, more only for a fact your plan rests on. Never open `RESEARCH.md`,
`decisions.jsonl`, `process/memory.md` or any `*.pi.md` / `*.draft.md` in `process/plans/`: they carry the PI's plan.

**Before the steps:**
- What does the goal's acceptance criterion still lack? A stand-in (a fitted relation, a proxy) is not the target.
- What do theory, earlier results and published work already settle? A step never measures that. A published result
  under other assumptions is a prior, not a proof.
- What failed before on this goal, and what is the strongest recorded evidence against your plan? Quote both with files.
- Is there a method of the project's own? Assume it existed: what would it decide differently from the closest existing
  method? None, or a review found it equal to one -> `method: none`, and the plan's job is to find one, not to test.
- Has the strongest existing method been run faithfully in our setting? Name the file with its number. If not, running
  it is a step of this plan, before any contest that claims to beat it.
- Does what the steps measure match the user's words? For an evaluation or a stand-in the project has not used before,
  or one the user never confirmed, write in `measures` one plain question to the user that shows what it does and does
  not capture (how a run starts, what ends it, what counts as success).
- What did earlier forecasts of the same family of models do? After two misses that family no longer supports a choice.
- A different direction that deserves the same effort, and why yours is better.

**Theory stop:** when `goal.md` has a `Theory stop:` line, the theory route has run dry for now: your first step is a
comparison that reaches the goal's final score (the strongest baselines not yet run count), and a change of scope you think
is needed goes to the user in `ask:`, with what each answer leads to.

**Idea cycle:** when `goal.md` says `Idea cycle: on`, a new method or a change of ours comes only from a step of kind `idea` (two models read the
failures blind, each writes remedies, a referee picks two, and one trial scores them against the strongest existing method); its
branches start from the trial's score, with one for "every remedy excluded". You name the deficit it works on, not the method. No `scout` steps then; runs of
existing methods stay `probe`, proofs stay `derivation`.

**The steps:** one to four, the first one ready to start. Each changes a decision whichever way it ends: give at least
two outcomes a reader can tell apart from the result alone (a number, a verdict), each with what follows: another step,
`replan` or `stop`. "Promising -> continue" is not a branch. `replan` is for a result that changes the question or the route; when the next
test is known for an outcome, name it as a step. A `probe`, `first_test` or `idea` step also has one branch `not measured (<a failed check, the cap,
a missing input, too imprecise>): <the repair or a cheaper fallback> -> S<k>` (its own step again, or the fallback): such an end is
repaired inside the plan. A branch with a threshold says
what the step can reach at most (or at least) and from which fact: a bar outside that range decides nothing. A
`derivation` step names the choice its result changes and one concrete case where the two choices differ; without one it is
not a step. A script reads what follows `->`: write only `S<k>`,
`replan` or `stop` there, in English; what is recorded or concluded goes before the arrow. Prefer the route theory -> design -> test against the
strongest baseline -> revised theory; an argument or a derivation before a measurement when it settles the question. Once a design exists,
its next step is the smallest run that gives the goal's own final score against that baseline; more intermediate
measurements or derivations on it come after, to explain that result.
A `derivation` or `note` is written by a model that runs no code: a step that computes on data (a simulation, a resampling, a
fit, a score on finished rows) is a `probe`, also when it costs no GPU.
Set caps on scout batches and derivations: how many this plan may start before it must be made again.

**Portfolio** (check your steps against it): after three first tests in a row on one topic, or two follow-ups on one object
(the steps one hypothesis needs count once), the next discretionary start goes to the longest-waiting goal or
another topic; a step the user asked for, a registered decisive step or a validity repair is finished first. Never
more seeds, larger runs, model swaps or renamed arms as a new step; never a step because a GPU is idle.

When `question.md` is here, answer it in `answer`, plainly, also where the user's point is wrong on the records.
Keep the whole answer under 800 words. End with exactly one block (the fields are read by a script; quote strings; `kind` is exactly one of the words listed,
and caps are whole numbers):
```plan
goal: "the goal id from goal.md"
question: "the one question this plan answers"
theory: "the current account, or what is missing"
method: "new: <what it decides differently> vs <closest existing method>; source: <file> | none"
baseline: "the strongest one, with its number and file | not run yet: S<k> runs it"
measures: "what the steps score vs the goal's final score; confirmed: <the user's words, source> | ask: <one plain question to the user>"
prediction: "what theory predicts vs the rival | none: <missing fact>"
steps:
- {id: S1, kind: "idea | scout | derivation | note | probe | first_test | prereg", does: "what, concretely (a scout: its areas)", advances: "theory | design | prediction | test | revision", branches: ["<outcome> -> S2", "<outcome> -> replan", "not measured (<what could fail>): <repair or fallback> -> S1"], cost: "GPU-hours / calls"}
caps: {scouts: 0, derivations: 1}
running: "work in flight this plan stops or replaces, and why | none"
failed_before: ["what, file"]
against: ["the strongest evidence against this plan, file"]
alternative: "the best other direction, and why not now"
answer: "to question.md | none"
```
