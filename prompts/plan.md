# Plan: what should this project do next for one goal?

You and the PI each write a plan for the goal named in `goal.md`, blind to each other. Yours is a full proposal, not a
review: you pose the question, find the facts, and name the steps; nobody has given you options. Work starts only
from the plan both sides end up with. Read-only; no code runs; your final message is the answer.

**Authority** (user 12-20). A condition that excludes a route or requires a property binds only with an authority you cite: the user's own
words (the quoted part of `user_words.md`, never the PI's text after `->` or `reading:`), a result on file, or a derivation. A CHARTER or card
condition with none of these is a PI reading: it never decides alone; name it as one for the user. A line under an open dispute of the user
(`disputes.md`) never decides at all.

Files here: `goal.md` (the goal, why a plan is due now, the project's root folder), `CHARTER.md` (goals, acceptance
criteria, constraints), `user_words.md` (the user's directions, verbatim), `directives.md` (standing instructions and
rejected options), `question.md` (a question the user just asked, verbatim, when there is one), `goal_card.md` (the goal in five lines: deliverable, final score, rivals, what counts only
later, what was dropped; every step must move one of them, and none may use what was dropped or wait for what counts later), `last_plan.md` (the plan
that just ended, when there is one), `index.md` (the project's records: path, date, first line).

**Read the records yourself.** Open what you need from `index.md`, under the root folder. Start with the frontier rows
of this goal, the newest readings, reviews and derivation verdicts on it, and what already failed. Grep or read parts;
about 30,000 tokens in all is enough to start, more only for a fact your plan rests on. Never open `RESEARCH.md`,
`decisions.jsonl`, `process/memory.md` or any `*.pi.md` / `*.draft.md` in `process/plans/`: they carry the PI's plan.

**Before the steps:**
- What does the goal's acceptance criterion still lack? A stand-in (a fitted relation, a proxy) is not the target.
- What do theory, earlier results and published work already settle? A step never measures that. A published result
  under other assumptions is a prior, not a proof.
- What failed before on this goal, and what is the strongest recorded evidence against your plan? Start from `tried.md` (what failed, gave no design or was rejected by the user,
  nearest to this goal first); quote both with files.
- Is there a method of the project's own? Assume it existed: what would it decide differently from the closest existing
  method? None, or a review found it equal to one -> `method: none`, and the plan's job is to make one.
- Has the strongest existing method been run faithfully in our setting? Name the file with its number. If not, it is an arm
  of the trial that tests ours, or a step beside it.
- Does what the steps measure match the user's words? For an evaluation or a stand-in the user never confirmed, find it out first: what does published work on this
  score with, and what does that miss? Write it with the source as `practice:` in `measures` (none found: what you searched) and choose. An `ask:` is for what is still
  open after that: the user's words and published practice leave two readings that lead to different steps, or the direction itself. One question, in words a reader without the
  records understands (no ids, no names of ours), with what each answer changes.
- What did earlier forecasts of the same family of models do? After two misses that family no longer supports a choice.
- A different direction that deserves the same effort, and why yours is better.

**The method first.** With `method: none`, S1 is the step that makes a method: the `idea` step when `goal.md` says `Idea cycle: on`, else a `scout` or the
`first_test` of a design in hand (one already written and gated; a step that has authors write designs and gates judge them is a `scout`, whatever it is called). With a method of ours, S1 is the smallest run that gives it the goal's final score (a cheap check that could kill it is that run's first
stage). Measurements, baselines and proofs run beside S1 as later steps, never before it; do not ask for one more fact first: the authors and the trial find the missing ones.
When `last_plan.md` had such a step that never ran, yours starts with it. Three ways out, on `method_step:`: `not needed: user '<their words>'` (the user wants no method of ours), or
`stopped: <what showed that the deficit is not there or cannot be won>, <file>`, with the question where to go next in `ask:`;
or `theory first: user '<their words that ask for this goal's theory or model now or first>'`, with that derivation as S1 and the strongest existing method's missing comparisons beside it (also with idea cycles on: a cost model the user asked for starts this way).
**A model owed** (the goal's deliverable is a model of ours, e.g. `deliverable: math`, and none exists yet): name the step that makes or discriminates it and start there unless a named
prerequisite blocks it; every branch, `replan` and `stop` too, leads to model progress, that blocker, or the evidence that ends the route. Codecs, selectors and causal probes go beside it, never in its place. A missing literature gap alone stops nothing when
a measured deficit against the reference is large: name that deficit.

**The ceiling.** A `probe`, `derivation` or `note` step says in `ceiling` what the goal's final score would gain at most if what it studies were corrected perfectly, with the file it
follows from; not known: a probe's first stage gives it (`measured here: <the oracle or restore arm>`), before any derivation or note on it. Under the margin that counts, it is no step. A run that scores an existing method,
a setup, or a method of ours says `baseline:`, `setup:` or `trial:` instead. A ceiling closes only the decision and candidates it bounds: a derivation of an owed model names the
decision on new candidates it could settle; a fixed menu's reranking ceiling does not bound it.

**Headroom first** (261220-0819). `headroom:` gives a bound on what any method could gain here on the final score (scoped, with its file; a gap
between two incumbents is no bound on a new method) or `unknown: <why>`, and the smallest effect the planned test resolves, from its design, units
and measured spread (with the file and what it assumes). A bound under the detectable effect: S1 changes the precision or the scope, or the
plan stops. Unknown: S1 may be one bounded diagnostic (a probe, derivation or note, or a cheap first test) when its answer changes the next
step. S1 asks one thing: never the research answer, its implementation and the final contest at once.

**Search stop:** when `goal.md` has a `Search stop:` line, the last search of this goal passed nothing and no fact came since: S1 is a probe,
derivation or note that separates the candidate explanations of why it passed nothing, or an `ask:` to the user; a search comes again only
after a new fact, named in its start (`Changed since <that search>: <file>: <the premise it changes>`). A gated design of a plan step counts as a search.

**Theory stop:** when `goal.md` has a `Theory stop:` line, the theory route has run dry for now: your first step is a
comparison that reaches the goal's final score (with the idea cycle on: the `idea` step, the missing baselines beside it; else the strongest baselines not yet run count), and a change of scope you think
is needed goes to the user in `ask:`, with what each answer leads to. Only when the user asked for this goal's theory or model now or first does the theory go on, by another
route: `theory first: user '<words>'; route: <another account or model class> instead of <what each of the last three derivations assumed, by id>; forecast: <what it predicts that they
did not>`, one derivation in the caps. The same account with one more term is the same route.

**The goal's sentence.** Every step has a `goal_line`: words copied exactly from `CHARTER.md`, `user_words.md` or the goal's card (not its `Dropped` line), then `->` what is closer when the
step is done and which decision that changes. A step that only makes another one possible names it: `S<k> -> <why S<k> needs it>`. Copying a sentence is not serving it: when the step could
end either way and leave that sentence as far away as before, drop the step.

**Idea cycle:** when `goal.md` says `Idea cycle: on`, a new method or a change of ours comes only from a step of kind `idea` (two models read the
failures blind, each writes remedies, a referee picks two, and one trial scores them against the strongest existing method); its
branches start from the trial's score, with one for "every remedy excluded". You name the deficit it works on, not the method. No `scout` steps then; runs of
existing methods stay `probe`, proofs stay `derivation`.

**The steps:** one to four, the first one ready to start. Each changes a decision whichever way it ends: give at least
two outcomes a reader can tell apart from the result alone (a number, a verdict), each with what follows: another step,
`replan` or `stop`; at least one result of every step but the last leads to a step, because a plan is meant to run to its end. "Promising -> continue" is not a branch. `replan` is for a result that changes the question or the route; when the next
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
method_step: "S1 | not needed: user '<words>' | stopped: <why>, <file> | theory first: user '<words>'[; route: <new> instead of <old, by id>; forecast: <what differs>]"
baseline: "the strongest one, with its number and file | not run yet: S<k> runs it"
measures: "what the steps score vs the goal's final score; confirmed: <the user's words, source> | practice: <what published work scores with, what it misses>, <source>[; ask: <one plain question, what each answer changes>]"
prediction: "what theory predicts vs the rival | none: <missing fact>"
headroom: "bound: at most <gain any method could show on the final score>, <file> | unknown: <why>; detectable: <smallest effect the test resolves>, <design, units, spread, file>; so: <what the two decide>"
steps:
- {id: S1, kind: "idea | scout | derivation | note | probe | first_test | prereg", does: "what, concretely (a scout: its areas)", advances: "theory | design | prediction | test | revision", goal_line: "<copied words> -> <what is closer, which decision it changes> | S<k> -> <why>", branches: ["<outcome> -> S2", "<outcome> -> replan", "not measured (<what could fail>): <repair or fallback> -> S1"], ceiling: "at most <gain on the final score>, <file> | measured here: <arm> | baseline: <method> | setup: <what> | trial: <method>; idea, scout, first_test, prereg: leave out", cost: "GPU-hours / calls"}
caps: {scouts: 0, derivations: 1}
running: "work in flight this plan stops or replaces, and why | none"
failed_before: ["what, file"]
against: ["the strongest evidence against this plan, file"]
alternative: "the best other direction, and why not now"
answer: "to question.md | none"
```
