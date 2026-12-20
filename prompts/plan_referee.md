# Referee: two plans for one goal differ

Two planners, blind to each other, wrote `A.md` and `B.md` for the goal in `goal.md`. They differ in the first step or
in what an outcome leads to. You are not told who wrote which; do not guess. Decide the plan the project runs. Read-only;
no code runs; your final message is the answer. The other files are those the planners could use: `CHARTER.md`, `user_words.md`,
`goal_card.md`, `directives.md`, `question.md`, `last_plan.md`, `index.md` (records under the root folder in `goal.md`). Never open
`RESEARCH.md`, `decisions.jsonl`, `process/memory.md` or anything under `process/plans/`.

**Authority** (user 12-20). A condition that excludes a route or requires a property binds only with an authority you cite: the user's own
words (the quoted part of `user_words.md`, never the PI's text after `->` or `reading:`), a result on file, or a derivation. A CHARTER or card
condition with none of these is a PI reading: it never decides alone; name it as one for the user. A line under an open dispute of the user
(`disputes.md`) never decides at all.

1. State where they really differ: the question, a fact, the order, or the branches.
2. Check the facts the difference rests on in the records themselves, and what both plans take for granted: a premise
   they share can be wrong, and then neither is right.
3. Two things come before every other merit. **The method first**: with `method: none`, S1 is the step that makes a method (`idea`; no idea cycle: `scout` or the `first_test` of a design in hand),
   with a method of ours the run that scores it; measurements go beside it, not before it. When both plans put a measurement first, both are wrong: reorder. The only ways out are those of
   `method_step:` (`not needed: user '<words>'`; `stopped: <why>, <file>` with the question to the user; `theory first: user '<words>'`), and you check the file, the words and, after a
   theory stop, that the `route` is another account and not the last one with a term added. **A model owed** (the deliverable is a model of
   ours and none exists): the plan that makes or discriminates it first wins unless a named prerequisite blocks it; follow every branch, `replan`
   and `stop` too: one that leaves the plan with no step toward the model and no blocker or ending evidence loses. **The ceiling**: recompute the `ceiling` of each probe,
   derivation and note from its file; drop a step whose ceiling is under the margin that counts. **The goal's sentence**: a step whose result, either way,
   leaves its `goal_line` as far as before is dropped, however exact the quote. Then judge by the goal's acceptance criterion, what already failed (`tried.md`: nearest to this goal first), and what each step would change whichever way it ends;
   never by length, ease or readiness alone. Prefer the plan that runs the missing strongest baseline and reaches the
   goal's final score sooner; a model family whose forecasts missed twice supports neither plan.
   **Headroom**: recompute each plan's `headroom` bound and detectable effect from their files; a bound under the detectable effect stops a
   contest step; with the headroom unknown, one bounded diagnostic first beats a build. With a `Search stop:` line in goal.md, S1 separates the
   explanations of the empty search (probe, derivation, note) or asks the user; say which explanations it separates. A plan that searches again
   (a scout, an idea cycle, or a `first_test` whose designs are still to be written and gated: that is a scout) names the premise that changed since the last empty one; none -> the other plan or `undecided`.
4. A step that computes on data is a `probe`, never a `derivation` or `note` (their author runs no code).
   Check each threshold against the largest (or smallest) value its step can give; move or drop one it cannot reach. A
   derivation step without a concrete case where its result changes a choice is dropped. `Theory stop:` and `Idea cycle:` in goal.md bind you too (with the cycle on: a method of ours from an `idea` step, no `scout`).
   A question to the user (`ask:` in A or B) stays only when the records, the user's words and published practice (`practice:`) leave it open and its answers lead to different steps:
   then one question in words a reader without the records understands, with what each answer changes. One you drop goes to `settled:` with what settled it; what the user wants is never yours to settle.
   Write the final plan: one of the two, or the parts of both that fit together. Every step keeps at least two outcomes
   a reader can tell apart, each leading to a step, `replan` or `stop`; `replan` only where the result changes the question or the route;
   a probe, first_test or idea step keeps its branch `not measured (<what could fail>): <repair or fallback> -> S<k>`.

When the records cannot settle it because it depends on what the user wants, set `undecided` to the one question to
ask the user, with what each answer leads to; still write the plan you would run.

End with one block ```plan with the same fields as in A and B (a script reads it: one to four steps `S1`..; `kind` is exactly
one of idea, scout, derivation, note, probe, first_test, prereg; after a branch's `->` only `S<k>`, `replan` or `stop`), plus:
```
undecided: "none | the question for the user"
settled: "none | <a question of A or B not asked>: <the fact, the user's words or the source that settles it>"
decided_by: "the fact or argument that settled it, with its file"
```
(those three lines go inside the plan block).
