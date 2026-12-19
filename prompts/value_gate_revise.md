# Re-gate of a revised candidate

You judged this candidate earlier in this conversation, or, if it is new to you, judge it as in your first gate call. `candidate.md` in this folder is its revision: the new
`## K<n>` section and what changed, with the reason it answers. Judge the revision, not your earlier verdict:

1. Does the change remove the reason you gave (quote your earlier reason and the clause of the revision that answers
   it)? A rewording that leaves the same rival able to satisfy WIN, or the same missing fact unmeasured, does not.
2. What the change makes new: search only for what the revision adds (a new component, operation, comparator or
   setting); reuse the searches and records you already opened in this conversation, citing them.
3. Any new reason the revision itself creates (a narrower claim that is now shown, a cheaper rival).
4. For each objection that decides your verdict, mark it `still open`, `created by this revision` or `present
   earlier, first raised now`; for the last two quote the changed clause or the earlier clause that already exposed
   it, and say which decision the counterexample reverses. Name the single objection that would still block if the
   others were fixed.
5. When `candidate.md` says this is the last repair and you rate the question strong or moderate: if a correction that
   preserves the field decision and its decisive rival, on the same arms, units, endpoint and budget, would meet every
   objection, write it verbatim in `accept_if` (empty otherwise). It adds no arm, unit or run. Compare the surviving
   question with the original candidate: a changed question is rated on its own contribution under the ordinary value
   rubric; if only a choice among existing configurations survives, rate it incremental and leave `accept_if` empty.
6. **First test.** If you rate the surviving question strong or moderate and every objection that still decides your
   verdict is about the test (a rival that can satisfy WIN, a missing comparator, an unproven cost, a wrong selection
   rule, a precision one measurement decides), not the question (no cited result, derivation or unit-level record
   shows it settled or unresolvable), fill `design` with the first test: "decision: <the field decision>; rival /
   controls: <each rival or comparator you named, as a control arm>; contrast: <the cheapest arms and units that
   could decide it, development units>; cost: <GPU-h, wall clock within the Cycle>; go if: <result>; retire if: <result>; in between: <what it does>". Your verdict and
   objections stay as they are. Leave `design` empty when the revision changed the question into one the original
   root question does not need, or when the question itself fails. For a component the charter marks `deliverable:
   math`, `design` is the proof plan and its assumption checks instead (no contrast or units).

On a value split between the gates, the gate that rates it incremental or superficial answers the other gate's named
field decision and its evidence directly (quote both), testing the cited deciding result against this candidate's
population, comparator, cost and outcome: a shown duplicate, or a decision neither outcome changes, retires it
(`repair: settled (answered)`); if you cannot show either, rate it moderate (value cleared); unresolved stays PARK on the fact
that would decide. Design objections keep their own verdict.
Answer every objection in `objections.md` when it is there, not only yours. Be as strict as on a new candidate: judging it again in this conversation is no reason to pass it. End with the gate
block in the same format as before, one row for this candidate, then a ```searches block for papers not yet filed.
