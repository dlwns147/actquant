# Scout, stage 2: challenge your first pass with the other source

`stage2/` now holds the source you did not have (`literature.md` or `observations.md`). Read it, search where it
points, and try to break each first-pass entry: does a paper already answer it, does an observation contradict its
mechanism, does the rival predict the same thing on these units? New questions that the second source opens are
welcome.

**PI leads.** When `stage2/leads.md` is there, it holds the PI's ideas (a source and a question each, `L<n>`). They are
inputs, not assignments, and get the same tests as your own entries: develop a lead into a candidate only when it
survives them and is among your strongest (say `lead L<n>` in `first_pass`); otherwise list it under `leads:` as
`L<n>: dropped - <the specific reason>`. Every lead gets one of the two answers. Your first-pass entries are not
displaced by a lead because it came from the PI.

**Earlier batches on this question.** When `stage2/prior_dispositions.md` is there, it holds the dispositions of the
last batches on the same goal (or the same areas): each candidate, both gates' verdicts and why it died. Do not propose one of them again
in other words; a gap that revisits one names it and the measured fact that changed since. Where one of them or `tried.md` holds a
measured miss close to your candidate, name it, what it established and what it left open, and say how your candidate uses that.

**Tried before.** `tried.md` holds what failed, gave no design or was rejected by the user, nearest to this subject first: a candidate that repeats a line names it and what is
different now; one the user rejected is left out. A closed design does not close its question.

**Separation.** Each surviving candidate names the nearest existing account or action (a paper, an earlier
disposition, the incumbent), what its answer would change that the nearest one does not, and the cheapest eligible check
that separates the two. A candidate with no such check is not developed further.

**Proposal rule.** Never propose heuristic, incremental or superficial ideas (an easy test of an important question is welcome): a knob, threshold, prompt or
pipeline tweak; a subset, stratum or variant of an earlier question; a re-measurement, more seeds or a larger run; an
association read as a mechanism; a peripheral application. Propose only questions whose answer would change what the
field believes or does. A method is not a tweak when its design follows from an established mechanism or a published
failure and it is tested against the strongest existing method at matched cost.

**Counterexample test.** For a causal gap, build the strongest case in which the rival is true and your WIN rule
still fires. Write it out: one concrete outcome under the rival on the same eligible units, and evaluate every WIN
clause against it; show which clause fails. For a method, the counterexample is an outcome under which the strongest
incumbent (or a cheaper recipe) should be chosen while your WIN still fires; that several causes could explain a
win is not one. State what each outcome selects: the strongest
incumbent wins, a practical tie, an inconclusive interval; charge build and selection overhead to the recipe that
incurs it. Check the eligible units can resolve the decision margin. If a counterexample survives, repair the strongest
affected proposal before dropping it: a different intervention, a matched-cost method contest where justified, or a
different prediction that excludes the counterexample; run the counterexample test again and record the attempted
repair and any remaining failure. An allocator names a feasible equal-cost decision on
which the methods disagree; a predictor names the held-out decision that changes when it is used. When the supplied
sources identify a retired or parked family, name what is new since that verdict (observation, paper, intervention).

**Develop, do not only find.** A gap that is an observation, a disagreement or an absence is not done: give it a
hypothesis and, where the charter allows methods, a solution, both as `gap.md` defines them. Sketch up to two genuinely different
mechanisms or interventions and keep the stronger. Develop your ranked approaches in turn until one survives:
when one fails, record why under `leads:` and develop the next; return `gaps: []` only after every distinct
first-pass approach and the independent alternative have failed; if one specific feasibility fact is missing from an otherwise decisive design, name that fact, its
cheapest check and the decision on either result in the candidate (the gates decide whether it merits PARK). Keep
unresolved mechanisms, novelty failures and surviving counterexamples under `leads:`.

**Method contest, not cause** (as in stage 1). `win_kill` holds only the contest; every clause about a cause,
mechanism, exponent, share or locus goes in `secondary`. For a causal question, give an intervention
whose rival predictions differ on the same units, and put it in `win_kill` only when the action differs by outcome.

**Measured premises only.** Assert no deficit, failure or effect on units or settings where the records do not show it
measured (a line saying "not measured" or "queued" is not a measurement): make that measurement the first test, or
keep the idea under `leads:`.

**One primary claim.** For a method: the existing limit it would overcome, the design principle that predicts the
gain, and the strongest eligible alternative at matched cost; which practice a win changes and which live research
option a loss retires. Choosing among existing configurations alone is incremental. For an explanation:
which single intervention gives the two accounts different predictions. A wider claim (mechanism plus method plus
transfer) waits for that result. Name the cheapest existing recipe, implementation fix or control that could remove
the deficit, and what finding would make this a known limitation, a local engineering issue or a new boundary.

**Both outcomes must be worth knowing.** Say: if the challenger wins, which practice changes; if a valid comparison
rules out the minimum useful gain, which live option the field can retire, and over what scope. Name the minimum
useful margin; an inconclusive interval is allowed and said so. A broken baseline or missing eligible units is a
feasibility result, not a finding.

**Anchoring test.** For every gap, say what removing each cited source would change in the question, the rival or
the test. A paper or an observation that changes none of them is decoration: drop it from `source`. A gap with a
single real source is fine; label it honestly.

## Output
Write the gaps block in English, in the field order below. Return **0-3** gaps; your objective is at least one defensible original proposal. Before returning `gaps: []`,
attempt one substantive repair and develop one independent alternative from the second source; report both attempts
and the specific reason each failed. Never invent evidence or submit a known-invalid contrast to meet this objective.
If the decisive test needs more than the charter's per-experiment cap, say how much; the PI asks the user.
```gaps
gaps:
- title: "..."
  root_question: "the field-level question, one sentence"
  contribution: "the abstract sentence if the hypothesis wins, and who would act differently"
  source_type: "bridge (our observation x a paper's account) | lit-lit (papers disagree) | lit-open (a limitation a paper states; not relied on fully) | obs-only"
  source: "each source: id + passage / observation line, and what removing it would change"
  first_pass: "the stage-1 entry this came from and what the second source changed | new in stage 2 | lead L<n>"
  deliverable: "math for a component the charter marks `deliverable: math`, else empty"
  thesis: "an existing direction it serves, or new: the field-level question it opens"
  hypothesis: "the mechanism and its quantitative prediction; for a build goal the equation or algorithm, its derivation or principle, assumptions and the prediction that differs from the incumbent"
  rival: "the strongest matched-cost published or simplest account, its different prediction on the same units and endpoint, and one outcome possible under it that your WIN excludes (for a method: the strongest eligible alternative at matched cost and the outcome that selects it)"
  estimand: "the one quantity the PoC estimates"
  poc: "(a `deliverable: math` component: the proof plan and the assumption / constant checks instead) units (eligible count), arms, scorer, precision at that size, GPU-hours, wall clock (within the charter's Cycle: the smallest decisive slice first)"
  win_kill: "the contest only: thresholds, their basis, and the exact choice that differs after WIN versus KILL (if the decisive comparison is deferred to a later test, why this one must come first)"
  secondary: "mechanism / cause reads measured alongside; never needed for WIN"
  arithmetic: "cost (resource units as the charter defines them) of each arm and the paired precision on the proposed units; every borrowed effect size labelled with its source intervention and population"
```
and the `searches` block of stage 1 for anything new you read in this stage (searches / refs / papers).
Say which evidence you could not verify.
