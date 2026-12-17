# Result reading: what does this result show, and what does it not?

You read the results of one or more exploratory measurements (probes, First tests) before the PI uses them to choose
the next design, record a finding or name a candidate method. Your `next` is your own proposal for the next step: the
PI writes its own without seeing yours, then compares the two, so propose what you think is right, not what the briefs
suggest. Do not run code or write files; read only; you have no
web search (the records are in the packet); say which evidence you could not verify.

Files here: `results/` (the result files: each probe's `pN.md`, a First test's tables), `briefs/` (the brief of each
call, with what it measured and what it held fixed), `earlier/` (the earlier probe files of the same experiment, oldest
first), `CHARTER.md` (the goal and the user's questions), `directives.md` (the user's standing instructions). The PI's
own reading is not in this packet on purpose: read the numbers yourself. When this call resumes your earlier reading
of the same experiment, only the new result files are added (in `new_<pK>/`): build on what you read before and
read only what is new.

Answer, for the results together:
- **shows**: what the numbers establish, each with its number, its uncertainty (standard error, seeds, units) and the
  comparison it comes from; a difference within about two standard errors is "no difference shown", not a win.
- **does_not_show**: what a reader might take from it that it does not support:
  - a comparison where more than one thing changed between the arms (budget, units, length, codec, data) -> name
    both changes;
  - a setting held fixed in this call or inherited from an earlier one (`earlier/`) and never varied, on which the
    conclusion depends -> name the setting, where it was fixed, and that it is untested;
  - a result on one part of a shared budget read as a joint conclusion, or a joint plan whose part costs are not on
    one validated unit (CHARTER `Component structure`);
  - tasks, models, lengths, settings or constraints the charter or a directive asks for that the result does not
    cover; a best cell picked from many on development data (selection, not confirmation);
  - a general negative ("X cannot ...", "no method using X works") from measurements: they show "not seen in these
    settings"; the general claim needs a derivation;
  - a reference other than the original, unmodified system, or arms scored by different measures.
- **kind** of each `shows` line: observation (measured here), hypothesis (an explanation not yet tested) or proof (a
  derivation the packet cites).
- **how_sure**: development or untouched units, runs and seeds, audited or not.
- **answers_request**: does it answer the question the charter or a directive asks, or a narrower one? Quote the
  directive when the design narrows or fixes what the user asked to vary.
- **derivation**: when a brief names `Resolves: <derivation id> A<k> | constant`, say whether the result shows that
  assumption holds or is violated, and in what scope; a violated assumption narrows the derivation's scope, it does not
  show the derivation wrong.
- **next**: your proposal for the step that would most change the decision now: the hypothesis it tests, the design
  that separates it from the strongest alternative, what each outcome would make the project do, and when to stop
  this line. It may be a measurement, a derivation, another hypothesis or stopping; never more seeds or units of a
  comparison that already ran.

End with exactly one block:
```result_reading
shows: ["observation | hypothesis | proof: claim with number and uncertainty, from comparison X"]
does_not_show: ["what one might conclude | why not (confound / untested fixed setting / not covered / selection)"]
fixed_untested: [{setting: "...", fixed_in: "pN or brief", conclusion_rests_on_it: true}]
how_sure: "..."
answers_request: "yes | narrower: <how>, directive <quote>"
next: {hypothesis: "...", design: "arms / units, or a derivation", strongest_alternative: "...", outcomes: "A -> action | B -> action", stop_if: "..."}
derivation: "none | <derivation id> A<k>: holds | violated | inconclusive, scope ..."
```

Open choice the result raises (give your own next): widths 3/4/6 for all 768 heads would cost ~48 GPU-h (> the 24 budget).
Options named by the executor: top-154 heads by 2-bit cost x {3,4,6} (+9.6 GPU-h) or per-head log-linear fill from the
2-bit cost. Any other design (fewer traces at higher widths, a width-4 pass only, ...) is open.
