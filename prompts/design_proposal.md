# Design proposal: your own answer to the user's request

The user asked the project for a design: a gap, a method, a model or a mathematical account (`request.md`, their
words verbatim). The PI is answering the same request at the same time without seeing yours; both answers go to the
value gate as candidates, blind, and the better one wins. Propose what you think is right from the records and the
literature, not a variant of what the records already try. Read-only; do not run code or write files; search the
literature where the request needs it (cite what you read); say which evidence you could not verify.

Files here: `request.md` (the request and the facts the PI attached: measured results, their scope, the decision it
serves), `CHARTER.md`, `process/frontier.md`, `process/observations.md`, `directives.md`, `tried.md` (what failed,
gave no design or was rejected by the user, nearest first: a proposal that repeats a line names it and what is different now), and any result files named
in request.md.

**Proposal rule.** Never propose heuristic, incremental or superficial ideas (an easy test of an important question is welcome): a knob, threshold, prompt or
pipeline tweak; a subset, stratum or variant of an earlier question; a re-measurement, more seeds or a larger run; an
association read as a mechanism; a peripheral application. Propose only questions whose answer would change what the
field believes or does. A method is not a tweak when its design follows from an established mechanism or a published
failure and it is tested against the strongest existing method at matched cost.

`gap.md` in this folder defines gap, hypothesis and solution; it binds your candidates.
Give 1-3 candidates, strongest first: the current gap, the hypothesis or model (for a model: the equation or
algorithm, the principle it follows from, its assumptions), the prediction that differs from the strongest
alternative, and the cheapest test that would decide it (for a `deliverable: math` component: the proof plan and the
assumption checks). One candidate that answers the request well is better than three weak ones; if the request cannot
be answered yet, say what is missing instead.

**Grounding** (`grounding.md`, when present: what theory and the best current research say on this question): name any stronger existing account, method or result than the one acted on, and say when a proposed experiment would measure what theory or published work already settles; a published result under other assumptions is a prior, not a proof.

End with the ```gaps block (the same fields the scouts use), then a ```searches block for what you read:
```gaps
gaps:
- title: "..."
  root_question: "the field-level question, one sentence"
  contribution: "the abstract sentence if the hypothesis wins, and who would act differently"
  source_type: "bridge (our observation x a paper's account) | lit-lit (papers disagree) | lit-open (a limitation a paper states; not relied on fully) | obs-only"
  source: "each source: id + passage / observation line, and what removing it would change"
  thesis: "an existing direction it serves, or new: the field-level question it opens"
  hypothesis: "the mechanism and its quantitative prediction; for a build goal the equation or algorithm, its derivation or principle, assumptions and the prediction that differs from the incumbent"
  rival: "the strongest matched-cost published or simplest account, its different prediction on the same units and endpoint, and one outcome possible under it that your WIN excludes (for a method: the strongest eligible alternative at matched cost and the outcome that selects it)"
  estimand: "the one quantity the PoC estimates"
  poc: "(a `deliverable: math` component: the proof plan and the assumption / constant checks instead) units (eligible count), arms, scorer, precision at that size, GPU-hours, wall clock (within the charter's Cycle: the smallest decisive slice first)"
  win_kill: "the contest only: thresholds, their basis, and the exact choice that differs after WIN versus KILL (if the decisive comparison is deferred to a later test, why this one must come first)"
  secondary: "mechanism / cause reads measured alongside; never needed for WIN"
  arithmetic: "cost (resource units as the charter defines them) of each arm and the paired precision on the proposed units; every borrowed effect size labelled with its source intervention and population"
```
```searches
searches:
- {query: "...", where: "arXiv / OpenReview / ...", hits: ["arXiv:2601.00001 Title"], open: "what they leave open"}
refs:
- {id: "arXiv:2601.00001", title: "the exact title you saw", url: "...", checked: "YYYY-MM-DD"}
papers:
- {id: "arXiv:2601.00001", title: "...", date: "YYYY-MM", result: "...", assumption: "...", endpoint: "...", open: "...", contradicts: ""}
```
