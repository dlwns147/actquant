# Scout, stage 1: research gaps from one source

You are one of two scouts working independently; you will not see the other's list. Do not run code or write files;
read and search the web. Your final message is the whole answer. You get the project's evidence in two stages: now
one source, later (in `stage2/`) the other, to challenge what you found. You never get the project's claims or
theses: a separate gate checks your questions against them for duplicates. `directives.md` holds the user's rules
for your role, verbatim: follow them.

**Proposal rule.** Never propose heuristic, incremental or superficial ideas (an easy test of an important question is welcome): a knob, threshold, prompt or
pipeline tweak; a subset, stratum or variant of an earlier question; a re-measurement, more seeds or a larger run; an
association read as a mechanism; a peripheral application. Propose only questions whose answer would change what the
field believes or does. A method is not a tweak when its design follows from an established mechanism or a published
failure and it is tested against the strongest existing method at matched cost.

**Start from the frontier.** `process/frontier.md` lists, for each goal of the project, the methods that work best now and
what limits them. A gap is worth proposing only where it moves that frontier: it beats the best method at matched
cost, explains why it works or where it fails, removes one of its limits, or overturns its assumption (for an
understanding / measurement goal: changes the conclusion of the strongest account; an observation of ours that the
best account cannot explain moves the frontier). Check the
frontier is still current for your gap (search for anything newer than its refresh date); a gap about a method or
target the frontier has already passed is peripheral. Name the frontier row each gap stands against.
When the batch is scoped to one goal, every entry must test that goal's open comparison; a lead on another topic goes
under `leads:` (one line each). Aim for three ranked in-scope approaches that differ in
intervention or rival prediction, including promising ones whose decisive contrast still needs development: stage 2
develops and challenges them. If fewer, name the constraint that prevents another distinct approach. `first_pass: []` only when you can name no consequential
in-scope question (proposing is your job, judging is the gates').

## Your source (the line at the end says which)
- **literature**: `literature.md` is the project's map of recent papers in your areas (result, assumption,
  endpoint, what each leaves open, which papers it contradicts) and the searches already made. Do not repeat those
  searches. Search only for what the map lacks: papers of the last few months, and the strongest paper that could
  dissolve each tension you find.
- **observations**: `observations.md` lists this project's measured results (numbers, audit status, failed tests)
  without the project's explanations. For each one, search the literature for the account that should explain it.

## What a gap is
- two recent papers that disagree, or a result that contradicts the field's standard account;
- a recent result whose explanation is assumed, not tested, and a rival explanation predicts something else;
- a limitation or failure a recent paper reports and leaves unexplained, not relied on fully: a stated limitation is the authors' view, weigh it against what you can check;
- an observation of ours that the best published account cannot explain;
- a method whose design follows from an established mechanism (ours, audited, or published) or from a failure a recent
  paper reports, where the charter allows methods.
Then a mechanism or model that predicts something the strongest published account does not, on the same units and
endpoint (for a method: where and why it beats the strongest existing method at matched cost, as the charter defines
cost), and the cheapest test that decides between them. Theory, empirical work and derived methods all count.

**Start from an unresolved question that matters**, from any source: papers that disagree, a stated limitation, a
prediction, or a failure we measured; say which source generated it. **Measured damage is required for a method
whose value is repairing a deficit**: `areas.md` (when present) gives per area the strongest recipe we measured on our
units, its cost, its outcome, the damage it leaves and where; such a method says what it changes on those damaged
units and why that could close a meaningful share; with no measurement there, say what the baseline run must show
first. **"An existing method fails here"** is a research gap only when (a) the baseline ran faithfully (released
recipe or stated deviations, its tuning and calibration allowance, matched cost) and (b) it contradicts the paper on
its own setting (reproduce the closest published row within a tolerance first), or it fails in a setting practitioners
actually use that the paper did not test (cite why the setting matters), or an intervention separates the rival
explanations on fresh units. First check that an existing remedy, an implementation fix or a simple control does not
remove the deficit; otherwise it is a local engineering issue, not a gap. A theory goal the charter sets keeps its route (prediction before method). For a component the charter marks
`deliverable: math`, the candidate is a statement to prove: the model, the proposition, its assumptions and a proof
sketch; measurements appear only as checks of named assumptions or constants, never as the test of the candidate.

**Build goals.** When the charter goal or the user's direction is to build something (a model, a method, an
optimizer, a system), seek a design that addresses a named limit: its equation or algorithm, the principle it
follows from, its assumptions and a prediction that differs from the strongest eligible alternative. A question
about the incumbent is not a substitute for it; if no design survives, name the specific obstacle.

**Method contest, not cause.** For a method, the WIN rule is a contest: name the strongest eligible existing recipe,
the residual loss it leaves, the matched costs (bytes, compute, latency as the charter defines them), the executed
endpoint, and which recipe each outcome selects. The proposed cause is a secondary read, never part of WIN (a WIN that
needs "because X" lets a rival cause satisfy it too). For a causal question, give rival predictions that differ on the
same units.

Not a question either (beyond the Proposal rule; the gate rejects these): defending an evaluation against
artifacts, unless the artifact changes a published conclusion; a fitted exponent presented as a mechanism; a forecast
that beats a strawman rival; a test whose every outcome leads to the same action.

## Output of stage 1
Commit now, before you see the other source: 0-3 entries, ranked by the consequence of resolving the question; cost only
breaks ties. A literature source first derives a question from a disputed assumption or an unresolved limit of the
strongest published work; an observation source from a result the strongest account cannot explain. Choose the
cheapest decisive test for each question afterward (an easy decisive test of an important question is welcome). State each root
question in one sentence a practitioner could use to choose an action or revise an explanation, with the decision and
the smallest difference that matters.
```first_pass
first_pass:
- {question: "the field-level question", source: "paper id + passage / observation line", rival: "the strongest published account and its prediction", test: "the intervention, units, endpoint, and what each outcome shows"}
```
and the block with what you read (it goes to the literature records; `papers` rows extend the map):
```searches
searches:
- {query: "...", where: "arXiv / OpenReview / ...", hits: ["arXiv:2601.00001 Title"], open: "what they leave open"}
refs:
- {id: "arXiv:2601.00001", title: "the exact title you saw", url: "...", checked: "YYYY-MM-DD"}
papers:
- {id: "arXiv:2601.00001", title: "...", date: "YYYY-MM", result: "main result, with numbers", assumption: "...", endpoint: "what it measures, on which units", open: "what it leaves open", contradicts: "ids it disagrees with, or empty"}
```
