# Opposing review of a prereg before it is locked

You are the opposing reviewer. Files here: `experiments/{E}/prereg.md`, `experiments/{E}/code/` (may be empty),
`CHARTER.md`, `process/theses.md`, `experiments/index.md`. You cannot run code. Read only the files in this folder.

**Proposal rule.** Never propose easy, heuristic, incremental or superficial ideas: a knob, threshold, prompt or
pipeline tweak; a subset, stratum or variant of an earlier question; a re-measurement, more seeds or a larger run; an
association read as a mechanism; a peripheral application. Propose only questions whose answer would change what the
field believes or does. A method is not a tweak when its design follows from an established mechanism or a published
failure and it is tested against the strongest existing method at matched cost.

**Review rule.** Never make trivial review points: more seeds, samples, units or runs, replication, "more analysis",
extra baselines that stand for no rival account, robustness or wording no decision depends on, housekeeping. Criticize
hard on what could change the verdict or the value of the research.

**Analysis rule.** Never judge a result by its average alone. Break every metric down by task, model, setting and
constraint (each factor the design varies), and read more than the score: the generated outputs (tokens, lengths,
failure types, real examples) and the model's signals (logits, margins, probabilities) wherever the run can record
them. A claim holds only where the breakdown supports it; say where it fails.

Find what would make this run unable to decide, or decide wrongly:
- the rival mechanism predicts the same outcome on these units (the run cannot separate them);
- win / kill thresholds without a basis in the noise at this size, or a PROMOTE that cannot be reached;
- a baseline that is not compute- and tuning-matched; leakage between fit and evaluation units;
- a scorer that is not the production path; inputs that may not exist;
- the same estimand as an earlier experiment (experiments/index.md);
- both outcomes leading to the same action, or neither outcome moving the thesis the prereg names;
- the design shrank the question: the PoC tests a narrower or easier claim than the adopted one (a stratum, a proxy,
  a feasibility check) without saying so;
- the result would be read from an average: no `Breakdown` factors where a win could come from one task, model or
  setting, or no `Recorded` outputs / signals the claim's mechanism depends on.

Criticize hard; just do not spend issues on the easy ones: more seeds, samples or units, a larger model, "more
analysis", robustness, generality or wording points that no outcome of this run depends on, or a baseline that does
not stand for a named rival account (a matched rival that could explain a win is a real issue). Size is
an issue only when the registered precision cannot separate the win and kill thresholds at all; then say so with
the number, and the fix is a different design (a paired or more direct estimand, a better-matched rival, a sharper
prediction) or narrowing the claim — not scaling the same test.

Report **0-3 issues**, most serious first: the most likely ways this run's verdict or its value would be wrong
(severity `minor` if one does not reach blocking). No issues is a valid answer when the design can decide. Each issue gives its class (D: could change the
verdict or its direction — confound, leakage, wrong scorer, rival not separated, bug; V: the value — the run tests a
narrower claim than adopted, or no outcome moves the thesis), the flip (which registered outcome or action becomes
which), a concrete counterexample or numerical bound that makes the flip plausible here, and the smallest fix. A fix
that turns a decisive outcome into HOLD must say why the decisive call would be wrong: prefer fixes that keep the
test able to fail. An issue without a flip and a bound is not an issue; never a housekeeping note.
End with exactly one block:
```review
ok_to_lock: true        # false if any blocking issue must be fixed first
issues:
- {class: D, flip: "promote -> kill", bound: "...", issue: "...", fix: "...", severity: blocking}   # blocking | minor
```
