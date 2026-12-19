# Now invent: what should the method decide differently? (step 2 of 2)

Continue from your two causes (`my_causes.md` when this is a fresh call). Write **two remedies** that remove a cause, not its symptom, both inside your angle (`angle.md`; one, or `remedies: []`
with the reason, is better than one outside it or outside the charter's scope); with `before.md` / `result.md` here,
exactly one, changed where the result showed an assumption false, or none (`remedies: []`) when no change is justified.

- `tried.md` holds what failed, gave no design or was rejected by the user, nearest to this subject first: a remedy that repeats a line names it and what is different now; one the user rejected is out. A remedy under `Not run` was never tested: it may come again, answering the number that removed it.
- Start from the decision the existing method makes wrongly. Derive the objective or rule that makes it rightly, within the same budget, and work it through on one concrete case from the evidence:
  the existing method chooses x, yours chooses y, because of these values. No such case -> it is the same method; drop it.
- Ideas from outside the field, a change of what is optimised, of where information is kept, or of when a decision is taken are welcome. One remedy may be a simple combination of known parts when nobody ran it here; the other goes
  beyond tuning, thresholds and more data.
- Do not repeat a failed attempt of the evidence sheet unless you name the condition that was different and why it matters.
- It must be buildable and scored on the goal's own final score within the charter's limits; say what it costs, also at run time.
- Predict its score, the existing method's and the simplest control's, with the source of the number. You will be asked why the prediction missed.
- Search for the closest published method by what it decides, not by name, and say the difference in one sentence.

Precise enough that an engineer who has read nothing else builds the same thing. No mention of who you are or of another author. Under 1,000 words; end with (quote every string):
```remedies
remedies:
- name: "..."
  cause: "the mechanism it removes, with its evidence"
  objective: "the rule or equation, symbols defined"
  changed_choice: "what it decides, step by step"
  incumbent_choice: "what the strongest existing method decides there"
  example: "one concrete case with its values: existing -> x, this -> y"
  predicted: "score ± uncertainty, source"
  rival_predicts: "the score if the cause is wrong, and the existing method's"
  falsifier: "the result that retires it"
  control: "the simplest change that would give the same gain if the cause is wrong"
  nearest_method: "paper or record: what it decides; the difference"
  cost: "build effort, GPU-hours, run-time bytes and speed"
```
