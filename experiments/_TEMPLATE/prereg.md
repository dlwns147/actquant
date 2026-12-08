# Preregistration — <E-id>: <short title>

> Created by the synthesis of S1 or S6 and locked with `prereg.lock` (sha256) once the synthesis check passes.
> If the hash changes after execution, the engine treats it as a blocking issue. To change a design, create a new experiment.

**In plain words** (2–3 sentences for someone outside the project: what we test, why it matters, and what each
outcome would tell us):

- Type: diagnostic | discriminative | poc
- Target claims: C-xxxx, C-yyyy
- Code change: none            (none = only settings / configs of existing code | small | new)
- Depends on: none            (or E-xxxx: wait for that queued experiment's result; E-xxxx (promote) / (kill) / (hold) / (done): run only if it ended so — otherwise the engine cancels this one without a model call)
- Size: (required) the independent units (items, seeds, documents) and why they resolve the decision: expected noise per unit vs the win / kill thresholds
- Inputs: none                (every existing file or directory the run reads that it does not build itself: checkpoints, datasets, archived results, e.g. `/data/qwen3-8b-rtn4/`, `E-0012/results/traces.jsonl`; the engine checks they exist before the run and sends the design back if one is missing)
- Start from: none            (reusing code: the existing runner and what changes, e.g. `experiments/E-0072/code/run.py` (score_items), add a --bits flag)
- One-item command: none       (the exact command, from the repository root, that runs the pipeline on one real item, e.g. `python experiments/E-0072/code/run.py --n 1 --out /tmp/x.json`)
- Expected fields: none        (what that one-item run must produce, e.g. per-item `margin`, `called`, for both arms)
- Question (one sentence):

## Machine-readable predictions
The engine checks these against `results/metrics.json` and draws the prediction-vs-result chart. One row per
primary metric; `group` = the arm the prediction is about (as named in metrics.json), `direction` = below | above.
`vs: <rival group>` compares with the rival's mean (difference; `relative: true` = difference / |rival|, e.g. -0.10 =
10 % lower). **`role: win` / `role: kill`** make the engine call the idea after the run: every win row met and no
kill row met -> PROMOTE; a kill row met -> KILL; otherwise HOLD (`verdict.json`, top of `poc.md`). An idea's first
test (idea vs measured rival) must have at least one win row and one kill row.
```predictions
- claim: C-xxxx
  role: win                 # win | kill | (omit: shown, not used for the verdict)
  metric: tokens_per_problem
  group: ours
  vs: baseline              # optional: compare with this group's mean
  relative: true            # optional with vs: (ours - rival) / |rival|
  direction: below
  threshold: -0.10          # win: at least 10 % fewer tokens than the baseline
  why: "one sentence: what crossing the threshold would mean"
- claim: C-xxxx
  role: kill
  metric: accuracy
  group: ours
  vs: baseline
  direction: below
  threshold: -0.02          # kill: accuracy more than 2 points below the baseline
  why: "the idea is dead if it buys its gain with accuracy"
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|

## Design
- Manipulated variable:
- Controlled variables:
- Strongest simple baseline:
- Model / data (smallest that can answer the question):
- Seeds / independent items: (as many as the decision needs: state the smallest decisive effect and expected noise)
- Known-answer / sanity test: (plant a synthetic effect and check that the pipeline detects it)

## Metrics
- Primary (diagnostic, hypothesis-specific):
- Secondary:

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|

## Budget
- Max GPU-hours:
- Max wall-clock:

## Pseudocode
```
```
