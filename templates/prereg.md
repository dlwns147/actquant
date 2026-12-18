# {title}

- Id: {id}
- Gap: the open question, one line (with the reference that leaves it open)
- Parent: the claim / experiment this continues and what it leaves open (none for a new question); a variant of the
  parent says why its answer could change the parent's conclusion
- Premises: measured numbers this design rests on, each with its source experiment and audit status (none)
- Contrast: kind (attribution: one part's effect, the other parts matched | interaction | joint selection: every
  part of a shared budget chosen together) | what varies | what is held fixed (each setting the request, the charter
  or the claim is about, or that could change adoption: value, basis = user constraint | control | comparison
  <E/pN> that varied it | default, untested, and what the result then cannot decide) | the shared budget and the one
  unit part costs are converted to (charter `Component structure`)
- Reference: what every arm is compared to: the original, unmodified system by default; any other (a reduced,
  tuned or earlier variant) with its reason and what the result then cannot say about the original
- Author: codex | claude (PROCESS.md step 2; the reviewer is the other model)
- Design route: <batch> K<n>, or none   # PROCESS.md step 1, First test (a go result)
- accept_if: the gates' accept_if text, verbatim (none)
- Gate objections: design-route preregs only (PROCESS.md step 1, First test): every open value-gate objection, quoted, -> its correction in this body or the measurement that answers it (none)
- Strongest comparator: the strongest published method or account for this claim, and the run that tests it here, or
  why it is not run (then superiority over it stays unresolved, whatever the verdict)
- Published reference numbers: for the strongest comparator or rival account: paper / table / row, its published
  setting (model, data, metric, tuning, compute or byte budget) and numbers, how our run matches or differs on each,
  the reproduction tolerance (our run of their method vs their number), and any proxy or missing published endpoint
- Gate lines: the batch id and the gate's `shown` / `open` lines this prereg rests on (none for a non-gated run)
- Suite: vN of CHARTER 3b, and each deviation from it with its reason (none)
- Estimand: the one quantity this run estimates (used to find duplicates)
- Hypothesis: what we expect and why
- Rival mechanism: the competing explanation and the opposite prediction it makes on the same units
- Code change: new            # none | small | new  (none -> the PI submits; else an executor at the tier of PROCESS step 5)
- Inputs: every existing file the run reads (checked to exist)
- Units: what one independent unit is (item, seed); split if some units fit and others evaluate
- Units per arm: 200          # the scored units each predicted arm must have (independent units, never 1 aggregate row)
- Pairing: paired             # paired (same units in both arms) | independent | single arm
- Arms: ours, baseline (compute- and tuning-matched)
- Runs on: any             # any | the required execution target (device, host): every per_unit row carries
  `"ran_on"` read at run time from the runtime itself, never from config; score.py refuses rows that differ
- Scorer: the production scoring path (file and function)
- Breakdown: the factors every result is also read by (task, model, setting, constraint, ...): per_unit `by` fields
- Recorded: per unit, what is kept beyond the score (generated outputs, token counts, logits / margins / probabilities)
- Sanity test: a known-answer check and its tolerance
- Sample size: noise of the estimand at this many units (paired SD of the difference or binomial SD, source) and
  the smallest detectable difference under the registered test; must be below the win-kill gap, else redesign
- Test: one from the menu — paired difference: paired bootstrap 95% CI (score.py default: 2,000 resamples) or exact sign / McNemar
  test; independent arms: unpaired bootstrap CI; non-inferiority: one-sided 95% lower bound of the paired difference
  vs the margin; several comparisons: Holm. A custom test says why none of these fits
- Threshold basis: where the win / kill margins come from (noise at this size, the smallest difference that matters)
- Budget: GPU-hours cap; executor $ cap; wall clock to a readable result (<= the charter's Cycle) and, when this is
  one stage of a longer study, the decision this stage makes and the next stage it opens
- Where: SLURM partition / ssh host and the GPUs the PI assigned (CUDA_VISIBLE_DEVICES)
- Revises: E-old (a change after data), or none
- Decision table: every outcome region, HOLD and the boundary cases included -> its action; and the outcome
  reachable under the rival (if every reachable outcome leads to the same action, the prereg does not run)
- Probes needed: the facts a probe must measure before review 1 (none)
- Verdict of record: score.py rows | the locked analyzer in code/ writing results/verdict_record.json (when score.py
  cannot express the decision rule; name the analyzer; score.py then scores its 0/1 output rows `unit: rule` from
  prediction rows marked `rule: true, analyzer: code/<file>`)
- Reviewed: filled by the PI (review_N, sha256 <hash>; a baseline or feasibility check without design review: none (baseline brief) / none (feasibility brief))
- Fix-checked: filled by the PI (fixcheck_N, sha256 <hash>), or none

```predictions
- {role: win, metric: accuracy, group: ours, vs: baseline, direction: above, threshold: 0.02}
- {role: kill, metric: accuracy, group: ours, vs: baseline, direction: below, threshold: 0.0}
```

## Review dispositions
<!-- one line per review issue: - Review N issue k: accepted — <body clause> | removed — <what> | partial — <what remains> | rejected — why | measure — <probe> -->

## Revision history
<!-- superseded wording, moved here with the review that superseded it; - Revision N: date, what, why -->
