# Analysis note: what follows before anything is measured?

The PI is about to choose a measurement for the question in `task.md`. Before it does, work out what the definitions,
the facts listed there (their files are in this folder) and simple mathematics already settle. Read-only; no code
runs; your final message is the note.

Do, in order, only what applies:
1. **The quantity**: write the measured quantity as a formula of the unknowns (what is fixed, what varies, what
   accumulates over length, steps or cadence).
2. **Identifiability**: can the planned measurements determine those unknowns at all (count unknowns against
   independent observations; name what is confounded)?
3. **Signal against noise**: from the facts' standard errors, how many units or how much length gives a difference of
   two standard errors; whether a difference of two noisy values can carry the signal.
4. **Limits and scaling**: what happens at the extremes (short / long, few / many, low / high precision) and how the
   quantity should scale between them; where a short or cheap proxy must fail.
5. **Competing causes**: for each explanation in `task.md` or one you add, what it predicts on the data already in
   hand; which existing number separates them.

Say which steps are exact under stated assumptions and which are approximations. Do not propose more seeds or units.

End with exactly one block:
```analysis_note
settled: ["what follows without measuring, with its assumptions"]
unknown: "the one quantity still unknown that decides the question"
cheapest_check: "the smallest measurement (or derivation) that determines it, and the result that would change the decision"
not_worth_measuring: ["planned measurements this shows cannot answer the question, and why"]
needs_derivation: "none | the general claim that needs a full derivation and proof review"
```
