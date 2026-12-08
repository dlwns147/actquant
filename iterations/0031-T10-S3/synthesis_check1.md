I've finished reading everything, including the thread map and directives. Here is the verdict.

## Summary

I checked the synthesis for iteration 31 (stage S3, thread T10 on C-0039) against both candidates and both reviews. C-0039 is the hypothesis that the knapsack allocation has more total final-hidden-state error than `s0le`, the J-search pick, but less error along the directions that separate the likely next token from its competitors.

The scientific body is faithful:
- **Every substantive hypothesis is carried into the ledger.** That is all four from Candidate A and all six from Candidate B, including the boring ones (noise and outliers).
- **The archived numbers match the record.** The centred-logit error values (TR, 1.516e5 vs 1.427e5 and 6.879e4 vs 6.657e4) match `context/PROJECT_recent.md`, and so do the top-two-gap concordances.
- **Both reviews' fatal points were handled.**
  - Review R1 said Candidate A left out the archived TR and dm² readings. The synthesis adds them.
  - Review R2 said Candidate B's K-sweep cannot identify a mechanism from where its sign changes. The synthesis demotes the sweep to descriptive and reports it in both projected-energy and logit-gap forms.
- **The pair-difference identity is stated correctly**, with the factor (2n)⁻¹.

I reject anyway, for two validity problems and two smaller ones:
1. The `threads` block maps nine problems that belong to other threads or to main.
2. The brief leaves out the main output of this stage, the new hypothesis set.

I'm fairly confident about problem 1. Problem 2 is a judgement about what the PI needs.

## Findings

**1. The `threads` block reaches outside this thread's scope, and nothing in the body supports it.** T10's scope is C-0039 alone. The block also adds rows for C-0011, C-0014, C-0015, C-0016, C-0019, C-0020, C-0021, C-0035 and C-0036, and names key hypotheses for them. Neither candidate nor either review proposed these, and the synthesis body never discusses them. Several duplicate threads that already exist:

| Row in the block | Existing thread with that scope |
|---|---|
| C-0020 → C-0024 (TREC class-preference offset) | T01 |
| C-0015 → C-0032 (calibration draw) | T04 |
| C-0035 → C-0034 (key precision predicts retrieval loss) | T06 |
| C-0016 → C-0041 (compression corrects FP16 reference errors) | T09 |

Applying the block could create duplicate threads or re-prioritise other threads' work. That breaks the shared rule against redoing work another thread owns.

**2. The brief leaves out the hypothesis set.** The point of S3 is to produce competing hypotheses, and the synthesis adds seven ledger entries, C-0057 to C-0063. The brief names none of them. Nor does it say what the synthesis itself concludes about measurement:
- The queued E-0018 (matched competitor substitution) can separate only one of the eight explanations.
- The best first measurement across all of them is E-0011's paired per-prefix total and own-projected energies, kept with document ID, FP16 margin and absolute position.

A PI who reads only the brief would not learn that noise, outliers, confidence strata and long-context accumulation are live rivals to C-0039.

**3. The `refs-jsonl` block adds three papers no one located this session.** They are HELMET (arXiv:2410.02694), LongBench (arXiv:2308.14508) and Lost in the Middle (arXiv:2307.03172). They are carried over from the research overview and are already in `knowledge/literature/refs.jsonl`. Neither candidate nor either review searched for them. Common rule 2 allows only papers located in this session in a refs block. These are real papers, so this is a hygiene problem rather than fabrication.

**4. One small attribution problem, one readability gap.**
- The synthesis says *Flat Score, Amplified Failures* (arXiv:2607.27275) "reports process-level damage". Candidate B described a zero-mean margin-noise model in which damage concentrates on thin-margin decisions, and Review R1 checked that description. No input supports "process-level".
- The synthesis body never says what the knapsack allocation is: an unchanged multiple-choice knapsack over FP16-referenced per-layer sensitivities. An outside reader needs that once.

## What passes

- **Dropped items all have reasons.** These include B's K-crossing ranges, B's built-in check that the full-vocabulary end reproduces archived TR, and B's use of panel concordance as evidence about this one pair.
- **Conflicts become actions, not arguments.** Each one is resolved by a zero-GPU-hour step: inspect the E-0011 manifest, compare donor types, read the paired intervals.
- **No claim is upgraded.** All seven new claims are `hypothesized` with empty evidence, and their IDs run from C-0057 in sequence.
- **The research overview is honest.** Its "established" section lists only verified papers. It labels every hypothesis "reasoning only" and lists the closed directions.

```verdict
approved: false
issues:
  - "The threads block maps nine problems outside T10's scope (C-0011, C-0014, C-0015, C-0016, C-0019, C-0020, C-0021, C-0035, C-0036) that neither candidate nor either review proposed and the synthesis body never discusses. Several duplicate existing threads: C-0024 is T01, C-0032 is T04, C-0034 is T06 and C-0041 is T09. Restrict the block to C-0039, or justify each extra row in the body and confirm it does not duplicate an existing thread."
  - "The brief does not name the seven new competing hypotheses C-0057 to C-0063 (current competitors, leading token, shared plausible tokens, confidence strata, document sampling, extreme positions or channels, long-context KV accumulation). It also omits the synthesis's conclusion that E-0018 separates only one of the eight explanations, and that E-0011's paired per-prefix total and own-projected energies, kept with document ID, FP16 margin and absolute position, are the best first measurement. Add both to 'What changed' or 'Next', each hypothesis with a short description."
  - "The refs-jsonl block adds HELMET (arXiv:2410.02694), LongBench (arXiv:2308.14508) and Lost in the Middle (arXiv:2307.03172), which were not located in this session by any input. Common rule 2 requires refs to be papers located this session. Remove them from the block; they are already in knowledge/literature/refs.jsonl."
  - "The literature paragraph says Flat Score, Amplified Failures (arXiv:2607.27275) 'reports process-level damage'. Candidate B and Review R1 support only the description that the paper models quantization as zero-mean noise on logit margins, so damage concentrates on thin-margin decisions. Use that wording."
  - "Define the knapsack allocation once in the synthesis body (the unchanged multiple-choice knapsack over FP16-referenced per-layer sensitivities), so an outside reader can follow sections 1 to 3."
```