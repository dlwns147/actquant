I've read the two candidate proposals, both reviews, the synthesis and the relevant ledger entries. Here is my verdict.

**Summary.** The synthesis is faithful to both candidates and both reviews. Every substantive item is either kept, dropped with a stated reason, or turned into a resolving action that comes with a cost. Its preregistration is complete. I found no distortion, fabrication or overstatement, so I approve it.

## Checks

1. **Dropped items.** Nothing was dropped silently. Candidate A's items each have a stated fate:
   - The fresh-question replication is kept as shortlist item 2 (about 12 GPU-hours).
   - The content-free probe is kept as item 3.
   - s0le (the prose-fidelity search pick) is kept as a descriptive comparison. The synthesis explains why it is not used as a zero-offset control: equal accuracy can hide class gains and losses that cancel.
   - The "FP16 + best offset" ceiling is kept as a descriptive gold-label ceiling.
   - The proposed new claim C-0035 (the gain does not replicate on fresh questions) and the move of hypotheses to the graveyard are dropped. The reason given is that failing on fresh questions limits how far the result generalizes but does not refute the mechanism on the archived questions.
   - The 59% deficit figure and the unverified Zhao et al. citation are dropped, with reasons.

   Candidate B's measurement details are all carried into the preregistration: the paired-score fit, folds by question, refitting inside each bootstrap draw, the 95% gate on greedy-versus-constrained decoding, the ×2 scaling fixture, and the handling of the 0 to +0.02 AUROC overlap.
2. **Distortion or misattribution.** None. Numbers match the project log: 78.9% versus 68.0%, and s0le at 68.0% only at 5.762 GiB. Evidence tags stay as INFER or OBS. Nothing is presented as established.
3. **Conflicts.** All four disagreements become resolving actions with costs:
   - Fitting to winning labels versus fitting to scores is settled by a CPU fixture with a planted shift.
   - The κ_q scale (the root-mean-square version versus the squared version) is settled by checking the original registration and a CPU fixture, and both scales are reported.
   - The timing of fresh-question replication is settled by a forecast of interval width.
   - The next stage is settled by the stage map in `process/PROCESS.md`: S7 requires a preregistration lock that comes from S1.
4. **Review flags.**
   - The second review called A's winning-label fit and its aggregate-only decoder check fatal. The synthesis handles both: the paired-score fit is primary, and item-level agreement is required.
   - The second review asked for a count of paired rank reversals. It is included (metric 3, and the C-0026 prediction).
   - The first review found the wrong pointer on the 59% figure. The figure is omitted.
   - Neither review suspected fabrication.
5. **Machine-readable blocks.**
   - No new claim IDs are issued, so the next free ID (C-0035) is untouched.
   - Every claim stays `hypothesized`.
   - The preregistration has hypotheses, predictions, design, seeds, known-answer fixtures, metrics, a decision rule, a budget (at most 3 GPU-hours, under the 64 GPU-hour cap) and pseudocode.
6. **Readability.** IDs, arms (`finals:7`/`finals:13`, s0le), AUROC, FP16 and κ_q are all explained in the text. The brief has no evidence tags, YAML or A/B labels, and it is in English. It states plainly that no audited experiment supports the explanation. Its use of "knapsack comparator" and "TREC coarse" without definition is acceptable for this PI: these are project and dataset names, not new jargon.
7. **Research overview.** The synthesis has no `research-md` block, which is optional in S1, so there was nothing to check.

```verdict
approved: true
issues: []
```