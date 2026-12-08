## Gate review of the draft for thread T12 (C-0073, grid comparator exceeds the memory cap)

**Summary.** The draft proposes a zero-GPU replay of the original grid picker. It checks whether a lower-edge eligibility rule (budget `b` is the bottom of a band running to 1.005·`b`) explains the archived overspends. It then re-picks from the same 520 scored rows under a hard cap. The preregistration is clean and cheap, and I expect it to run as written. My concern is value. The hypothesis it adds (C-0080) is a baseline repair, not a research idea, so it should be a task and not a claim. The draft also stops before the step that matters, which is scoring the repaired comparators against the knapsack. I'm moderately confident in this reading. I haven't run anything, and I couldn't open the archive paths from this session, so the draft's file-existence claims are unchecked.

**Novelty search.** I ran one independent search on equal-budget and hard-cap baseline comparison in mixed-precision quantization, plus rival terms for the same practice. The results confirm that matching every method to the same cap is the standard fair-comparison convention. They show no paper about a baseline that overshoots its cap, and no mechanism worth publishing. Nothing rival exists because there is nothing novel to rival. [INFER]

**Other observations.**
- The draft cites two arXiv papers as verified (KVTuner, arXiv:2502.04420, and Lost in the Middle, arXiv:2307.03172). Its `searches-jsonl` records show only bare-URL queries, with no search or fetch results. I didn't re-verify them. They are marginal to the argument.
- The ledger entry for C-0073 already says the overspends sit just under the 0.5% picker tolerance. It names that tolerance as the likely cause and links it to C-0037. So C-0080 restates the existing note, and its `if_true` ("researchers would replay the grid eligibility predicate") is the "only we would" answer. [OBS:knowledge/claims.jsonl]

### Issues

1. **I1 (fatal): C-0080 is a supporting task, not a research claim.**
   - Whether our own archived baseline obeyed its cap is a measurement of our own earlier artefact. Nobody outside this project would act differently if it were true.
   - It also uses up one of the thread's three `hypothesized` slots.
   - Counter-proposal: record it as `role: task`, with no hypothesis claim. Keep C-0073 open until the manifest exists. Run the CPU replay anyway, since it is cheap and gates every grid comparison.
2. **I2 (major): the draft stops before the question the charter cares about.**
   - The charter's success test needs grid and knapsack compared at equal memory.
   - Without a verdict-scoring experiment, the repaired grid picks never enter a comparison.
   - Counter-proposal: add a second preregistration, `Depends on: <replay> (promote)`. It would score the locked cap-feasible grid picks at 5.155 and 5.762 GiB on the verdict suite. It would report per-task results with generations and logits, paired against the knapsack and the J search pick `s0le`. Its win and kill rows would be the grid-minus-knapsack paired lower bound at each target. This is the "first test = idea against a measured rival" the stage requires.
3. **I3 (major): the replay's scored predictions are brittle.**
   - The win/kill threshold counts 12 exact checks. Any benign archive-label quirk, such as the two 0.001 GiB label differences the draft itself flags, drops the count below 11.5 and "refutes" the attribution.
   - The grid ran on Nov 23, close to the date C-0037 says the tolerance changed. A mismatch could come from a differently versioned picker and not from a wrong rule.
   - Counter-proposal: split the rows. Make "ten identities reproduce" the claim-bearing check. Report the two excess-byte checks and any label discrepancies as descriptive output. If a mismatch appears, require the replay to name the picker revision (by file date or git history) before any refutation is proposed.
4. **I4 (major): a hard cap can leave some budgets with no feasible grid row.**
   - The draft notes this possibility but doesn't say what happens next.
   - Counter-proposal: pre-state the fallback. If a target has no feasible row, report the minimum grid cost and the shortfall. Then drop that budget from the grid comparison and say so. Do not widen the grid or add rows, because that would turn this into a new search.
5. **I5 (minor): C-0043 and C-0055 get no experiment.**
   - Both are drill-downs into our own retrieval pilot (E-0013, the uniform-allocation timing pilot). Both also depend on prompt dictionaries that the draft says are unavailable.
   - Counter-proposal: demote both to `role: task`. Add a one-item check that the HELMET prompt records can be rebuilt by hash. Spend no further effort until that check passes. The draft's "one line, nothing new" treatment is acceptable.
6. **I6 (minor): the replay output should be reusable.**
   - Counter-proposal: write the manifest of locked architectures, with hashes and signed byte slack, to a stable path inside `results/`. The later scoring experiment then reads it by hash.

**Ranking.** The candidates, best first: the scoring experiment from I2 as a dependent follow-up, then the replay as a task, then the retrieval prompt-recovery task.

```verdict
pass: false
rank: [grid_cap_replay_then_score, C-0080, C-0055, C-0043]
issues:
  - id: I1
    issue: "C-0080 only explains why our own archived grid baseline overspent its cap, and the ledger note on C-0073 already attributes the overspend to the 0.5% picker tolerance. Nobody outside this project would act differently if it held, so it is a supporting task posing as a hypothesis, and it uses one of the thread's three hypothesized slots."
    counter_proposal: "Register the replay as a task with no hypothesis claim. Keep C-0073 open until the cap-feasible manifest exists, and run the zero-GPU replay anyway because it gates every grid comparison."
    severity: fatal
  - id: I2
    issue: "The draft ends at the CPU replay and never tests the repaired grid comparators against the knapsack at equal memory, which is what the charter's success test needs."
    counter_proposal: "Add a second prereg that depends on the replay (promote). It scores the locked cap-feasible grid picks at 5.155 and 5.762 GiB on the verdict suite, per task with generations and logits. The win and kill rows are the paired grid-minus-knapsack lower bound at each target."
    severity: major
  - id: I3
    issue: "The win/kill threshold of 11.5 out of 12 checks means one label quirk, such as the two 0.001 GiB label differences the draft itself flags, or a picker revision change around Nov 23, would count as a refutation of the rule."
    counter_proposal: "Make 'all ten archived identities reproduce' the only claim-bearing check. Report the two excess-byte checks and label discrepancies as descriptive output. On a mismatch, identify the picker revision before proposing refutation."
    severity: major
  - id: I4
    issue: "Under a hard cap the 520-row grid may have no feasible row at some budgets, and the draft does not say what happens then."
    counter_proposal: "Pre-state the fallback: report the minimum grid cost and shortfall, drop that budget from the grid comparison, and do not add rows or widen the grid."
    severity: major
  - id: I5
    issue: "C-0043 and C-0055 are drill-downs into our own retrieval pilot and depend on prompt dictionaries that were unavailable in this session, so they do not justify a research slot."
    counter_proposal: "Mark them as tasks. Add a one-item check that the prompt records can be rebuilt by hash, and do nothing further until it passes."
    severity: minor
  - id: I6
    issue: "The replay output is not specified as a reusable artefact for later experiments."
    counter_proposal: "Write the manifest of locked architectures, with hashes and signed byte slack, to a stable path in results/ so the scoring experiment reads it by hash."
    severity: minor
endorse: []
```