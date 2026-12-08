**C-0024 (a constant class preference explains the knapsack’s TREC coarse accuracy gain) is refuted for the archived reference on the original label map.** In E-0002 (the held-out class-offset experiment), the knapsack still answered 21 more of 175 questions correctly at 5.155 GiB and 17 more at 5.762 GiB after fitting the reference’s class preferences on separate questions. Both paired 90% intervals clear the preregistered margin of 2 percentage points. [OBS:E-0002] The score-level conclusion is decisive for these runs. Attribution of the lower-budget **generated-answer** gain remains open, and the archived reference used bfloat16 arithmetic despite its FP16 label. [OBS:E-0002]

### Decision rule and engine record

The locked rule required every budget and fixed label map to pass three tests. The paired 90% intervals had to lie within ±2 percentage points for residual accuracy and ±0.02 for the change in area under the receiver operating characteristic curve (AUROC). The upper bound on \(\kappa\), the fraction of squared pairwise log-odds change left after fitting offsets, had to be at most 0.10. A resolved breach in any required cell refutes universal offset sufficiency. Attribution to generated answers also required a generated gain and at least 95% decoder agreement in each contributing arm. [OBS:results_inbox/E-0002/prereg.md]

**No engine PROMOTE, KILL, or HOLD call is available.** The inbox contains no `verdict.json`. The recorded engine action sent the experiment to the inbox with `audit_pass: false` after three audit rounds. The audit identified a blocking overstatement about renamed-input identity and explicitly retained the original-map score result. My blind claim verdict applies the locked rule to that retained evidence. [OBS:prev/decision.yaml] [OBS:results_inbox/E-0002/audit_codex.md] [INFER]

### Independent numerical check

I joined the raw score files by question hash and recomputed the held-out accuracy residual and \(\kappa\) at all three split seeds. Each row uses the same 175 questions and one fixed model per arm. The seed columns are in order 17, 29, 43. The spread is the sample standard deviation across splits. The 90% intervals are the saved primary-split intervals from 10,000 paired question-bootstrap draws. Map 0 is the original fixed map. Maps 1–3 used rotations that varied by question and are descriptive. [OBS:results_inbox/E-0002/results/raw_scores] [OBS:results_inbox/E-0002/results/analysis/cells.json] [OBS:E-0002]

| Budget (GiB) | Map | Residual by seed (percentage points) | Mean ± SD (points) | Primary 90% interval (points) | \(\kappa\) by seed | Primary \(\kappa\) 90% interval | Mean ΔAUROC, primary 90% interval |
|---:|---:|---|---|---|---|---|---|
| 5.155 | **0** | 12.00, 11.43, 12.00 | 11.81 ± 0.33 | [6.29, 15.43] | .927, .952, .929 | [.902, .974] | .0213 [.011, .033] |
| 5.762 | **0** | 9.71, 10.86, 9.71 | 10.10 ± 0.66 | [6.29, 14.29] | .977, .969, .983 | [.950, 1.032] | .0215 [.013, .031] |
| 5.155 | 1 | 6.29, 6.29, 6.86 | 6.48 ± 0.33 | [2.29, 11.43] | .889, .913, .904 | [.861, .936] | .0200 [.010, .031] |
| 5.155 | 2 | 8.00, 8.00, 8.57 | 8.19 ± 0.33 | [3.43, 13.14] | .948, .960, .979 | [.923, .994] | .0250 [.014, .038] |
| 5.155 | 3 | 7.43, 6.86, 6.29 | 6.86 ± 0.57 | [3.43, 12.00] | .903, .910, .901 | [.870, .959] | .0262 [.016, .038] |
| 5.762 | 1 | 4.57, 4.57, 4.57 | 4.57 ± 0.00 | [0.57, 8.57] | 1.003, .999, .988 | [.979, 1.055] | .0180 [.009, .028] |
| 5.762 | 2 | 6.86, 6.29, 6.86 | 6.67 ± 0.33 | [3.43, 10.29] | 1.000, .981, .989 | [.970, 1.061] | .0190 [.011, .028] |
| 5.762 | 3 | 5.71, 5.14, 5.71 | 5.52 ± 0.33 | [1.71, 10.29] | .994, .968, .966 | [.957, 1.062] | .0232 [.014, .034] |

At 5.762 GiB on map 0, the knapsack scored 139/175 correct and the adjusted reference scored 122/175. Parsed generated classes agreed with constrained predictions on 98.9% of questions in **each** arm. This cell alone clears the available decoder check and breaches both the accuracy and \(\kappa\) margins. A separate gold-informed optimization also bounds the reference at 128–129 correct on these same questions, even when the offset can use their answers. Poor training-fold estimation is therefore an implausible explanation for the gap. [OBS:E-0002] [OBS:results_inbox/E-0002/results/analysis/offset_ceiling_endpoints.json] [INFER]

Every AUROC interval is positive and crosses +0.02. The ordering result therefore establishes neither equivalence within the registered margin nor improvement beyond it. The accuracy and score-residual breaches settle C-0024 independently. The claim ledger also describes a later five-fold, separately gold-fitted accuracy analysis. The reported residuals implement the locked two-fold score-shift analysis. [OBS:E-0002] [OBS:knowledge/claims.jsonl]

### Sanity checks, audit limitation, and follow-up

- **Known answers and noise.** The planted offset was recovered to a maximum pairwise error of \(2.45\times10^{-15}\) with zero residual accuracy. Doubling the scores preserved ranks and winners while giving \(\kappa=1\). Reversing the binary fixture changed AUROC from 1 to 0. Identical-input repeats on 24 original-map questions per arm, spanning all six classes, had zero observed score differences. Split sensitivity and measured repeat noise are too small to explain the original-map breaches. [OBS:results_inbox/E-0002/results/analysis/fixtures.json] [OBS:results_inbox/E-0002/results/analysis/repeat_noise.json] [INFER]
- **Generated answers.** The original-map reproduction recovered 138/175 correct for each knapsack and 119/175 for both the reference and the higher-budget search comparator. At 5.155 GiB, knapsack parsed-class agreement was 92.6%, 90.9%, and 93.7% on maps 0, 1, and 2. All three fail the 95% gate. The archive retained parsed classes and token counts only, so the discordant token sequences cannot be reconstructed from those records. [OBS:E-0002]
- **Report discrepancy.** The report infers identical archived renamed inputs from exact agreement on stored label scores for 63–68 questions per arm and renamed map. Different token sequences can yield the same stored scores. Only map 0 has historical input-hash verification for all 175 questions. Correcting the report and its generated provenance summary requires no new scoring. The three renamed conditions also lack direct repeat-noise measurements. [OBS:results_inbox/E-0002/exec_report.md] [OBS:results_inbox/E-0002/audit_codex.md] [INFER]
- **Execution deviations.** The known-answer fixtures passed after full scoring. The pre-run timing extrapolation was undocumented, and reconstructed use was 3.566–3.577 GPU-hours against the registered 3.000 GPU-hour cap. These affect execution compliance. The bfloat16 reference and question-varying permutations affect which scientific comparisons the data establish. [OBS:results_inbox/E-0002/audit_codex.md]

**Follow-up.** Correct the provenance report first. If generated-answer attribution matters, the smallest targeted run is the 5.155 GiB original-map comparison on the same 175 questions. Record the exact greedy tokens, terminated six-label scores, and input hashes from the same inputs for both arms. Apply the existing 95% gate and tabulate how decoder disagreements change the paired gain. A claim specifically about IEEE FP16 requires an explicitly verified FP16 reference run. Neither follow-up is needed to decide offset sufficiency for the archived original-map scores. [INFER]

```verdict
pass: true
claims:
  C-0024: refuted
issues:
  - issue: "The execution report treats matching archived label scores as proof of identical renamed inputs. Historical input hashes establish identity only on the original label map, which already refutes constant-offset sufficiency."
    counter_proposal: "Correct the provenance summary and execution report to describe renamed score matches as a consistency check. Use one fixed permutation across all questions and retain input hashes for any future fixed-map replication."
    severity: minor
  - issue: "At 5.155 GiB the original-map parsed-class agreement of 92.6% falls below the registered 95% gate, leaving attribution of the generated-answer gain unresolved."
    counter_proposal: "Repeat the lower-budget original-map comparison on the 175 archived questions with exact greedy tokens, terminated label scores, and input hashes recorded together, then reapply the registered agreement gate."
    severity: minor
  - issue: "The archived unquantized reference used bfloat16 arithmetic, limiting the direct conclusion to that reference."
    counter_proposal: "If the numerical distinction matters for the claim, score an explicitly verified IEEE FP16 reference on the same original-map questions and repeat the locked paired analysis."
    severity: minor
```