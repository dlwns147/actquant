Checked the inputs (charter, directives, state, synthesis, claims, graveyard). Here is my independent vote.

**Reasoning**
- The S2 synthesis left only open **questions** (C-0014 to C-0021) and no candidate mechanism. The PI's 12-02 directive says hypotheses must come from named observations plus a stated theory. Going to S3 now would mean guessing a mechanism after the fact, from cells we already lost. [INFER]
- The top two shortlist items are CPU-only and should be preregistered as diagnostics. That is S1, which needs only calibration to have passed, and it has.
  - **C-0014: fresh-item inventory and joint paired power against both baselines at 5.155 and 5.762.** Every prospective §7 trial depends on it, and so does the decision on whether C-0011 can be tested at all. [OBS:current/synthesis.md §5]
  - **C-0020: within-map class-pair ordering vs. a constant class offset on TREC.** This is the only shortlisted check whose prediction could tell the knapsack's above-FP16 gain apart as a mechanism. [OBS:knowledge/claims.jsonl C-0008, C-0013]
- C-0021, the blinded RAG entity adjudication, is also 0 GPU-h and can go in the same prereg as a secondary readout.
- The direct test of C-0011 (verdict-score a uniform sample) was costed at about 300 A100-h and shelved (G-0091). It is not affordable inside 150 GPU-h, so the power audit should come first to show what any affordable test could resolve. [OBS:knowledge/graveyard.jsonl G-0091]
- C-0015 (calibration-draw effects) and C-0016 (wins and losses against FP16) cost GPU time. They should wait until the CPU results show whether they are still needed.
- No fatal flaws are open, and the synthesis proposes nothing that the graveyard or the charter rules out.

```vote
next: S1
focus: [C-0014, C-0020, C-0021]
reason: "Preregister 0-GPU-h diagnostics (fresh-item and joint power audit, TREC within-map ordering vs offset, blinded RAG adjudication) to produce the observations S3 must start from"
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: [C-0017, C-0018]
kill_direction: false
exploration_exception: false
calibration_passed: null
escalate: false
escalate_reason: ""
```