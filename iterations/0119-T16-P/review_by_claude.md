**Summary.** The draft proposes four ideas for making the multi-budget compression search (C-0114) spend fewer evaluations. The first is a rule that ranks proposals by how little memory they leave unused below a cap. I think the rule has little value as a research idea, because the trivial explanation, that more memory means a lower score, predicts the same result. I'd put the batch-gain method first and the repair idea second, and I'd drop the locality test. I'm moderately sure of this. I read the draft and the ledger text, but I did not re-open the archived traces.

## Novelty (independent search)
I searched under different terminology: multi-fidelity and constrained Bayesian optimization with batch selection across several budget thresholds. I found no paper on a boundary-proximity shortlist. The nearest work was constrained multi-fidelity BO (arXiv:2609.29941; arXiv:2610.10174) and EHVI batch acquisition, which the draft already cites. I did not open those two ids, so I list them as search hits, not verified papers. The rule is probably unpublished because it is too obvious to publish, not because it is open.

## Issues

**I1 (major): cap proximity is a restatement of memory monotonicity, and the target caps are at ceiling.**
- Calibration score falls as memory rises, so the best feasible proposal under a cap is almost always the one that uses the most memory under it.
- Historical score rank already recovers 100% at the two target caps (5.155 and 5.762 GiB), so those caps have no headroom.
- Any transfer "win" would come from the non-target caps, which the Charter does not score.
- A positive transfer result would therefore tell outside teams only that bigger configurations score better.
- Counter-proposal: demote this to a free control inside the batch-gain design, not a standalone PoC. Report it only on rounds and caps where score rank recovers less than 90%, and add the score-blind rival "most bytes under the cap".

**I2 (major): the replay metric does not address the problem C-0114 names.**
- C-0114 is about target picks arriving late, in rounds 149–174, and 162 of 200 batches improving no budget.
- "Gain recovered by 25 of 50 proposals per round" measures within-batch screening, not time to the incumbent.
- Counter-proposal: replay on both archives with the metric "evaluations until the final target-cap pick is first proposed and selected under the policy". Use only past-round information, and score the Llama trace as well as the Qwen3 one.

**I3 (major): drop allocation locality; make the batch-gain method the first PoC.**
- Exact-byte pairs with different distances to an incumbent are probably sparse, and the draft admits sparse overlap would leave the question unresolved.
- Batch-gain (candidate 3) is the only candidate that is a method with a stated theoretical property, a monotone submodular objective with a 1−1/e greedy guarantee. That matches what the Charter asks for.
- Its rivals are measured on the same forecast: cap proximity, singleton rank, and the existing resource-axis hypervolume acquisition.
- One-edit repair (candidate 4) is the qualitatively different second PoC. Its first step is an archive count of one-edit neighbours of larger-cap parents, which costs zero GPU-hours.
- Scope check: parents must come from our own search archives, never from the knapsack's configs.

**I4 (minor):** the mechanism text for batch-gain says "joint draw of complete candidate scores" but does not say which surrogate supplies them. The replay should fix one surrogate, the historical nearest-neighbour score predictor, so the forecast is not tuned per policy.

## Ranking and value
| Candidate | Value (1–5) | Reason |
|---|---|---|
| batch-gain-at-deployment-caps | 3 | A method with a stated guarantee, but a narrow extension of known batch hypervolume work. |
| one-edit-repair-from-larger-cap | 3 | A different generator, and a cheap archive count comes first. |
| cap-proximity-across-generators | 2 | A trivial memory-monotone rule, and the target caps are at ceiling. |
| allocation-locality-at-equal-bytes | 2 | Likely sparse data, and the outcome would not change the next action. |

No candidate is fatal. The attempt cap does not apply, since none has had two executed runs.

```verdict
pass: true
rank: [batch-gain-at-deployment-caps, one-edit-repair-from-larger-cap, cap-proximity-across-generators, allocation-locality-at-equal-bytes]
value: {batch-gain-at-deployment-caps: 3, one-edit-repair-from-larger-cap: 3, cap-proximity-across-generators: 2, allocation-locality-at-equal-bytes: 2}
retry_ok: []
issues:
  - id: I1
    issue: "Cap proximity is a restatement of the fact that calibration score improves with memory, and historical score rank already recovers 100% at both target caps, so a transfer win would show only that bigger configurations score better, at caps the Charter does not judge."
    counter_proposal: "Demote cap proximity to a control inside the batch-gain PoC; report it only on rounds and caps where score rank recovers less than 90%, and add a score-blind most-bytes-under-cap rival."
    severity: major
    changes: "A positive cap-proximity result would no longer count as a finding about the search method; it would only calibrate how much headroom the other policies have."
    replaces: "The standalone cap-proximity transfer prereg."
  - id: I2
    issue: "Recovered gain from 25 of 50 proposals per round measures within-batch screening, not the late arrival of target-cap picks (rounds 149-174) that C-0114 is about."
    counter_proposal: "Replay both archived traces (Llama eps_moo4_keep and Qwen3 elites_genome) with the metric evaluations until the final target-cap pick is first selected under each policy, using only past-round information."
    severity: major
    changes: "Whether the method is judged a search-efficiency gain (fewer evaluations to the same pick) or only a screening gain."
    replaces: "The pooled gain-recovery percentage as the primary metric."
  - id: I3
    issue: "Allocation locality needs exact-byte pairs with different incumbent distances, which are probably sparse, and a null result would not change the next action."
    counter_proposal: "Drop it; make batch-gain the first PoC against cap proximity, singleton rank and the existing hypervolume acquisition on one fixed surrogate, and make one-edit repair the second PoC starting with the zero-GPU archive count of one-edit neighbours of larger-cap parents."
    severity: major
    changes: "Which two candidates are designed (the top two by rank) and which next action follows."
    replaces: "The locality prereg."
  - id: I4
    issue: "The batch-gain mechanism does not say which surrogate produces the joint score draws, so policy differences could come from surrogate tuning."
    counter_proposal: "Fix the historical nearest-neighbour score predictor as the single forecast for all forecast-based policies."
    severity: minor
endorse: []
```

```searches-jsonl
{"query":"batch selection which candidates to fully evaluate multi-fidelity multi-constraint Bayesian optimization shared evaluations across several budget thresholds boundary-proximity heuristic","where":"web","purpose":"Independent search for a slack or boundary-proximity shortlist rule and for shared-batch selection across several thresholds, under constrained multi-fidelity BO terminology.","found":[{"id":"arXiv:2609.29941","title":"MF-SCBO : Multi-fidelity Scalable Constrained Bayesian Optimization","relevance":"partial","note":"Title taken from a search snippet; constrained multi-fidelity BO, no boundary-proximity shortlist and not opened."},{"id":"arXiv:2610.10174","title":"A Unified Information-Theoretic Approach to Constrained Multi-Fidelity Multi-Objective Bayesian Optimization","relevance":"partial","note":"Title taken from a search snippet; constrained multi-objective BO, not opened."}],"conclusion":"No published work found on a cap-slack shortlist or on one batch serving several deployment caps; the nearest rivals are constrained multi-fidelity BO and EHVI batch acquisition. The rule is likely unpublished because it is a memory-monotone triviality, not because it is open.","iter":119,"stage":"P","thread":"T16","by":"claude","role":"review"}
```