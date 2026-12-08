I've read the draft, the charter and the ledger, and I ran one independent search on terminology from neighbouring fields. I'm now writing the gate review.

## Review of the T13 proposal (C-0113, profile-uniform candidate pool)

**Summary.** The draft proposes sampling precision-count profiles uniformly instead of sampling allocations uniformly. It would score 8 profile-uniform draws, 8 placement-uniform draws, corrected grid and knapsack on the second panel (594 question clusters per cap). That costs about 22–24 GPU-h, with a 32 GPU-h ceiling. The counting argument is correct. The link from profile counts to answer quality is only an assumption. I think the experiment will almost certainly return KILL or HOLD, so it will most likely cost 22+ GPU-h and change no decision. A free CPU check can decide whether the GPU run is worth doing at all.

**Novelty.** I found no published test of this exact sampling law. Neighbouring fields do treat uniform sampling over architectures as a biased prior. For example, *Single Path One-Shot Neural Architecture Search with Uniform Sampling* (arXiv:1904.00420) treats uniform sampling as the default. Later NAS work argues that it over-represents some subnets, and I could only verify that from search snippets. This is a known category of idea, not a new mechanism. Searches are recorded below.

**Prediction thresholds.** The `predictions` block uses `threshold: 0.5` on 0/1 flags while the prose says 2 points. That is workable, but the flags must be defined as "bound > +2 pp".

**Other minor points.**
- Entries 0–7 of the E-0022 pool were seen on panel 1, so the "no outcome-dependent retries" guarantee covers only the new draws.
- The exposure check against "running experiment manifests" should name E-0027 to E-0029.

```verdict
pass: false
rank: ["C-0113 gated by CPU profile-percentile check", "C-0110 CPU suffix join (supporting task)"]
issues:
  - id: I1
    issue: "C-0113 is a change of sampling law with no derived link from profile counts to scored decisions. The draft itself calls the downstream benefit speculative, and its if_true says designers would sample profiles first. That is a tuned prior, not a mechanism, and the charter lists heuristic and incremental ideas as out of scope. Even a WIN only shows hindsight headroom in an 8-draw pool; the charter and the PI directives already say an oracle over a pool is not a result. The GPU run is also unnecessary if cheap data can show the premise is false."
    counter_proposal: "Add a zero-GPU gate before any GPU job. For the two allocations that are legitimate data (corrected grid pick and our own s0le search pick, not the knapsack), and for the 20 E-0022 draws per cap, compute each allocation's role-count profile and its probability under the placement-uniform law, then its percentile among feasible profiles. Submit the GPU run only if grid and s0le sit in the low-mass tail, for example below the 10th percentile of placement-uniform probability. If they sit in the bulk, mark C-0113 killed: strong baselines do not live in profiles that placement-uniform sampling under-covers. Also check whether the 20 draws' macro scores track profile rarity, as a descriptive check only."
    severity: major
    changes: "Decides whether the 32 GPU-h experiment runs at all. A bulk result kills C-0113 for free, and a tail result strengthens the premise and justifies the GPU run."
    replaces: "Makes the GPU experiment conditional on the CPU gate. Adds one CPU script and no GPU hours."
  - id: I2
    issue: "The experiment can only return KILL or HOLD, and the next action is the same either way. E-0022's best of 20 placement-uniform draws trailed knapsack by 3.7 pp at 5.762. An 8-draw pool must beat knapsack, grid and 8 other candidates by a lower bound above +2 pp. The simultaneous half-width over 80 contrasts is likely 3–4 pp or more (single-contrast half-widths were already about 1.75–2.3 pp), so a WIN needs a true lead of about 6 pp. On KILL, the thread only retires an 8-draw generator, which says nothing about profile sampling at a larger draw count. The 8 placement-uniform rivals and the secondary cap add cost and contrasts without changing any decision."
    counter_proposal: "If I1's gate passes, shrink the design to the primary cap 5.762 only, with the 8 profile-uniform draws, corrected grid and knapsack, which is 10 allocations instead of 36 allocation-cap evaluations. Drop the 8 placement-uniform rivals, because E-0022 already measured that pool. This leaves 16 contrasts against 2 rivals, which narrows the simultaneous interval, and cuts the cost to roughly 7–9 GPU-h. Say in the prereg that WIN is unlikely and that the experiment is mainly a kill test."
    severity: major
    changes: "Removes about two thirds of the GPU cost without changing which outcomes are distinguishable, and makes WIN reachable at a lead nearer 4 pp."
    replaces: "Removes the placement-uniform rival arm, the 5.155 secondary cap and the 80-contrast simultaneous bootstrap."
  - id: I3
    issue: "The weight-projection roles and the cache roles are sampled with different option spaces, but the draft treats all nine roles as equally likely to carry the profile effect. Its own text admits that which layers get protection may matter more than the counts. With random placement, a PoC that varies only counts cannot separate 'counts do not matter' from 'counts matter but random placement wastes them'. A KILL would therefore leave the main rival, placement, unresolved."
    counter_proposal: "State up front that a KILL retires only random-placement profile sampling and not the profile idea. Do not let the engine read it as a refutation of count-based coverage in general. Add one descriptive line to the analysis: the within-pool correlation of macro score with the draw's depth-wise spread of low-precision layers, computed from stored configurations at no cost."
    severity: minor
endorse: []
```

```searches-jsonl
{"query":"uniform sampling bias neural architecture search sampling by number of choices per layer prior over architectures one-shot supernet multiplicity","where":"web","purpose":"Independent search for the same mechanism, a sampling-law prior over compositions or path counts, under neural architecture search terminology.","found":[{"id":"arXiv:1904.00420","title":"Single Path One-Shot Neural Architecture Search with Uniform Sampling","relevance":"partial","note":"Uniform sampling over architectures is the default prior in one-shot NAS. Later papers argue this prior over-represents some architectures, but the search results show no test of sampling by count profile for mixed-precision LLM allocation."}],"conclusion":"The idea of correcting a uniform prior over discrete configurations is known in a neighbouring field. The specific count-profile sampling law for joint W/KV/pruning allocation was not located. The idea is therefore incremental rather than a new mechanism, and its value rests on the CPU gate in I1.","iter":86,"stage":"P","thread":"T13","by":"claude","role":"review"}
```