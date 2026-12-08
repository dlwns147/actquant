**Review of the draft for C-0094 (stage P gate, one round)**

The draft asks whether the second-lowest-J allocation in the 520-row Qwen3-8B grid beats the grid winner on fresh six-task items, at 5.155 and 5.762 GiB. I think the question is cheap to ask but weak for this charter. The two pairs are near-ties in J, and the test as written cannot return a clean KILL when the true gap is about zero. The draft also adds no search metric or method, and it spends the scarce fresh-item pool on a question that doesn't need it. I would run a cheaper version and rank it below any candidate that proposes a metric or method.

**Novelty search (different terminology).** The idea is a top-k "selection regret" check on a proxy ranking. It is known as a concept, but not for this joint W+KV+pruning setting.
- "Can Small Training Runs Reliably Guide Data Curation? Rethinking Proxy-Model Practice" (arXiv:2512.24503) defines top-k decision regret: the gap between the best candidate in the proxy's top-k and the global best.
- "Beyond Scalar Sensitivity: Activation-Aware Mixed-Precision LLM Quantization with Cross-Layer Refinement" (arXiv:2609.25916) treats proxy-misranking regret of a mixed-precision allocation as a knapsack problem.
- EMQ (arXiv:2307.10554), a mixed-precision proxy paper, uses top-k Spearman correlation as its fitness function.
- I read these only through search snippets, so their claims are unverified beyond the titles.

So the draft's "empirical lower bound on joint-compression regret" is not new as a concept. It is only a measurement on our own grid.

**Does the draft hold up on its own terms?**
- **Significance.** C-0095 is a further measurement of our own earlier near-tie finding (the closed tiebreak and the T05 near-tie thread). If it is true, only we would act on it. A positive result says "J misorders two near-tied configs", but nobody can use that without benchmark labels, which the charter forbids in selection.
- **Prior.** At 5.762 GiB the J gap is 0.000233, about 1.3% relative. Expecting a downstream advantage above 2 points from that is a low-prior bet. The most likely outcome is a tie.
- **No method.** The PI directive asks for competing, theory-derived metrics or methods. The draft proposes none, and the "move toward a method" rule is also unmet.
- **Rank order.** The draft's own ranking puts calibration-draw instability second. That claim already belongs to T04, so it adds nothing here.

```verdict
pass: false
rank: [C-0095-cheap-variant]
issues:
  - id: I1
    issue: "The kill rule cannot fire in the most likely outcome. The draft's own size estimate gives a standard error of about 1.1 points, so a simultaneous (Bonferroni, 98.75th percentile) upper bound sits roughly 2.8 points above the observed gap. 'Upper bound below +2 at both caps' therefore needs an observed gap below about -0.8 points at both caps. If the true gap is near 0, as the near-tied J scores suggest, the outcome is HOLD, and the engine records no kill or promote. The PoC would most likely not change any claim status."
    counter_proposal: "Replace the pair of thresholds with a two-sided decision on the paired difference at each cap. Win: the simultaneous lower bound is above 0 and the point estimate is at least +2 points. Kill: both simultaneous intervals lie inside [-4.5, +4.5], which is the smallest effect this design can resolve. Then 'practical tie' is a reachable KILL, and the next action (stop investigating J near-ties) is stated in advance."
    severity: major
    changes: "Turns the most probable outcome (a tie) from HOLD into a KILL that closes C-0095. It also makes the +2 threshold honest about the detectable effect."
    replaces: "The win and kill rows with thresholds 2 and 2 in the predictions block, and the 'otherwise: keep hypothesized' row of the decision table."
  - id: I2
    issue: "The draft spends fresh items on a question that does not need them, and the fresh pool is the scarce resource. The prereg says the frozen diagnostic split has only 24 unused json_kv positions beyond the first 100. The fresh-item rule exists to protect locked prospective picks. Here the two runner-ups are chosen by stored J rank only and never by verdict data, so reusing already-scored verdict items only judges them, which the charter allows. The draft also scores four arms when two grid winners already have stored outputs."
    counter_proposal: "Score only the two runner-ups (rows 328 and 494) on the same 600 question clusters that E-0023 already scored for grid rows 344 and 89. Pair them against those stored winner outputs, and verify the prompt hashes and gold answers match (the draft already checked this for the 600 keys). Use the same code and A100-80GB hardware as E-0023, and run one greedy re-run of row 344 as a determinism check. This halves the GPU cost to about 1 GPU-hour, keeps the fresh pool and the reserved panel intact, and removes the freshness-certification step that can itself force a HOLD."
    severity: major
    changes: "Removes a failure path (freshness cannot be certified, so HOLD) without changing the question. Leaves fresh items available for a real prospective method trial."
    replaces: "The fresh-cluster manifest, the exclusion checks against E-0013 and E-0022, and two of the four scored arms."
  - id: I3
    issue: "The thread proposes no search metric or method, and C-0094 gets only one test of the weakest possible regret witness, the rank-2 allocation. The charter goal and the PI directive call for theory-derived candidates. The four 'competing explanations' table also does not separate its rows. Coverage and practical tie are not told apart by this experiment, and calibration noise needs a second experiment. If true, the best the result can say is that J misorders two finalists, which nobody outside this project can act on."
    counter_proposal: "Restate the thread around one derived quantity instead of a rank-2 audit. Add a claim that the grid's own paired-document disagreement can say in advance which finalists are ties. For each finalist pair, compute the per-document paired JSD difference from the stored calibration scores (CPU only), then its standard error across the 16 documents. The theory is that two finalists whose paired difference is below about 2 standard errors are statistically indistinguishable on calibration, so no J ranking can justify choosing between them. The prediction is that downstream differences between such pairs are also null. Run the same two-arm PoC from I2 as its test, plus the two stored rank-1 versus rank-2 comparisons at the other eight budgets if per-document scores are stored. If a pair with a large standardised gap shows a downstream reversal, J itself is wrong for that pair; if a tied pair shows a large downstream gap, calibration noise is hidden. This is a benchmark-free tie diagnosis, not a J variant and not a tiebreak rule. Before the PoC runs, check it against the closed uncertainty-band tiebreak graveyard row and state which part is new."
    severity: major
    changes: "Gives the PoC a falsifiable prediction about which pairs matter, rather than one unfalsifiable-by-HOLD pair. Whether the true gap is large or null, the next action changes: stop auditing near-ties, or build a noise-aware selection rule from the diagnostic."
    replaces: "The unconditional claim that the rank-2 allocation 'contains missed quality'."
  - id: I4
    issue: "The C-0089 pair inventory and the C-0090 answer-failure counts use a first-character prefix match that the draft itself says is chance-prone, and they give no mechanism."
    counter_proposal: "Mark C-0089 and C-0090 as supporting tasks (role: task) and do not give them threads or GPU time. Keep the stored-output counts as context only."
    severity: minor
endorse: []
```

```searches-jsonl
{"query":"proxy-based selection regret top-k candidates near-tied proxy score downstream gap mixed-precision quantization search","where":"web","purpose":"Check whether a within-pool top-k regret audit of a proxy ranking is already known, under neighbouring terminology.","found":[{"id":"arXiv:2512.24503","title":"Can Small Training Runs Reliably Guide Data Curation? Rethinking Proxy-Model Practice","relevance":"partial","note":"Defines top-k decision regret as the gap between the best candidate in the proxy's top-k and the global best. Read from the search snippet only."},{"id":"arXiv:2609.25916","title":"Beyond Scalar Sensitivity: Activation-Aware Mixed-Precision LLM Quantization with Cross-Layer Refinement","relevance":"partial","note":"Reported to treat proxy-misranking regret of a bit allocation as a multiple-choice knapsack problem. Read from the search snippet only."},{"id":"arXiv:2307.10554","title":"EMQ: Evolving Training-free Proxies for Automated Mixed Precision Quantization","relevance":"partial","note":"Mixed-precision proxy that uses top-k Spearman correlation as its fitness function."}],"conclusion":"The concept of top-k proxy regret is known; I found no work that measures it for joint weight, KV-cache and pruning allocation of a long-context model. The draft's check is a new measurement on our grid, not a new idea."}
{"query":"winner's curse model selection noisy validation score runner-up regret neural architecture search ranking proxy","where":"web","purpose":"Look for selection-bias and noisy-evaluation precedents under the terms used in architecture search.","found":[{"id":"doi:unverified","title":"Heed the noise in performance evaluations in neural architecture search","relevance":"partial","note":"Argues evaluation noise distorts architecture selection and averaging helps. I did not obtain an arXiv or DOI id, so this is an unverified recollection and is not put in a refs block."}],"conclusion":"Noisy-evaluation selection bias is a recognised issue in architecture search, which supports the near-tie-versus-noise question but does not answer it for this setup."}
```