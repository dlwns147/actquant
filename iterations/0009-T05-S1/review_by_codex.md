Candidate B is the better design for C-0033, the claim that changing the search seed selects materially different compression allocations with nearly equal prose-fidelity scores but different benchmark performance. B varies the seed while holding the scoring documents fixed. A’s cheapest test varies the documents while holding one seed’s archive fixed, so its result cannot justify skipping the seed experiment. The design judgment is clear, but neither candidate establishes that a decisive test fits the 64 GPU-hour cap. [OBS:knowledge/claims.jsonl] [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER]

## Candidate A

**Fatal flaws.** The document bootstrap can estimate how often each *already visited* allocation minimizes \(J\), the prose-fidelity score, when the calibration documents are reweighted. It cannot estimate which allocations another search seed would visit. For example, one allocation could win every bootstrap replicate, yet a different seed could discover a previously unseen allocation with nearly identical \(J\). Conversely, several archived allocations could exchange rank under reweighting while every search seed returns the same winner on the fixed documents. Both counterexamples invalidate the proposed decision to cancel the seed rerun or rule out competing explanations from the bootstrap alone. [OBS:candidates/A.md] [INFER]

The proposed rerun compares one new seed with the archived seed. A different pick would establish that seed dependence is possible under those conditions. A matching pick would establish agreement for that pair. Neither outcome measures the registered benchmark range **among three new seeds**, so the proposed decision to retire the claim after one matching or low-gap rerun is unjustified. [OBS:knowledge/claims.jsonl] [OBS:candidates/A.md] [INFER]

**Evidence problems.** The historical comparison supports a mean absolute benchmark gap of 1.10 macro points for selected near-tied configurations versus 1.08 for random configuration pairs. The random pairs also differ in allocation, so their gap includes genuine performance differences. It supplies no estimate of repeat-scoring noise and does not justify requiring a new seed’s gap to exceed 1.08 points. Likewise, the historical 0.02 log-\(J\) threshold was a document-noise stopping criterion. Applying it to repeated scoring of fixed documents requires a separate justification. [OBS:context/LEDGER.md] [OBS:candidates/A.md] [INFER]

**Fixable weaknesses.** A’s own inputs give 31–48 GPU-hours for one search plus approximately 17.6 GPU-hours for four benchmark evaluations, or **48.6–65.6 GPU-hours** before replay checks. The historical benchmark job also reused LongBench outputs, so its per-configuration cost omits work needed for genuinely new picks. The stated 50–57 GPU-hour total cannot establish feasibility. The CPU proposal also depends on unverified per-document archive scores. Its five-identical-configurations sanity check needs an explicit tie rule because deterministic tie-breaking gives one winner in every replicate. [OBS:candidates/A.md] [OBS:context/LEDGER.md] [OBS:context/PROJECT_recent.md] [INFER]

**Unique value and clarity.** Keep A’s proposed repeat scoring of the archived winner on identical benchmark items as a check on execution variability. One repeat per budget yields one paired discrepancy, so call it a repeat check rather than an estimate of the full noise distribution. Keep the document bootstrap as a separate calibration-sensitivity diagnostic if the records exist. Spell out how layerwise bit widths, group sizes, and pruning settings produce one allocation distance, and distinguish discovery rounds within one search from independent search trajectories. [OBS:candidates/A.md] [INFER]

## Candidate B

**Fatal flaws.** I found no fatal flaw in the comparison conditional on completing the three searches. B preserves the adaptive search by scoring previously unseen candidates, charges cached evaluations against the original search budget, and measures the benchmark range among the three new picks at each memory target. Its pairwise allocation comparisons catch a particularly important outcome: every new pick can be far from the archived winner while all three new seeds select the same allocation. [OBS:candidates/B.md] [OBS:knowledge/claims.jsonl] [INFER]

**Evidence problems.** The late discovery of the historical target picks is documented and supports B’s objection to using truncated searches as evidence of convergence. The description of exact replay as the “cheapest discriminating test” goes beyond the evidence, however. The historical record gives a typical full-search cost, while B supplies neither an observed cache-hit rate for new trajectories nor a quantitative estimate of their incremental cost. Neither candidate cites a suspect paper. [OBS:CHARTER.md] [OBS:context/LEDGER.md] [OBS:candidates/B.md] [OBS:candidates/A.md] [INFER]

**Fixable weaknesses.** At the historical rate of 31–48 GPU-hours per search, three uncached runs would take approximately **93–144 GPU-hours before benchmarking**. Under proportional scoring costs, fitting the searches alone into 64 GPU-hours requires avoiding roughly 31–56% of that work. Benchmarking distinct picks raises the required saving. Before launch, verify archived-seed replay and use recorded candidate timings, observed exact-cache overlap, and a reserve for benchmark scoring to estimate whether all three trajectories can finish. B correctly leaves unfinished trajectories inconclusive. [OBS:context/LEDGER.md] [OBS:candidates/B.md] [INFER]

**Unique value and clarity.** Preserve B’s exact-match cache rule, the requirement to lock picks before opening benchmark outputs, and the separate decisions for the 5.155 and 5.762 GiB targets. For a reproducible preregistration, specify the reference configurations and formula used to standardize allocation distances. Also specify the number of duplicate \(J\) evaluations, whether differences are measured on the raw or logarithmic scale, and how the repeatability band is set if fixed-input scoring reproduces exactly. Paired resampling of benchmark queries estimates uncertainty from the item panel conditional on the three picks. It cannot estimate how much a fourth search seed would change the range. [OBS:candidates/B.md] [INFER]

## Head-to-head judgment

Prefer **B** because it tests the registered source of variation and preserves the three-new-seed comparison. The next decision is whether exact cache reuse leaves enough GPU time to finish the searches and score their picks. A’s repeat-scoring control strengthens that design, while its archive bootstrap answers a separate question about sensitivity to the calibration documents. [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER]

```verdict
preferred: B
fatal:
  A:
    - "Resampling documents within one visited archive cannot rule out seed-dependent discovery or justify cancelling the seed test."
    - "One new seed cannot measure the registered range among three new seeds or justify retiring the claim after one low-gap comparison."
  B: []
fabrication_suspected:
  A: []
  B: []
```