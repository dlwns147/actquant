# Blind review — Stage S3 (competing hypotheses), iteration 3

**Summary.** Candidate A gives five hypotheses, most of which explain why the *verdict* cannot certify a win: real fresh-item exhaustion, artefacts in the exposure records, paired variance, shared candidate failures, and a label-preference offset. Its sources are accurate and its falsifiers are carefully worded. However, it mostly skips the PI's 12-03 directive to give competing hypotheses for the *search metric* and *search method*, each with a minimal GPU PoC. Candidate B gives six hypotheses that cover the verdict, the generator, the metric, the search method and the KV cache, and it raises the blocking point that CHARTER §7 cannot be met as written. B has two real evidence problems. Its main GPU measurement, a uniform sample, matches a graveyard item (G-0091), but B does not argue that the revive_if condition is met. Its decision-event hypothesis is also close to several closed attempts. Both are fixable. I prefer B for the next step, with moderate confidence. I found no fabricated citations in either candidate.

---

## Candidate A

### 1. Fatal flaws
- **It does not do what the stage and the directives ask for the project's actual goal.** The 12-03 PI directive says S3 must propose "several competing, theory-derived hypotheses … for different gaps (search metric, search method, verdict design …), … each with a minimal GPU PoC." Three of A's five hypotheses (H1 exhaustion, H2 record artefact, H3 variance) concern verdict feasibility. H4 (shared failures) is a CPU diagnostic on stored outputs. H5 (label offset) restates C-0024 from the previous iteration. No hypothesis explains *why the knapsack wins* through a quantization-error mechanism, and A proposes no GPU PoC (its "one-item grid replay" is a pairing check). This does not invalidate any of A's statements. It does invalidate A as the main input for the thread split the directive requires. I count it as fatal for *usefulness*, not for correctness.
- **There is no "boring" hypothesis about the knapsack's win itself.** The stage requires at least one boring hypothesis (bug, artefact, tuning, variance) about the target. A's H2 (inventory artefact) qualifies, but only for C-0022. Nothing asks whether the archived +0.87 / +1.06 macro-point gap at 5.155 / 5.762 GiB is itself an artefact of clustering or of the calibration draw. B's H1 and H2 do ask this.

### 2. Evidence problems
- The citations are real. arXiv:2410.02694 (HELMET) is not in `knowledge/literature/refs.jsonl`, but I know it as the HELMET paper, and the title is correct. arXiv:2308.14508 is verified in refs.
- The PopQA statement ("three candidate clusters excluded as demonstrations" whose provenance is not established) is correctly sourced to `experiment/audit_codex.md`. That file says the scan "accumulates demonstrations from cached candidate reconstructions … does not show which observed prompt exposed each of the three excluded questions."
- H4 says it has "no item-wise ceiling." That is correct: C-0003 is a fixed-arm oracle only. I found no problem here.

### 3. Fixable weaknesses
- **The H2 prior on the LongBench zeros is said but not checked.** "Low as an explanation for all eight LongBench zeros" is not backed by any check. The cheapest check is to count how many LongBench exclusions rest on a direct prompt-hash witness rather than an inferred reconstruction.
- **H4's oracle is a benchmark oracle over verdict items, i.e. an item-wise selection by verdict.** A labels it "diagnostic only," which is right. The synthesis should say explicitly that it can never become a selector (CHARTER §3).
- **The chosen measurement (a zero-GPU-hour provenance trace) can only move PopQA**, a task already known to be marginal. Its information gain for the charter goal is small. "Highest discrimination per GPU-hour" is technically true at a cost of 0, but the payoff is limited.

### 4. Unique value that should survive
- **The exposure-record artefact hypothesis** (A's H2). The prediction is a specific recovered cluster, and missing logs keep the question open rather than counting as evidence either way. This is the correct epistemic stance on the PopQA exclusions.
- **The item-wise oracle over the five independent arms** (A's H4). It runs on CPU from stored outputs and separates "no single arm wins" from "no arm wins on any item." C-0003 left this distinction open.
- **The point that dropping exhausted tasks changes what the verdict measures**, backed by HELMET's finding of low correlation between categories.
- **The protocol requirements for any replay:** pair on the exact prompt, draw each shared TREC query once, and keep tokens, output types and logits.

### 5. Clarity
- The prose is dense but self-contained, and IDs are explained. "Variance-source arm" and "primary scenario" (H3) are used without definitions. "The registered prediction" assumes the reader knows the E-0001 prereg.

---

## Candidate B

### 1. Fatal flaws
- **H3 / measurement M3 (a metric-free uniform sample) repeats graveyard item G-0091 without arguing its revive_if.** G-0091 ("R15 attainable-headroom measurement: archive witness test") was not run because of "cost vs. expected null." The forecast was about 1% prevalence of winning configs at about 300 A100-h. Its revive_if requires "a NEW mechanism … with a stated prediction that differs from this row on a named observation." B lists the forecast as "against" evidence but does not argue revival, which Common Rule 3 requires. B's own numbers make the problem concrete. If prevalence is about 1%, then N = 32 per target finds a winner with probability 1 − 0.99³² ≈ 0.28. So H3's falsifier ("a uniform sample of adequate size, say N ≥ 32, whose best config is significantly below the knapsack") would mostly fire because the sample is too small, not because the generator hypothesis is false. As written, M3's headline claim of being "most discriminating" is therefore unsupported. This is fixable: state the revival argument (C-0004 together with the fresh-task restriction is a new observation), and power N against G-0091's prevalence or reframe M3.
- No other fatal flaws.

### 2. Evidence problems
- **H4 is closer to closed work than B acknowledges.** The graveyard contains G-0083 (R10 expected retrieval flips, withdrawn), the margin-erosion closures, and G-0079 (C2 symbolic score on queries opposing the demonstration majority, closed). B names only "margin erosion" and "branch-intervention D," and then says "this difference still has to be argued." That concession is honest, but it means H4 has not yet passed Rule 3. In addition, H4's validation target is "rank the intact arms … in the same order as the verdict" on knapsack and s0le. That is the over-used 40-config panel logic the charter says is "fit only to reject."
- **"C-0022 is effectively confirmed"** rests on the PI's directive, and that directive says "pending formal audit." B tags the source correctly, but the word "confirmed" overstates the ledger status (*hypothesized*).
- **H1's thresholds** ("point estimate below 0.5 macro points") have no stated derivation. They read as hand-chosen.
- The citations are real and match their titles: arXiv:2311.09755, arXiv:2405.20835 and arXiv:2505.20276 are all marked verified in `refs.jsonl`. The G-0140 / G-0141 attributions are correct: 175 / 152 unique TREC hashes, and only trec_fine surviving Holm at 5.155.

### 3. Fixable weaknesses
- **M2 (the AWQ draw cross) uses knapsack configs.** Re-quantizing the knapsack allocation under new draws treats the knapsack as a comparator under replication. That seems allowed, but the synthesis should state that it is not a "why" ablation built from the knapsack's allocation (CHARTER §3).
- **H5 overlaps H3.** Both say J-driven search lands in the wrong place. B separates them by noise versus direction, which is acceptable, but it does not test H5 against C-0003 directly: five differently scored arms are already a kind of reseed.
- **The GPU costs of M2–M4 and M6 are not estimated.** B admits this and names the cheapest check, which is to read the wall time of an `m_helmet200_a100` log. That check should come before any thread is locked.
- **Escalation.** The §7 blocking item is correct. However, the PI's own 12-03 note already signals the fresh-task restriction. B should propose concrete replacement wording, not only raise the issue.

### 4. Unique value that should survive
- **Coverage of all the gap types the directive requires** (verdict, generator, metric, search method), with one thread per gap.
- **The two boring hypotheses about the target gap itself:** clustering / variance re-scoring (M1, CPU), and dependence on the AWQ calibration draw (C-0015 made testable, with literature on both sides).
- **The K-cache regression (M5)** on knapsack-independent arms only, at zero GPU-hours.
- **The explicit statement that the charter success test cannot be met as written.**
- **A discrimination table with genuinely different predicted cells** across the six measurements.

### 5. Clarity
- The writing is generally clear and IDs are explained. Undefined terms remain: "in-band allocation SDs" (H5), "J noise band," "TR," and "decision-aware generators." In H4, the "event probe" is never specified in terms of inputs or event definitions.

---

## Head-to-head
B is more useful for the next step. It does what the 12-03 directive requires: several competing mechanisms across metric, search method and verdict, each mapped to a measurement and a thread, plus two boring explanations of the knapsack's win that A lacks entirely. A is more careful epistemically, but it spends nearly all its effort on verdict feasibility, which the PI has already moved past. Before the synthesis adopts B's H3, it must add a revive_if argument against G-0091 and a power calculation for the uniform sample. Before it adopts B's H4, it must argue why H4 is not a repeat of G-0083 / G-0079. A's exposure-record artefact hypothesis and its item-wise oracle should be merged in.

```verdict
preferred: B
fatal:
  A: ["Does not propose competing metric/search-method hypotheses or GPU PoCs required by the 12-03 directive; no boring hypothesis for the knapsack's win itself"]
  B: ["H3/M3 metric-free uniform sample repeats graveyard G-0091 without arguing its revive_if, and N=32 is underpowered against G-0091's ~1% prevalence forecast"]
fabrication_suspected:
  A: []
  B: []
```