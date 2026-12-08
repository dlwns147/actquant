I've read the charter, the directives, the E-0001 audit and both candidates, and I'm writing the review now.

# Phase B — Blind review, iteration 4, Stage S1 (main thread)

**Summary.** Both candidates design zero-GPU archive traces to settle a dispute between two claims. C-0022 says fresh-item scarcity limits the prospective verdict. C-0029 says inferred demonstration exposures wrongly excluded some fresh clusters, for example PopQA's three. Neither candidate has a fatal flaw, and I found no fabricated citations. I prefer A, with moderate confidence. A sees that C-0022 can be settled by arithmetic on LongBench, which was used at full size. A also adds a GPU proposal aimed at the one input whose absence made E-0001 inconclusive: grid HELMET-200 outputs. B spends both of its proposals on bookkeeping. B also does not notice that its own proposal 2 can probably be answered without a trace.

A shared issue affects both. The 12-03 PI directive says E-0001 is stopped and tells the project to "Move to S3: propose several competing theory-derived hypotheses…". STATE still lists S1, so answering S1 is defensible. Still, neither candidate says how its diagnostics feed the S3 threads the PI asked for, and neither says why more inventory work is worth doing before that.

---

## Candidate A

**1. Fatal flaws.** None.

**2. Evidence problems.**
- A's statements about the audit check out against `experiment/audit_codex.md` (the Codex audit of E-0001, the fresh-item inventory). The audit says 30 groups established identity by agreement with candidate settings, 12 of them with only one matching candidate. It also says PopQA's three exclusions came from cached candidate reconstructions, not from prompts that were actually used.
- A's quote of the directive is accurate: twelve zero-fresh tasks, and PopQA "0 verified".
- The cost of proposal 3, "8–12 A100 GPU-hours per budget", has no measurement behind it. A does say so and names the cheapest check, which is reading the wall time of an archived knapsack HELMET-200 job. That is acceptable, but it should be labelled as speculation, not left untagged.
- A cites no papers, so there is nothing to check for fabrication.

**3. Fixable weaknesses.**
- **The arithmetic shortcut is ranked below the expensive trace.** A notes that if LongBench's pool size equals the used size, that task is exhausted "by arithmetic alone". C-0022 needs only *one* exhausted required task. So this check alone very likely supports C-0022 within minutes of CPU time. It should come first and be decisive for C-0022. The witnessed trace then only matters for C-0029 and for the six-task design. A puts the shortcut inside proposal 1 as a "consistency check", which undersells it.
- **Proposal 2 has a gap in its thresholds and is mostly descriptive.** "Agreement ≥ 8/10" against "≤ 6/10" leaves 7/10 unclassified. Both thresholds are hand-set with no power argument behind them. Also, the result partly follows from data the project already has: C-0008 (the knapsack beats FP16 on TREC coarse, 0.789 vs 0.680) already shows a knapsack advantage in a family that has no fresh items. The proposal should say what the per-family decomposition adds beyond that.
- **Proposal 3's known-answer check is borrowed rather than designed.** It reuses the E-0001 planted-arm test. A should also name a direct check on the generations, for example regenerating one stored knapsack item at one budget and matching its tokens and log-probs. This is what the charter's "smoke-test on one item" rule asks for.
- **Proposal 3 is a main-thread GPU job aimed at a stopped experiment.** The directive says E-0001's outcome is I regardless of fixes. Generating grid HELMET-200 outputs is still useful for C-0023 (whether variance limits the verdict), but A should state that it serves C-0023 and future verdict design, not a rescue of E-0001.

**4. Unique value (keep in the synthesis).**
- The LongBench arithmetic test: pool size against used size.
- Proposal 3. It is the only proposal from either candidate that addresses the missing grid HELMET-200 outputs, and the directive and the audit both name that gap as the reason E-0001 was inconclusive.
- Proposal 2's retrospective check of whether the six tasks that still have fresh clusters reproduce the eight-family contrast. This gives the PI evidence for the pending section-7 escalation.
- Fixture 2 in proposal 1: deleting a row ID must downgrade a cluster from witnessed to inferred or unresolved.

**5. Clarity.** Good overall, and IDs are explained at first use. Two terms are undefined: "variance-source arm" in proposal 3, and how "delta80 censored above 3.0" works.

---

## Candidate B

**1. Fatal flaws.** None.

**2. Evidence problems.**
- `arXiv:2308.14508` (*LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding*) is a real paper and is already in C-0022's evidence. The citation is correct but adds nothing: it supports only the statement that the public tasks exist.
- B tags procedural sentences as `[INFER]`, for example "This requires one deterministic archive pass…". That is harmless, but it dilutes what the tags are for.
- The audit is cited accurately.

**3. Fixable weaknesses.**
- **B misses the cheap decisive test for C-0022.** Proposal 2 sets up a frozen, task-by-task full enumeration to certify exhaustion. LongBench was used at full size, as C-0022's own prediction says, so comparing one task's denominator with its used count probably certifies exhaustion directly. As written, B's proposal 2 costs real effort to confirm something that is close to arithmetically obvious.
- **C-0014 is left with no path forward.** B correctly says C-0014 (what the prospective verdict can resolve) "stays open under every outcome" because grid HELMET-200 is missing. It then proposes nothing to close that gap, although the charter allows GPU work of up to 64 GPU-h per experiment and the PI says GPUs are plentiful.
- **The ranking reasoning is thin.** "PopQA ranks first on archive work per decisive observation" is reasonable. But even if a PopQA cluster is recovered, PopQA stays below the size where its standard error can be estimated, which B notes itself. B does not weigh that low downstream value.
- The summary does not say how confident B is.

**4. Unique value (keep in the synthesis).**
- The point that recovering exactly one PopQA cluster still leaves that task's standard error unestimable, so the outcome is still I for that task (from the 12-03 directive). This limits what proposal 1 in either candidate can achieve.
- The fixture in proposal 2: two clusters and two historical rows that both expose the first cluster. Equal row counts must still leave the second cluster fresh. This tests exactly the count-based identity bug the audit found.
- The three-way treatment of falsification: support C-0022 / falsify it / records insufficient. B states explicitly that falsifying C-0022 requires verified fresh coverage in *every* required task.

**5. Clarity.** The first paragraph does not say what is being diagnosed or why it matters before it starts on PopQA. "Canonical clusters" and "LongBench-E aliases" are not defined. The tables are clear.

---

## Head-to-head

A is more useful for the next step. It contains B's main idea, the witnessed-exposure trace for PopQA, and broadens it to every excluded cluster. It finds the near-free arithmetic route to C-0022. It is the only candidate that targets the grid HELMET-200 gap that blocks both C-0014 and C-0023. B adds two sharper fixtures and the point that one recovered cluster leaves PopQA's standard error unestimable, and the synthesis should keep both. The synthesis should run the LongBench arithmetic check first, then A's proposal 1 with B's fixtures, and should frame A's proposal 3 as input to C-0023 and S3 verdict design, not to E-0001.

```verdict
preferred: A
fatal:
  A: []
  B: []
fabrication_suspected:
  A: []
  B: []
```