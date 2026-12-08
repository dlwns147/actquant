# S1 Diagnose — main thread, iteration 4: three experiments on whether a forward-looking verdict is possible at all

**Summary.** This thread focuses on three claims. C-0014 asks what a prospective joint verdict can resolve against both baselines. A prospective verdict is one where the search picks are locked before fresh benchmark items are scored. C-0022 says the verdict is item-limited because required tasks have no fresh items left. C-0029 says some of those "exhausted" tasks were emptied by mistake, through inferred rather than witnessed exposure. I propose three experiments. Two use no GPU and one uses about 16–24 GPU-hours. The top one is a witnessed-exposure trace, which reclassifies every exclusion as directly witnessed or only inferred. That separates C-0022 from C-0029 at almost zero cost, and every later verdict design depends on it. I am fairly confident in the ranking. How the cost splits between proposals 2 and 3 depends on the PI's pending answer about a six-task diagnostic.

Context used: the E-0001 audit (`experiment/audit_codex.md`, a Codex audit of the fresh-item inventory, verdict: fail). It found that the inventory sometimes establishes item identity from model, task, length and count alone. In 30 groups identity came from agreement with candidate settings, and 12 of those had only one matching candidate. PopQA's three remaining clusters were excluded as "demonstration exposures" that were accumulated from reconstructed candidate prompts, not from prompts that were actually used [OBS:experiment/audit_codex.md]. The PI's directive of 12-03 says E-0001 is inconclusive (outcome I) because no HELMET-200 grid verdict exists. It lists the zero-fresh tasks: all 8 LongBench-16K tasks, msmarco rerank, and TREC coarse/fine, with PopQA "0 verified" [OBS:process/directives.md].

---

## Proposal 1 (rank 1): Witnessed-exposure trace per excluded cluster

**Targets:** C-0022 (fresh-item scarcity limits the verdict) against C-0029 (inferred demonstration exposure wrongly excluded fresh clusters). This feeds C-0014.

**What is measured.** For every cluster excluded in each zero- or low-fresh task (PopQA, msmarco rerank, TREC coarse/fine, and the 8 LongBench tasks), find a *witness*: a stored prompt from an archived run (verdict, diagnostic or calibration) whose row ID or prompt hash contains the cluster's normalized query or source-text hash. Each cluster gets one of three labels:
- **W (witnessed):** a stored prompt contains the item.
- **I (inferred only):** the exclusion rests on candidate-setting agreement or count matching.
- **U (unresolved):** neither.

There is also a cheaper preliminary count per task: the dataset pool size minus the count of witnessed items. LongBench was run at full size, so if pool size equals used size, the task is exhausted by arithmetic alone and needs no trace [INFER].

**Predictions**

| Outcome | C-0022 true, C-0029 false | C-0029 true |
|---|---|---|
| PopQA | All 3 exclusions labelled W | At least 1 exclusion labelled I with no W, so at least 1 fresh cluster |
| TREC / msmarco | Pool minus W equals 0 | Pool minus W > 0 |
| LongBench | Pool size equals used size (exhausted by arithmetic) | Same; C-0029 cannot rescue LongBench |
| Unresolved | U = 0 | U > 0 in some task, so that task's count stays provisional |

The LongBench row is the same under both hypotheses, so it is a consistency check and has no power to discriminate. The PopQA, TREC and msmarco rows do discriminate.

**Smallest setup.** CPU only. It reads the stored generation and prompt files under `save/awq_table/*/m_helmet200_a100`, `m_lb16k_a100`, the HELMET-50 directories and the calibration manifests. It writes a new script under `tests/rloop/` and does not modify `e0001_inventory_v2.py`.

**Known-answer sanity check.** Before running on the real archive, run on two fixtures:
1. A real archived prompt file plus one item that was deliberately never used. The item must come out fresh.
2. A copy of the same file with one prompt's row ID removed. The exposure must drop from W to I or U.

**Cost.** 0 GPU-h, roughly 2–4 CPU-hours.

**What each outcome changes in the ledger**
- All exclusions W: C-0022 becomes supported for the required tasks that have zero fresh clusters, C-0029 is refuted, and C-0014 then turns on the PI's section-7 decision. Next stage is S3, verdict design under scarcity.
- Any exclusion labelled I: C-0029 is supported for that task, the inventory is corrected, and the task re-enters fresh-verdict planning.
- U > 0: both claims stay open for that task, and the record names the missing manifest.

**Nearest previous attempt:** the E-0001 inventory v2. Its fault was that it accepted inferred identity as verified. This trace accepts only witnessed identity.

---

## Proposal 2 (rank 2): Does a six-task subset reproduce the eight-family contrasts? (retrospective, archived arms)

**Targets:** C-0014. It also gives evidence for the PI's open question on whether a six-task fresh diagnostic is informative. This proposal does not touch the success criterion, which stays an eight-family fresh evaluation.

**What is measured.** The six tasks with fresh clusters are json_kv, the three KILT RAG tasks (nq, triviaqa, hotpotqa), banking77 and clinic150. Using archived verdicts for the intact arms (knapsack, s0le, and the knapsack-independent arms), compute two contrasts at each of the 10 budgets:
- the knapsack-minus-arm difference on the **six-task macro**, and
- the same difference on the **8-family macro**.

Report the following:
- sign agreement between the two contrasts;
- whether their paired 95% intervals overlap;
- per-task contributions, so the hidden trade at 4.548 (json_kv +19, qasper −10) is visible.

**Predictions**

| Outcome | Subset is informative | Subset is not informative |
|---|---|---|
| Sign agreement at 5.155 / 5.762 | Same sign as 8-family for every arm | At least one sign flip at a target |
| Across 10 budgets | Agreement ≥ 8/10 | Agreement ≤ 6/10, or flips in LongBench-driven cells |
| Mechanism | — | The 8-family win depends on families with no fresh clusters (LongBench, TREC); C-0008 shows TREC coarse is where the knapsack beats FP16 |

**Known-answer check.** Run the same code on the subset made of all 8 families. It must reproduce C-0001's intervals within 0.05 macro points, e.g. 5.155: +0.87 [+0.11, +1.60] for knapsack minus s0le.

**Cost.** 0 GPU-h, about 1 CPU-hour. It uses the stored A100 outputs only.

**What each outcome changes**
- Agreement: a new observation that the six-task subset preserves the archived contrast. That lets the PI judge the escalation on evidence.
- Disagreement: a new observation that the knapsack's archived wins come from families that cannot be tested fresh. Under the charter's section-7 design, a prospective win would then be untestable, which strengthens the case for a blocking PI decision on the verdict design.

The grid is absent from HELMET-200, so this compares knapsack against arms only. That limit carries straight into proposal 3.

---

## Proposal 3 (rank 3): Grid HELMET-200 outputs at the two targets, so the joint power can be computed

**Targets:** C-0023 (the verdict is variance-limited: delta80 > 1.3 macro points, where delta80 is the margin over the stronger baseline at both targets needed for 80% joint power) against its refutation. The refutation is delta80 ≤ 1.0 and a false-loss probability ≤ 0.10. This also closes the missing input that made E-0001 inconclusive.

**What is measured.** Generate the grid arm's HELMET-200 outputs and logits at 5.155 and 5.762 GiB on A100, using the same prompts and scoring as the stored arms. Then rerun the registered E-0001 joint power simulation with the knapsack-vs-grid and pick-vs-grid covariances. Clusters are resampled by query, and the shared TREC clusters are drawn once.

**Predictions**

| Quantity | C-0023 true (variance-limited) | C-0023 false |
|---|---|---|
| delta80 (median variance-source arm) | > 1.3 macro, or censored above 3.0 | ≤ 1.0 |
| P(significant false loss at a non-target budget, when the pick ties the stronger baseline) | > 0.25 | ≤ 0.10 |

**Known-answer check.** The planted-arm test from the E-0001 audit, with the audit's fix: use an attainable planted gain and compare the unrounded discrepancy with the multivariate-normal reference against the 0.05 threshold. Before submitting, smoke-test on one item.

**Cost.** We don't know yet how long HELMET-200 at 16K takes per config and budget. My estimate is 8–12 A100 GPU-hours per budget, so about 16–24 GPU-hours, under the 64 GPU-h cap. The cheapest way to pin it down is to read the wall time of an archived knapsack HELMET-200 job.

**Caveat.** These are archived, non-fresh items. They serve only to estimate variance, not as a verdict. That use is allowed, because verdict items may judge or diagnose.

**What each outcome changes**
- delta80 ≤ 1.0: C-0023 is refuted and a section-7 verdict is feasible wherever fresh items exist.
- delta80 > 1.3: C-0023 is supported. Any future PoC must aim for gains above that margin, and the verdict design needs PI review.

---

## Why the top proposal beats the others

Proposal 1 costs nothing on the GPU and is the only one that separates C-0022 from C-0029. Its result also determines which tasks proposals 2 and 3 should even include: if PopQA or TREC turn out to have fresh clusters, the six-task subset in proposal 2 changes. Proposal 2 is also free, but it answers a question (is the subset informative?) whose framing depends on proposal 1's inventory. Proposal 3 is the only one that costs GPU time. Its answer matters only for tasks that proposal 1 confirms are usable fresh, so running it first risks estimating power for a verdict that cannot happen. Proposals 1 and 2 can run in parallel today on CPU.

## Parking lot
- If proposal 1 confirms that LongBench is exhausted, the section-7 test needs a substitute long-context source. That is a verdict-design change, so it needs a blocking PI decision.