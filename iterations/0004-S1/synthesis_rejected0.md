Both candidates and reviews are read. I'm writing the merged synthesis now.

# Synthesis — Stage S1 (Diagnose), main thread, iteration 4

**Summary.** Both candidates propose zero-GPU archive traces to separate two hypotheses. C-0022 says fresh-item scarcity limits the prospective verdict: at least one required task has no unused question clusters left. C-0029 says some clusters were wrongly excluded because their exposure was inferred from reconstructed prompts and never witnessed in a prompt that was actually used. The reviews split. One prefers A for its breadth: a near-free LongBench arithmetic check, a six-task retrospective, and the only proposal that targets the missing grid HELMET-200 outputs. The other prefers B for the soundness of its certification rules. It judged two of A's rules (inferred-only exposure ⇒ fresh, and row count = pool ⇒ exhausted) and A's grid design fatally flawed as written. The merged top experiment is a witnessed-exposure trace. It traces the three disputed PopQA clusters and certifies exhaustion of one required task, using B's complete-clearance rule and the fixtures from both candidates. Confidence is moderate. Everything here is design reasoning, and no new measurements exist yet.

Terms used throughout:
- **Prospective verdict:** search picks are locked before fresh benchmark items are scored.
- **Cluster:** records linked by normalized query or source-text hash.
- **Witness:** an archived prompt that was actually used and contains the item.
- **E-0001:** the stopped fresh-item inventory experiment. Its Codex audit failed, and the PI declared its outcome I (inconclusive).

## 1. Convergent

- **The trace has to be witnessed, not inferred.** The E-0001 audit found that item identity was sometimes set from model, task, length and count alone: 30 groups matched by agreement with candidate settings, 12 of them with a single matching candidate. It also found that PopQA's three remaining clusters were excluded as "demonstration exposures" that came from reconstructed candidate prompts, not observed ones [OBS:experiment/audit_codex.md]. Both candidates therefore propose re-classifying each exclusion against stored prompts that were actually used [INFER].
- **Three outcome classes.** Each cluster is labelled witnessed, cleared/fresh, or unresolved, and "unresolved" is a valid outcome that keeps the claims open [INFER].
- **Zero GPU.** Both traces are deterministic CPU passes over the archive [INFER].
- **C-0014 stays open after the inventory.** C-0014 asks what effect a prospective joint verdict can resolve against both baselines. Fixing item counts alone cannot answer it, because grid HELMET-200 outputs are missing at every budget [OBS:process/directives.md] [INFER].

## 2. Divergent (survived review)

- **A: LongBench arithmetic shortcut.** LongBench-16K was run at full size, so comparing the pool size with the used size may show exhaustion almost for free. One review wanted it promoted to first place and treated as decisive for C-0022. The other review objected to it; see Conflict 1. [INFER]
- **A: Six-task retrospective (CPU, about 1 hour).** The six tasks are the ones that still have fresh clusters: json_kv, the three KILT tasks (nq, triviaqa, hotpotqa), banking77 and clinic150. Using archived verdicts of the knapsack and the knapsack-independent arms at all 10 budgets, the check asks whether the six-task macro reproduces the 8-family knapsack-minus-arm contrast. It reports per-task contributions, which would expose trades such as json_kv +19 against qasper −10 at 4.548 GiB [OBS:candidates/A.md]. Its known-answer check is that the full 8-family subset must reproduce C-0001's interval, 5.155 GiB: +0.87 [+0.11, +1.60] for knapsack minus s0le (s0le is an archived comparison configuration). Both reviews asked for three fixes:
  - Estimate the *difference* by jointly resampling, since the two macros share tasks, instead of checking whether two intervals overlap.
  - Close the gap at 7/10 agreeing budgets, which A's thresholds leave unclassified.
  - Say what this adds beyond C-0008 (the knapsack beats FP16 on TREC coarse). One review notes that C-0008 has a different baseline (FP16, not a compressed arm), so it cannot explain a knapsack-vs-arm gain.
- **A: Grid HELMET-200 generation to compute joint power for C-0023.** C-0023 says paired variance limits the verdict, with delta80 > 1.3 macro points. delta80 is the margin over the stronger baseline at both targets that gives 80% joint power. The idea survives, but with the fatal-flaw notes in Conflict 2 and the Dropped section. Both reviews say it serves C-0023 and future verdict design, not a rescue of E-0001.
- **B: One recovered PopQA cluster cannot settle the task.** If exactly one cluster is recovered, PopQA's standard error is still not estimable, so the outcome for that task stays I under the 12-03 directive [OBS:process/directives.md]. This caps the downstream value of the PopQA trace.
- **B: Falsification is asymmetric.** One fully witnessed exhausted task is enough to support C-0022. Falsifying it requires verified fresh coverage in *every* required task with zero unresolved provenance [OBS:knowledge/claims.jsonl].
- **B: Two fixtures, both kept.**
  - (i) A logged prompt and a rejected reconstruction that differ by one demonstration: only the logged demonstration may receive a witness.
  - (ii) Two canonical clusters and two historical rows that both expose the first cluster: equal counts must still leave the second cluster fresh.
- **A: One more fixture, kept with a caveat.** Removing a prompt's row ID must downgrade the cluster from witnessed. One review notes that this holds only if no other field of the stored prompt still identifies the item.
- **Review point (R1): S1 vs S3.** The 12-03 directive says to move to S3, but STATE lists S1. These diagnostics must not block S3 GPU PoCs in other threads [OBS:process/directives.md].

## 3. Conflicts (not resolved here)

| # | Conflict | Cheapest resolving action | Cost |
|---|---|---|---|
| 1 | A: pool size = used size certifies LongBench exhaustion. R2: duplicate rows can cover one cluster twice and leave another unseen, so counts cannot certify it. | For the smallest LongBench-16K task, count **distinct** witnessed cluster IDs against the distinct cluster count of the source split. If they are equal, the shortcut holds for that task. | < 1 CPU-hour |
| 2 | A: grid outputs at the two targets (5.155 and 5.762 GiB) are enough to estimate delta80 and the false-loss probability. R2: the registered verdict compares against the grid at all 10 budgets, so two budgets leave the non-target comparisons missing. | Read the section-7 decision rule in `experiment/prereg.md` and `CHARTER.md` to see whether non-target grid comparisons enter the joint rule. | Minutes, reading only |
| 3 | Which proposal ranks first. R1 favours A's breadth. R2 favours B's bounded PopQA trace. | Not a factual dispute. The merged prereg includes both the PopQA trace and the one-task certification. | — |
| 4 | Cost of grid HELMET-200. A estimates 8–12 A100 GPU-hours per budget, which is unmeasured. At 10 budgets that would be 80–120 GPU-hours, above the 64 GPU-hour per-experiment cap. | Read the wall time of one archived knapsack HELMET-200 job. | Minutes |

## 4. Dropped

- **A's rule "an exclusion labelled inferred-only ⇒ the cluster is fresh"** (R2, fatal). Another historical prompt may still have exposed the same question, and the audit found 17,588 unattributed hash rows across 425 files [OBS:experiment/audit_codex.md]. It is replaced by B's rule: a cluster is fresh only after complete clearance across all verdict, diagnostic and calibration manifests, with every unattributed file shown to be disjoint by manifest or source-revision evidence. Otherwise the cluster is unresolved.
- **A's refutation of C-0023 based on the median arm** (R2, fatal: it distorts the ledger). C-0023's registered falsifier requires delta80 ≤ 1.0 for **every** variance-source arm **and** a false-loss probability ≤ 0.10 [OBS:knowledge/claims.jsonl]. Any later version must use that rule.
- **A's "witness = a prompt hash contains the normalized query" wording** (R2, not reproducible). It is replaced by: match the complete stored prompt to its historical hash, then locate the question or demonstration span inside that prompt.
- No fabrications were found. B's citation of arXiv:2308.14508 was verified, but it only shows that the public tasks exist.

## 5. Ranked shortlist

1. **E-0002: merged witnessed-exposure trace** (0 GPU-hours). It is the only design that discriminates C-0022 from C-0029, both reviews accept its certification rules once B's clearance rule is in, and both claims can resolve at once.
2. **Six-task retrospective with joint resampling** (0 GPU-hours, about 1 CPU-hour). It gives direct evidence for the PI's pending decision on the six-task diagnostic. It can run in parallel.
3. **Grid HELMET-200 generation** (GPU). It is the only route to C-0023 and C-0014, but it waits on Conflicts 2 and 4, which take minutes to settle. If it needs all 10 budgets, it probably needs either a split into experiments under the cap or PI approval.

## 6. Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0022","status":"hypothesized","notes":"Iter-4 S1: E-0002 preregistered to certify exhaustion of one required task by distinct-cluster witnessing (row-count equality alone is not accepted, because duplicate rows can hide an unseen cluster); falsification still requires verified fresh coverage in every required task."}
{"op":"update","id":"C-0029","status":"hypothesized","notes":"Iter-4 S1: E-0002 traces the three disputed PopQA exclusions; a cluster counts as fresh only after complete clearance across all manifests, and recovering exactly one PopQA cluster still leaves that task's standard error not estimable (outcome I for that task)."}
{"op":"update","id":"C-0014","status":"open","notes":"Iter-4 S1: C-0014 stays open under every E-0002 outcome because grid HELMET-200 outputs are missing at every budget; whether grid outputs are needed at 2 or 10 budgets is unresolved (read the section-7 rule first)."}
{"op":"update","id":"C-0023","status":"hypothesized","notes":"Iter-4 S1: a grid HELMET-200 generation was proposed but not preregistered; refutation must follow the registered rule (delta80 <= 1.0 for every variance-source arm and false-loss probability <= 0.10), not a median."}
```

```refs-jsonl
{"id":"arXiv:2308.14508","title":"LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding"}
```

~~~brief
**What changed.** Nothing was measured this round. The two models agreed on one zero-GPU archive trace that can tell "fresh items really ran out" apart from "items were wrongly excluded", and they narrowed the open disputes to two questions that can each be settled by reading files.
**Question.** Is the prospective verdict (search picks locked before fresh benchmark items are scored) blocked because required tasks truly have no unused items left (C-0022), or because the failed E-0001 inventory excluded items on inferred rather than witnessed exposure (C-0029)?
**Result.** We propose E-0002, a CPU-only trace. (1) For each of the three disputed PopQA question clusters, it looks for a stored prompt that was actually used and contains the item. (2) For one required task, starting with the smallest LongBench-16K task, it checks that every distinct cluster in the source split has such a witness. A cluster counts as fresh only after every archive file has been cleared. Otherwise it is "unresolved".
**Why we think so.** Reasoning only. It rests on the E-0001 audit's finding that item identity was sometimes inferred from counts and candidate settings.
**What would prove it wrong.** Scarcity is refuted if every required task has at least one verified fresh cluster and no unresolved items. The inventory-error idea fails for PopQA if all three clusters have direct witnesses.
**Disagreements.** First, whether "pool size equals used size" alone proves LongBench is exhausted. We will check by counting distinct clusters, under 1 CPU-hour. Second, whether grid HELMET-200 outputs are needed at 2 budgets or at all 10. We will check by reading the verdict rule, which takes minutes. At 10 budgets the run may exceed the 64 GPU-hour cap.
**Next.** Run E-0002 (0 GPU-hours, a few CPU-hours) and the six-task retrospective (about 1 CPU-hour) in parallel. Neither blocks the S3 GPU proof-of-concept experiments the PI asked for.
~~~

~~~prereg
# Preregistration — E-0002: Witnessed-exposure trace for PopQA and one-task exhaustion certificate

**In plain words.** The earlier inventory sometimes decided that a benchmark question had "already been used" by inference rather than by finding the actual prompt that contained it. We re-check (a) the three PopQA question clusters excluded that way and (b) every cluster of one required task, accepting only prompts that were really run. If a PopQA cluster turns out unused, the inventory was wrong. If every cluster of one task is witnessed, fresh-item scarcity is real. Both can be true.

- Type: discriminative
- Target claims: C-0029 (inferred demonstrations hide fresh clusters), C-0022 (at least one required task has zero eligible fresh clusters); C-0014 stays open in every outcome.
- Question: Do direct witnesses (prompts that were actually used) confirm the three PopQA exclusions and the exhaustion of at least one required task?

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0029 | ≥1 PopQA cluster has no witness and is fully cleared across all manifests (verified fresh) | All 3 PopQA clusters have a direct witness |
| C-0022 | The certified task has a witness for every distinct cluster of its source split (unresolved = 0) | The certified task has ≥1 verified fresh cluster; global falsification needs this for every required task |
| Neither decidable | ≥1 cluster is unresolved and none is certified fresh/exhausted | — |

## Design
- Manipulated variable: none (deterministic archive audit). Rule under test: witnessed vs inferred exposure.
- Controlled variables: frozen cluster identities and normalization rules from the E-0001 prereg; the archive snapshot (list of files, sizes and sha256 recorded before the run).
- Witness definition: a stored prompt whose full text matches a historical run hash, inside which the question or demonstration span of the cluster is located. Inferred matches (by candidate settings, counts or length) are never witnesses.
- Freshness definition: no witness in any verdict, diagnostic or calibration manifest (including LongBench-E aliases), and every unattributed-hash file proven disjoint by manifest or source-revision evidence; otherwise the cluster is unresolved.
- Task order for certification (frozen before looking at results): the provisionally exhausted required task with the fewest distinct canonical clusters (ties broken by task name); if that task cannot be certified, continue in the same order. Stop at the first task certified exhausted.
- Also report, per traced task: the distinct witnessed cluster count against the distinct pool cluster count (this settles whether "pool size = used size" works as a shortcut) and the raw row count, separately.
- Strongest simple baseline: the E-0001 inventory v2 counts on the identical split.
- Model / data: no model runs; stored prompt and generation files under save/awq_table/*/m_helmet200_a100, m_lb16k_a100, HELMET-50 directories, and the calibration manifests.
- Seeds: not applicable (deterministic); the full pass is run twice and must give identical output.
- Known-answer / sanity tests (all must pass before the real run):
  1. A real archived prompt file plus a planted, never-used item: the item must come out fresh.
  2. A logged prompt and a rejected reconstruction that differs by one demonstration: only the logged demonstration gets a witness.
  3. Two canonical clusters and two historical rows that both expose cluster 1: cluster 2 must remain fresh despite equal counts.
  4. A historical hash with no recoverable prompt: the affected cluster must be unresolved.
  5. A copy of a stored prompt with its row ID removed but the prompt text intact: it must still be witnessed through the prompt text, and with the text also removed it must drop to unresolved.

## Metrics
- Primary: per PopQA cluster, a label in {witnessed, verified fresh, unresolved} with the reason and witness file; per certified task, the counts of distinct pool clusters, witnessed, verified fresh and unresolved.
- Secondary: manifest coverage (files cleared / files that might overlap); distinct versus row-count comparison; difference from the E-0001 counts.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| All 3 PopQA clusters witnessed | Exclusions correct for PopQA | C-0029 refuted for PopQA (after audit) | S3 verdict design under scarcity |
| ≥1 PopQA cluster verified fresh | Inventory error exists | C-0029 supported (after audit); if exactly 1 recovered, PopQA is "SE not estimable" (outcome I for that task) | Correct the inventory; re-plan the fresh verdict |
| A task certified with every distinct cluster witnessed | Scarcity is real | C-0022 supported (after audit) | S3: blocking PI decision on verdict design |
| No task certified, ≥1 unresolved | Archive insufficient | C-0022 and C-0029 stay hypothesized; name the missing manifests | Recover manifests or escalate to the PI |
| Any sanity test fails | Pipeline invalid | No change | Fix and re-run sanity tests |

## Budget
- Max GPU-hours: 0 (CPU partition cpu-max10, qos nogpu, 32 GB).
- Max wall-clock: 8 hours.

## Pseudocode
```
snapshot = hash_archive(ARCHIVE_DIRS)                # record before running
assert all(run_fixture(f) == expected[f] for f in FIXTURES)
prompts = load_used_prompts(snapshot)                # only prompts tied to an executed run hash
def label(cluster):
    w = [p for p in prompts if p.hash_matches_run and locate_span(p.text, cluster)]
    if w: return "witnessed", w[0].file
    if all_manifests_cleared(cluster) and unattributed_files_disjoint(cluster): return "fresh", None
    return "unresolved", None
popqa = {c: label(c) for c in POPQA_DISPUTED_3}
for task in frozen_order(provisionally_exhausted_tasks):
    labels = {c: label(c) for c in distinct_clusters(source_split(task))}
    report(task, counts(labels), rowcount(task), e0001_count(task))
    if all(l == "witnessed" for l, _ in labels.values()): break
run_again_and_assert_identical()
```
~~~