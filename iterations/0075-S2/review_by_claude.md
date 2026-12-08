## Gate review: S2 problem discovery, owner draft with C-0097 to C-0100

**Summary.** The draft proposes four research questions (C-0097 to C-0100). Each asks whether two intact equal-memory allocations differ on a new probe type: abstention under evidence removal, a second redundant source, distant knowledge conflict, or aliased answer codes. I checked the two nearest priors for C-0097 and C-0098 and searched the abstention side under other terminology. Two citations check out: 2608.21019 (Doubt-Preserving Quantization, which tests answerability on SQuAD2) and 2608.09412 (KVDiagnosis, a paired failure-diagnosis benchmark). I did not re-verify the other cited papers.

My conclusion is that the four are real phenomena but weak research gaps for this charter. None produces a search method or a benchmark-free metric, and the proposed PoCs cannot resolve their own win and kill thresholds at n≈100. I think the draft inflates values 4/5 to 3/5 and ranks them in the wrong order. I am moderately confident, and the power argument below is arithmetic, not opinion.

**Rival work the draft missed.** *Compression-Aware Abstention: Teaching LLMs to Refuse When KV-Compression Masks Remove Answer Evidence* (arXiv:2608.29934) addresses KV-compression and abstention when answer evidence is removed. I saw only its title and reference list, so I cannot say how much of C-0097 it covers. The draft did not find or discuss it, and `closest_work` for C-0097 must be redone against it.

**Searches I did not run.** I did not search C-0099 or C-0100 independently, and I did not compare the two lists, because `your_own_scan.md` is absent. My points on those two rest on the draft's own citations.

### Issues

**I1 (major): The PoCs cannot resolve their own thresholds.** Every gap defines Win and Kill by a paired 95% interval against ±5 percentage points, on about 100 items.
- With 100 paired items and, say, 10–20% discordant pairs, the interval half-width is roughly ±6–8 points.
- A "Kill" (interval inside ±5) is therefore almost unreachable, and a "Win" needs a true effect of about 12 points or more.
- The likely outcome is "inconclusive" for all four, which wastes 12–24 GPU-h while changing no decision.
- The E-0023 comparison, with 600 clusters, still produced intervals of about ±2.3 points.

Counter-proposal: size each PoC from the discordance observed on a 40-item pilot, targeting a paired half-width of about 3 points. That means roughly 300–400 clusters for the sources that are cheap to generate, and it should be stated in the preregistration. Where that is unaffordable, drop the ±5 kill band and use the pre-stated outcome "effect size with interval, no binary verdict".
- *Changes:* the outcomes become decisive instead of defaulting to inconclusive.
- *Replaces:* the fixed "about 100 items" and the ±5 equivalence band in every gap.

**I2 (major): C-0097 can be partly answered at zero GPU cost, and its closest work is incomplete.** The draft's evidence is 60 bare `unanswerable` outputs on 178 Qasper items for the knapsack versus 4 for `s0le` at 4.548 GiB. Qasper-style items carry gold answerability labels, and the stored outputs already exist.
- Counter-proposal: first stratify the stored abstentions by gold-unanswerable versus gold-answerable. If the knapsack abstains mostly on answerable items, that is evidence loss. If it abstains uniformly, that is a response-bias shift. This costs 0 GPU-h and only uses allowed judge data.
- Then rerun the closest-work check against arXiv:2608.29934, as noted above.
- The evidence-removal PoC runs only if the stored data leave the question open.
- *Changes:* the PoC either becomes unnecessary or becomes targeted at the unresolved case.
- *Replaces:* the 3–6 GPU-h first check, in the case where the stored data resolve it.

**I3 (major): `value` and `who_acts` do not meet the charter's significance bar.**
- The charter's goal is a search method or search metric that beats grid and knapsack. All four gaps are diagnostics of how two allocations behave on one probe type. The `who_acts` text says only that designers "would decide whether to judge … separately", which is not a concrete change to a search or metric.
- The tested contrast also involves one model, one cap and two allocations. A difference there describes those two configurations, not allocations in general.
- C-0099 is the weakest. PRISM (doi:10.1007/s10791-026-10580-5) already shows weight quantization can inflate context-following by erasing the memorized answer. The shared closed-book-correct stratum may also be small at 100 facts.
- C-0100 manipulates prompt alias codes, an artificial intervention. It is also close to C-0005 (first-token correctness masks ICL differences) and the label-renaming result.
- Honest values: C-0097 and C-0098 at 3, C-0099 and C-0100 at 2. A value-2 gap should not become a research thread.
- Counter-proposal: require each surviving gap to state how a positive result becomes a benchmark-free search metric or a pool-filtering rule. If it cannot, relabel it `role: task`.
- *Changes:* the number of threads opened, and which are opened.
- *Replaces:* the 4/4/3/3 value assignments and the plan to split all four.

### Minor points
- The DOI `doi:10.18653/2026.emnlp-main.549` does not look like a valid ACL DOI (those use `10.18653/v1/…`). Cite it by its ACL Anthology id, not as a `doi:`, unless it is verified.
- The C-0093 update only changes `notes`. State explicitly that E-0012 remains vetoed for evidentiary credit.
- The brief says "Verified papers establish each underlying phenomenon". Several citations were seen only as titles or search snippets, so say that.

### My ranking
1. C-0097, after the zero-GPU stratification in I2 and reframing against arXiv:2608.29934. It has an actual symptom in the stored data.
2. C-0098, at value 3, with an n-based design from I1.
3. C-0099, demoted to `role: task` or dropped (PRISM overlap).
4. C-0100, demoted to `role: task` or dropped.

Missing gap: none beyond what the C-0094 thread already covers, which is proposal coverage and the generator-versus-selector question.

```verdict
pass: false
rank: []
issues:
  - id: I1
    issue: "All four first checks use about 100 clusters and judge the result against a paired 95% interval and a plus or minus 5 percentage point band. At that size the interval half-width is about 6 to 8 points, so the kill condition is almost unreachable and a win needs a true effect near 12 points; every gap will most likely end inconclusive."
    counter_proposal: "Run a 40-item pilot to measure the discordant-pair rate, then size each PoC to a paired half-width of about 3 points, which means roughly 300 to 400 clusters where generation is cheap. Where that is unaffordable, drop the binary kill band and preregister an effect size with its interval as the outcome."
    severity: major
    changes: "Each PoC outcome becomes decisive instead of defaulting to inconclusive, so it can change the next action."
    replaces: "The fixed 'about 100 items' sample and the plus or minus 5 point equivalence band in every gap."
  - id: I2
    issue: "C-0097 can be partly answered from stored Qasper outputs at zero GPU cost, because gold answerability labels exist for those items, and the draft missed arXiv:2608.29934 (Compression-Aware Abstention under KV compression), which addresses abstention when KV compression removes answer evidence. The draft's closest_work is therefore incomplete and the GPU PoC may be unnecessary."
    counter_proposal: "First stratify the 60 versus 4 bare-unanswerable outputs by gold-answerable versus gold-unanswerable items using the stored outputs. Then redo closest_work against arXiv:2608.29934. Run the evidence-removal PoC only if the stratification leaves the question open."
    severity: major
    changes: "Either removes the 3 to 6 GPU-hour check or narrows it to the case the stored data cannot resolve."
    replaces: "The unconditional evidence-removal PoC as the first step for C-0097."
  - id: I3
    issue: "The values are inflated and who_acts is generic. None of the four gaps yields a search method or benchmark-free metric, which is the charter goal, and each tests only two allocations at one cap on one model. C-0099 largely duplicates PRISM, and C-0100 is an artificial alias-prompt manipulation close to the earlier first-token and label-renaming findings."
    counter_proposal: "Rescore C-0097 and C-0098 at 3 and C-0099 and C-0100 at 2. Demote C-0099 and C-0100 to role task or drop them. Require every kept gap to state how a positive result becomes a benchmark-free metric or a pool-filtering rule; otherwise mark it as a task."
    severity: major
    changes: "Changes which gaps open research threads, from four to at most two."
    replaces: "The 4/4/3/3 values and the plan to split all four gaps into threads."
  - id: I4
    issue: "The citation doi:10.18653/2026.emnlp-main.549 does not follow the ACL DOI pattern, and the brief says verified papers establish every phenomenon although several papers were seen only as titles or snippets."
    counter_proposal: "Cite that paper by its ACL Anthology id unless the DOI is verified, and soften the brief's wording about verification."
    severity: minor
endorse: []
```

```searches-jsonl
{"query":"Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models","where":"web","purpose":"Verify the draft's closest quantization precedent for C-0097.","found":[{"id":"arXiv:2608.21019","title":"Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models","relevance":"high","note":"Exists. Doubt-Preserving Quantization; evaluates answerability boundary preservation on SQuAD2."}],"conclusion":"The citation is real. It concerns calibration-data selection, not long-context allocation."}
{"query":"KVDiagnosis diagnostic benchmark KV-cache compression long-context language models","where":"web","purpose":"Verify the nearest cache-compression diagnostic cited for C-0098.","found":[{"id":"arXiv:2608.09412","title":"KVDiagnosis: A Diagnostic Benchmark for KV-Cache Compression in Long-Context Language Models","relevance":"high","note":"Exists. Paired failure-diagnosis benchmark with fixed model, prompt, decoding and scorer."}],"conclusion":"The citation is real. It is a paired benchmark, not a joint-allocation redundancy test."}
{"query":"quantized LLM selective prediction abstention evidence removal paired answerable unanswerable long-context KV cache compression","where":"web","purpose":"Independent search for rival work on C-0097 under different terminology (abstention after evidence removal under compression).","found":[{"id":"arXiv:2608.29934","title":"Compression-Aware Abstention: Teaching LLMs to Refuse When KV-Compression Masks Remove Answer Evidence","relevance":"high","note":"Only title and reference list were visible; closest unaddressed rival to C-0097 that the draft missed."}],"conclusion":"C-0097's closest_work must be redone against arXiv:2608.29934 before it is ranked."}
```