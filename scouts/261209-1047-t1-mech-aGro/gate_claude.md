The batch has one candidate, K1, and I recommend rejecting it (REJECT, class incremental). I only read and searched the files in this folder. `HISTORY.md` and the `knowledge/` graveyard and literature files aren't here, so I worked from `knowledge/claims_index.md` and web search.

## K1: can the second passage's binding write fail under quantization?

**Nearest published results**
- **CacheBlend (Yao et al. 2024) and CARVE (arXiv:2612.01288)**, which the candidate cites. CacheBlend's premise is that a later chunk's KV stores cross-attention to earlier chunks, and that multi-hop answers break when chunks are prefilled separately. CARVE repairs chunk pairs and gains +4.1 F1. So it is already published that the later passage's KV carries the link, at least in BF16. The only new part here is that quantization error damages that write.
- **Guo et al., arXiv:2502.13913.** On in-context two-hop questions they describe a "sequential query mechanism, in which early layers retrieve the bridge concept and then use it to reach the answer", at question time. That is the rival account. HeadMem's oracle result (35.8 → 98.8) is about which evidence is kept, not about quantization, and it also fits the rival.

**Nearest internal record**
- T-1, plus the line of byte-matched restore experiments: E-0044 (kill), E-0056 (hold), G-0167 (targeted key restores recover at most 26%) and G-0168. These localized where the error sits, and none led to a metric.
- Synthetic-probe metrics are already in the graveyard. G-0065 ("Repeat of synthetic retrieval probes") scored .58 against J's .72.

**Strongest case against**
1. **It aims at a family that doesn't move the verdict (`peripheral`).** The records say where the knapsack and `s0le` actually differ:
   - TREC accounts for about 59–70% of the HELMET deficits (G-0140).
   - At 4.548 the knapsack trades json_kv +19 against qasper −10, lcc and repobench (G-0141). At 5.155 only trec_fine (+7.9) survives.
   - CHARTER §6 lists the failure events: json_kv suffix copies, qasper "unanswerable", TREC labels and code restarts.

   No multi-hop task appears among the differences that matter at the target budgets. The charter's 12-09 rule says a score must capture what moves each benchmark's result. Even a perfect two-hop score would sharpen a family that doesn't decide the outcome.
2. **The comparison it would settle is the wrong one (`strawman-rival`).** The stated choice is "paired two-hop score vs. the cheaper independent fact-retrieval score". The project uses neither, and synthetic retrieval probes already lost to J (G-0065). The real incumbents are J and knapsack sensitivity. Whichever way the diagnostic comes out, T-1 stays where it is: a win only "licenses a prospective selection trial", and a loss changes no metric (`measurement-only`).
3. **The kill rule can't separate "no mechanism" from "too few errors".** This follows from the design without any data. A rescue requires the ordinary decode to be wrong, so the estimand can never exceed the natural two-hop error rate of the tested allocations. The task is easy: two people, single-token codes, 16K context, Qwen3-8B at 5.155 GiB, near-FP16. If fewer than 5% of answers are naturally wrong, the "upper bound below 5 points" kill fires automatically. The subset that actually tells the accounts apart (both direct lookups right, two-hop wrong) is smaller still. The project has hit this before: too few events ended E-0044, E-0057 and E-0058.
4. **The mechanism is mostly already known.** The donor-exchange trick is a clean causal test, but its BF16 half (the later passage stores the code) is CacheBlend's premise. What's left, "quantization damages that write", is one more restore-localization measurement. That family already has four internal entries (G-0167, G-0168, E-0044, E-0056) and none produced a metric.

**What changes if it wins:** "On a synthetic two-hop task, refreshing the owner passage from a BF16 run fixes a binding-specific share of errors for two allocations of one model." A main-venue reviewer would call this a narrow diagnostic, and it doesn't touch the families that decide the outcome. **If it loses:** nothing changes.

**Can the test decide?** Not by its own kill rule (point 3). The deeper problem is value, though, not feasibility, so I'm rejecting rather than parking it.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "peripheral", parent: "", nearest: "CacheBlend (Yao et al. 2024, cross-chunk KV attention needed for multi-hop); CARVE arXiv:2612.01288; Guo et al. arXiv:2502.13913 (query-time sequential mechanism = rival); internal G-0065 (synthetic retrieval probes .58 vs J .72), G-0140/G-0141 (verdict differences sit in TREC/json_kv/qasper/code, not multi-hop), G-0167/G-0168/E-0044/E-0056 (restore-localization diagnostics, no metric followed)", reason: "Aims a metric at multi-hop QA, a family the records show does not carry the knapsack-vs-s0le differences at the target caps; the decision it settles (two-hop vs fact-retrieval probe) has neither J nor the knapsack as comparator, and synthetic probes already lost to J (G-0065), so both outcomes leave T-1 unchanged (strawman-rival, measurement-only); BF16 cross-passage KV binding is already CacheBlend's premise, leaving only 'quantization damages it'; estimand cannot exceed the natural two-hop error rate, so the 5-pp kill fires automatically if the easy synthetic task gives <5% errors at 5.155 GiB, which cannot separate no-mechanism from no-errors", contribution: "Quantization of a long-context model can corrupt a later passage's prefill-time binding of an earlier fact on a synthetic two-hop task — a narrow diagnostic about a benchmark family that does not decide allocation outcomes in this project."}
```

Sources:
- [Guo et al., How Do LLMs Perform Two-Hop Reasoning in Context? (arXiv:2502.13913)](https://arxiv.org/abs/2502.13913)
- [Lessons from Studying Two-Hop Latent Reasoning (arXiv:2411.16353)](https://arxiv.org/html/2411.16353v4)
- [Can LLMs Maintain Fundamental Abilities under KV Cache Compression? (arXiv:2502.01941)](https://arxiv.org/html/2502.01941v2)
- [Understanding the Physics of KV Cache Compression (arXiv:2603.01426)](https://arxiv.org/abs/2603.01426)
