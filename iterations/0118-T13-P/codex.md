The audited precision-profile census found that uniform placement rarely reaches the profiles used by structured search. My archive check also found no repeated precision-count profiles within either target band, so the stored configurations cannot isolate the effect of assigning the same settings to different layers. I rank two search methods first: preserve dependencies between layers when proposing allocations, and coordinate several setting changes to make useful proposals near the memory cap. Their effects on fresh answers are unknown. [OBS:E-0030] [OBS:save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats] [INFER]

## C-0094 — What limits fixed-cost joint compression search

### Analysis

E-0030 (audited precision-profile rarity census) found zero profiles as rare as either structured reference in 4,096 uniform draws per cap, with one pseudorandom stream per cap and a pointwise 95% upper bound of 0.094%. A profile counts how many layers use each legal setting for each weight projection and each key or value cache. At 5.762 gibibytes (GiB), the 20 allocations previously judged on tasks left 35.5–53.4 million bytes unused, compared with 4.4–11.2 million for the two structured references. The census therefore establishes rarity under the registered sampling law. It leaves the effects of byte use and layer placement unresolved. [OBS:E-0030] [OBS:prev/synthesis.md]

I recounted bytes and profiles in the 10,520-row Qwen3-8B calibration archive from one 200-round search. The 0.05 GiB bands below 5.155 and 5.762 GiB contained 421 and 279 rows, respectively. Neither band contained a repeated profile. The bands contained 420 and 279 distinct byte totals, respectively. This was a read-only inventory using the recorded 16,384-token memory formula. The archive supplies calibration scores and starting configurations, while a placement comparison requires new matched allocations. [OBS:save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats] [OBS:tests/rloop/e0013_frame.py] [INFER]

- **Dependency-guided placement.** Gene-pool optimal mixing groups decisions that work together. Circuit discovery identifies directed model interactions by intervening on activations. I found precedents for both techniques. The open question is whether a graph measured on benchmark-free text can guide *count-preserving* joint compression proposals that improve fresh answers. The nearest project attempt was the one-stage EvoPress-style search, which opened the allocation space and lost to the existing product search. A depth- and role-matched control would test the contribution of the measured edges while holding the option counts fixed. [FACT:arXiv:2109.05259] [FACT:arXiv:2304.14997] [OBS:knowledge/graveyard.jsonl] [INFER] [Gene-pool optimal mixing](https://arxiv.org/abs/2109.05259), [Automated circuit discovery](https://arxiv.org/abs/2304.14997)
- **Compound byte-balanced exchanges.** EvoPress pairs changes with matching compression increments. In an exploratory enumeration of the legal Qwen3-8B settings at 16,384 tokens, one or two cache-setting changes could not exactly offset a one-bit upgrade for any of the three weight-projection sizes. This is an arithmetic result across the legal menus. The practical question is whether combining more changes yields better complete allocations than ordinary proposals at the same evaluation cost. The nearest project attempt used local memory-neutral moves around a comparator-derived target. The proposed operator uses the legal byte table and independent incumbents. [FACT:arXiv:2410.14649] [FACT:doi:10.1214/aos/1030563990] [OBS:tests/rloop/e0013_frame.py] [OBS:config/qwen3.json] [OBS:knowledge/graveyard.jsonl] [INFER] [EvoPress](https://arxiv.org/html/2410.14649v2), [Algebraic algorithms for conditional sampling](https://doi.org/10.1214/aos/1030563990)
- **Unused memory.** MixQuant includes a budget-fill control for weight-only perplexity. The nearest project tests were the corrected-grid byte recount and the band-uniform task trial. A paired allocation that uses the leftover bytes would test whether under-spending itself can explain a material share of the observed task deficit. This is a plausible confound and a lower-priority research candidate. [FACT:arXiv:2607.23047] [OBS:E-0021] [OBS:E-0022] [INFER] [MixQuant allocator ablation](https://arxiv.org/html/2607.23047v2)

### Open questions

The highest-value measurement is the paired difference in fresh six-task accuracy between locked picks from dependency-guided and depth-matched proposals at identical byte use and precision counts. It tests whether the graph identifies useful placement while controlling for spare memory and the size of the placement changes. Both searches would use the existing full-document Jensen–Shannon divergence objective and the same number of complete configuration evaluations. Per-task outputs and logits under a shared correct prefix would show whether any gain comes from preserving answer identity through decoding. [INFER]

The two search methods can be screened at 5.762 GiB. The charter’s success criterion remains a prospective lead over **both** corrected grid and unchanged knapsack at 5.155 and 5.762 GiB, with per-task reporting and no significant historical-panel loss. The cost ranges below are planning estimates. Full-length graph tracing is the least certain cost. [OBS:CHARTER.md] [OBS:process/directives.md] [INFER]

## C-0110 — Trace wrong-record suffixes in lookup outputs

E-0029 (audited lookup-output provenance census) identified a target-record marker followed by a suffix unique to another prompt record in 143 of 1,586 eligible failures across 40 uniform allocations at the two caps. The count uses eight-character markers and suffixes. The nearest project attempts were that census and C-0055 (copy corruption after a correct record marker). The open question is whether the decoder follows a particular distractor or whether ordinary suffix corruption sometimes matches one by chance. *In-context Learning and Induction Heads* gives a prefix-matching and copying mechanism in smaller models. *Lost in the Middle* establishes position sensitivity on key-value retrieval. Neither establishes source switching during a compressed model’s multi-token answer. [OBS:E-0029] [OBS:knowledge/claims.jsonl] [FACT:arXiv:2209.11895] [FACT:arXiv:2307.03172] [Induction heads](https://arxiv.org/abs/2209.11895), [Lost in the Middle](https://arxiv.org/abs/2307.03172)

## C-0093 — Reconcile shuffle experiment audit status

No new disposition. E-0012 (fixed-configuration shuffle-agreement test) still has a passing execution narrative and a failing machine audit. The ledger traces the machine veto to a decisive review of a different comparison. Formal evidentiary credit still depends on an audit scoped to E-0012’s locked comparison, which can use the saved artifacts at zero GPU-hours. [OBS:knowledge/claims.jsonl] [OBS:rloop/experiments/E-0012/audit.json] [OBS:rloop/experiments/E-0012/audit_codex.md]

## Ranked shortlist

1. **Dependency-guided placement** can identify a useful placement rule while holding precision counts and bytes fixed. [INFER]
2. **Compound byte-balanced exchanges** tests a specific limitation of pairwise proposals with a cheap feasibility check. [INFER]
3. **Unused memory** quantifies a confound in the uniform-placement evidence and could change how practitioners build comparison pools. [INFER]
4. **Distractor suffix capture** can improve lookup diagnosis if the predicted response to a distractor intervention survives the chance-overlap check. [INFER]

```candidates
- name: dependency-guided-placement
  kind: solution
  source: literature
  statement: "A joint weight, cache and channel-pruning search that proposes placements preserving measured producer–consumer dependencies will yield more accurate locked picks than equally costly proposals matched on bytes, precision counts, role and depth. [SPEC]"
  mechanism: "An upstream precision change alters the representation received by a downstream read or write operation. Use the change in the full model's next-token logit margin under edge interventions on non-verdict text to group allocations for joint proposals. Keep the existing full-document selection objective. [INFER]"
  rival: "Depth and role explain the apparent linkage. Rewire edges while preserving role and layer-distance distributions, and hold byte use, option counts, edit sizes and evaluation count fixed. That rival predicts no fresh accuracy advantage. An upper confidence bound at or below zero against the rival would refute a positive gain."
  outside_decision: "Compression-search developers would use a model-derived dependency graph to propose joint placements if the graph improves the locked picks. If the matched rival performs equally well, they would use the simpler depth-aware proposals."
  closest_work: "arXiv:2109.05259 groups decisions in evolutionary search, and arXiv:2304.14997 discovers causal circuit edges. The open question is whether measured model edges improve fixed-count, full-configuration compression search."
  cheapest_test: "Check archive support and whether the matched proposal sets can be constructed on CPU. The archive has no repeated profiles in either target band. Screen one matched search comparison at 5.762 GiB with independent seeds and equal full-document evaluation counts. Lock picks before fresh scoring. Planning estimate 8–12 GPU-hours, including tracing and judging, subject to timing one trace."
- name: compound-byte-balanced-exchanges
  kind: solution
  source: practice
  statement: "A search that proposes several weight and cache-setting changes as one byte-balanced move will produce more accurate locked picks near a hard cap than the current proposal rule at the same full-configuration evaluation cost. [SPEC]"
  mechanism: "Weight bits and cache bit width, grouping and pruning change stored bytes in different increments. A compound move can fund a precision upgrade on a failing read or write path with coordinated changes elsewhere, even when a single compensating change is unavailable. Use the integer byte table to construct whole feasible proposals. [INFER]"
  rival: "The current product proposals or ordinary size-matched edits with feasibility repair already reach equally useful endpoints. That rival predicts no gain in fresh accuracy at matched byte use and evaluation count. The proposal fails if it opens no distinct feasible endpoints or if the locked comparison excludes a positive accuracy gain."
  outside_decision: "Implementers of fixed-memory mixed-precision search would use compound budget-preserving moves if they buy fresh accuracy at equal cost. Otherwise they would keep the current proposal rule."
  closest_work: "arXiv:2410.14649 uses paired level-switch mutation. doi:10.1214/aos/1030563990 formalizes moves on discrete sets defined by equalities. The open question is whether coordinated changes across these heterogeneous byte increments improve the winner of a fixed-cost compression search."
  cheapest_test: "Enumerate byte-balanced moves from independent archived incumbents on CPU and compare endpoint support with the ordinary proposals. If the move sets differ, screen locked picks against the ordinary proposal rule under the same cap and full-document evaluation count. Planning estimate 6–10 GPU-hours for one-cap search and judging."
- name: unused-memory-deficit
  kind: hypothesis
  source: anomaly
  statement: "Spending the remaining deployment bytes on legal precision upgrades can recover at least two percentage points of the six-task deficit of underspending joint allocations at 5.762 GiB. [SPEC]"
  mechanism: "Allocations that satisfy the same upper bound can deploy different amounts of memory. Extra precision can recover answer decisions when a read, write or output operation is close to changing the winning token. No assumption is made that every upgrade helps. [INFER]"
  rival: "Structured placement drives the deficit. Cap-filling upgrades then recover less than two points on the same paired fresh questions. A valid upper confidence bound below two points falsifies the material-recovery prediction."
  outside_decision: "Compression evaluators would match realized bytes before attributing a winner's lead to its search geometry if the recovery is material. If recovery is small, they would focus on which settings the search proposes and where it places them."
  closest_work: "arXiv:2607.23047 includes a budget-fill control for weight-only perplexity. It leaves open whether spending the observed residual bytes recovers downstream accuracy for joint weight, cache and pruning allocations."
  cheapest_test: "Inventory byte overlap among independently generated scored allocations on CPU. If overlap is insufficient, lock legal byte-filling upgrades by a benchmark-free rule and judge paired upgraded and original allocations on fresh questions. Allow roughly 0.55 A100-80GB GPU-hours per 600-question configuration run plus setup, based on the E-0022 uniform-allocation trial."
- name: distractor-suffix-capture
  kind: hypothesis
  source: anomaly
  statement: "Some compressed lookup answers emit the target record's prefix and then copy from a particular competing prompt record. Exchanging two distractor endings will move the preferred continuation with the competing record. [SPEC]"
  mechanism: "After a correct prefix, a later attention read can follow a competing record and raise the logit of its continuation. Matching the output to a foreign ending is only suggestive until the ending responds to an intervention on its source. [INFER]"
  rival: "An unstable decoder emits a plausible wrong ending that matches a prompt record by chance. Under this account, exchanging equally tokenized endings between distractors while keeping the same endings in the prompt yields no systematic reversal of their conditional logit preference."
  outside_decision: "Long-context compression evaluators would distinguish record capture from local copy corruption if the generated ending and logit preference follow the source record. Otherwise they would use the ordinary copy-corruption analysis for this pattern."
  closest_work: "arXiv:2209.11895 demonstrates prefix-conditioned copying. arXiv:2307.03172 tests distractor position in lookup. Neither identifies compression-induced switching between records within an answer."
  cheapest_test: "Use archived outputs to compare the actual-prompt match rate with a tokenization- and opportunity-matched donor-bank null, keeping shared question clusters together. This is a CPU-only check. If an excess survives, a balanced distractor-ending intervention on disjoint synthetic prompts and intact configurations would cost roughly 1–2 GPU-hours."
```

## Literature record

```refs-jsonl
{"id":"arXiv:2109.05259","title":"Parameterless Gene-pool Optimal Mixing Evolutionary Algorithms"}
{"id":"arXiv:2304.14997","title":"Towards Automated Circuit Discovery for Mechanistic Interpretability"}
{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search"}
{"id":"doi:10.1214/aos/1030563990","title":"Algebraic algorithms for sampling from conditional distributions"}
{"id":"arXiv:2607.23047","title":"MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models"}
{"id":"arXiv:2209.11895","title":"In-context Learning and Induction Heads"}
{"id":"arXiv:2307.03172","title":"Lost in the Middle: How Language Models Use Long Contexts"}
```

```searches-jsonl
{"query":"arXiv evolutionary mixed precision LLM compression EvoPress 2410.14649 block recombination linkage groups circuit activation patching Automatic Circuit Discovery for Mechanistic Interpretability","where":"web","purpose":"Check prior art for joint placement proposals.","found":[{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","relevance":"high","note":"Evolves complete compression configurations using paired level switches and staged evaluations."}],"conclusion":"EvoPress gives a direct compression-search rival. Its reported move does not test causal dependency groups with identical precision counts."}
{"query":"optimal recombination linkage tree genetic algorithm GOMEA exact budget constraints simultaneous mixed precision quantization Graver basis fiber integer programming Diaconis Sturmfels Algebraic algorithms sampling conditional distributions","where":"web","purpose":"Check precedents for compound moves at fixed memory.","found":[],"conclusion":"The broad query did not verify a direct compression precedent for compound byte-balanced exchanges. Subsequent targeted searches checked the algebraic and evolutionary precedents separately."}
{"query":"LLM long context key value retrieval wrong value competing distractor prefix suffix output binding interference copy stochastic matching randomization conditional permutation Lost in the Middle RULER","where":"web","purpose":"Check whether lookup benchmarks identify a source switch after a correct prefix.","found":[{"id":"arXiv:2307.03172","title":"Lost in the Middle: How Language Models Use Long Contexts","relevance":"high","note":"Tests position effects in key-value retrieval and question answering."}],"conclusion":"The located positional result motivates controlling distractor placement. It does not establish source switches during decoding."}
{"query":"mixed precision quantization LLM accuracy memory slack equal actual memory bit budget QLLM LLM Mixed Precision Quantization Optimal Brain Compression Pareto bit budget EvoPress","where":"web","purpose":"Find a byte-fill control for the unused-memory hypothesis.","found":[{"id":"arXiv:2607.23047","title":"MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models","relevance":"high","note":"Compares a budget-fill allocation with sensitivity-guided weight allocation on perplexity."}],"conclusion":"A budget-fill control has prior art. Recovery on downstream tasks under joint cache, weight and pruning allocation remains open."}
{"query":"\"Optimal Mixing Evolutionary Algorithms\" Bosman Thierens linkage gene pool GOMEA doi","where":"web","purpose":"Verify the nearest linkage-aware search precedent.","found":[{"id":"arXiv:2109.05259","title":"Parameterless Gene-pool Optimal Mixing Evolutionary Algorithms","relevance":"high","note":"Studies grouping and conditional dependencies in evolutionary search on discrete problems."}],"conclusion":"Linkage-aware recombination is established. The proposed source of linkage is a measured model circuit under fixed compression counts."}
{"query":"Diaconis Sturmfels \"Algebraic algorithms for sampling from conditional distributions\" project euclid doi","where":"web","purpose":"Verify the mathematics of cost-preserving moves.","found":[{"id":"doi:10.1214/aos/1030563990","title":"Algebraic algorithms for sampling from conditional distributions","relevance":"high","note":"Constructs discrete moves that preserve conditioning statistics."}],"conclusion":"Moves on sets defined by exact constraints are established. The paper does not establish a useful bounded move set for these byte increments."}
{"query":"arxiv \"Towards Automated Circuit Discovery for Mechanistic Interpretability\" activation patching","where":"web","purpose":"Verify model-derived linkage precedent.","found":[{"id":"arXiv:2304.14997","title":"Towards Automated Circuit Discovery for Mechanistic Interpretability","relevance":"high","note":"Uses interventions to identify directed interactions involved in a model behavior."}],"conclusion":"Circuit interventions can supply a graph. Whether that graph predicts which mixed-precision placements preserve fresh answers remains open."}
{"query":"\"The RULER\" arxiv variable tracking multi-key retrieval distractor 2404.06654","where":"web","purpose":"Check whether a standard long-context benchmark resolves the source of wrong endings.","found":[{"id":"arXiv:2404.06654","title":"RULER: What's the Real Context Size of Your Long-Context Language Models?","relevance":"partial","note":"Provides configurable multi-needle retrieval and tracing tasks without attributing wrong suffixes within an answer."}],"conclusion":"Task difficulty under distractors is established. Token-level attribution of a wrong suffix requires a source intervention."}
{"query":"arxiv induction heads copying repeated token sequences in context learning and induction heads alternate competing prefix completion transformer induction Olsson","where":"web","purpose":"Check a mechanistic precedent for decoding a competing continuation.","found":[{"id":"arXiv:2209.11895","title":"In-context Learning and Induction Heads","relevance":"high","note":"Demonstrates prefix-matched copying with strongest causal support in small attention-only models."}],"conclusion":"Prefix-matched copying is plausible. The paper does not identify the mechanism in compressed Qwen3-8B."}
{"query":"activation patching attribution patching EAP integrated gradients edge attribution patching circuit faithfulness topological compression arxiv Hanna nonlinear","where":"web","purpose":"Check whether scalable circuit attribution settles graph quality.","found":[{"id":"arXiv:2403.17806","title":"Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms","relevance":"partial","note":"Tests the faithfulness of circuit attribution and finds that graph overlap can overstate functional agreement."}],"conclusion":"An edge-scoring shortcut should earn its place through the matched placement comparison. A plausible-looking graph is insufficient evidence."}
```

~~~brief
**What changed.** The archive check found no pair with the same precision counts in either target memory band, so archived results alone cannot isolate the effect of layer placement.

**Question.** Which change to joint compression search is most likely to improve fresh answers at a fixed memory and evaluation budget?

**Result.** The leading proposal groups weight and cache settings by measured dependencies between layers. A second proposal changes several settings together so that their byte costs balance near the memory cap.

**Why we think so.** E-0030 (audited precision-profile census) found zero profiles as rare as either structured reference in 4,096 uniform draws at each cap. Those draws also tended to leave more memory unused. Verified papers establish related search and circuit-analysis techniques. The proposed accuracy gains are reasoning only.

**What would prove it wrong.** The leading proposal fails if a fresh comparison at the same bytes and precision counts rules out an advantage over proposals grouped by layer depth and role.

**Disagreements.** None recorded. This was a solo proposal round.

**Next.** Rank the candidates, then check whether matched proposals can be constructed on the central processing unit. The leading one-cap comparison is estimated at 8–12 graphics processing unit hours, subject to timing the circuit measurement.
~~~

The next decision is which candidates warrant design. The two leading methods test different constraints on the search and can share a byte-accounting check. [INFER]

```vote
next: P
focus: [C-0094]
reason: "Rank the candidates for C-0094 (what limits fixed-cost joint compression search), then design the strongest comparisons against depth-matched placement and ordinary feasible proposals using the same memory and evaluation count."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```