## Review of the iteration-69 S2 draft

**Summary.** I checked the three research gaps (C-0089, C-0090, C-0091) against the graveyard and the literature, and I ran two searches of my own. I did not receive `your_own_scan.md`, so I could not compare the two lists. I think the draft's order is wrong: C-0089 is overrated and should be a supporting task. C-0090 and C-0091 are plausible gaps but are valued too high. The draft also proposes nothing that is a new search metric or search method. The PI's 12-03 directive asks for at least three of those per S2/S3 answer. My confidence in the C-0089 point is high, because the published paper is closer than the draft says. I am less sure of the others.

### I1 — C-0089 is mostly a supporting task, and its closest work is closer than stated
- **The closest paper already does this.** I fetched MixQuant (arXiv:2607.23047). Its abstract says one greedy pass "serves any budget at deployment", which is a nested upgrade path, and that it "matches an ILP solver". The draft calls this only a "within-budget" greedy upgrade. In the paper it is the whole design. [FACT:arXiv:2607.23047]
- **Related nested-encoding work exists.** My search also surfaced Matryoshka Quantization and Bit-Stack (nested and any-size compression under changing memory budgets). I did not open either, so they are unverified recollections and not citations. [INFER]
- **The remaining difference is narrow.** What MixQuant leaves open is the extension to joint cache and pruning axes, and the draft's evidence for that is an inventory of our own archive. By the project's own rule, an archive-inventory question is a supporting task.
- **The "retrospective optimum within one pool" test is biased.** It compares the best compatible pair with the best unconstrained configuration at each cap. Both are maxima of noisy scores, so the comparison suffers from winner's-curse bias. C-0003 (benchmark oracle over the five independent arms loses to the knapsack by 1.01 / 0.92) already shows that such pools are the wrong place to read small deficits.
- **The finding is nearly forced.** The J-minimum configurations at both caps are upgrade-compatible, as one would expect from two nearby minima of the same objective. It tells us little about downstream quality.
- **The one case it could matter for is out of scope.** It would matter if the search itself were made nested, but that touches the knapsack-matching rules.

**Counter-proposal.**
- Reclassify C-0089 as `role: task` and give it value 2 at most. Parent it to C-0003 and C-0009.
- Do only the zero-GPU inventory. Cite MixQuant as the nested-greedy precedent.
- Spend no fresh-item GPU on it.
- The restated research question is whether a nested greedy search over the joint W/KV/prune space matches an unconstrained search at equal memory. That is a method question with MixQuant as its baseline, and it should wait for the inventory.

**Changes:** C-0089 drops from rank 1 and from `vote.focus`, and the 4–8 GPU-h pilot is not spent. **Replaces:** the fresh-pool pilot with the inventory only.

### I2 — No candidate is a search metric or method, and the ranking should change
The draft lists three evaluation-protocol questions. The charter goal and the 12-03 directive ask for derived metrics or methods. Zero gaps would be acceptable, but the draft also drops a charter-relevant method gap that it can cite.

**Counter-proposal (a missing gap).**
- *Is stage-2 search limited by evaluation noise or by the proposal distribution?* C-0009 records that 162 of 200 batches improved no budget incumbent, and the winning picks came late (rounds 149–174).
- Closest work is EvoPress (arXiv:2410.14649), which the draft itself found. It uses a fixed divergence fitness and does not separate the two causes. [FACT:arXiv:2410.14649]
- The cheapest check is zero-GPU. Use the 10,520 archived configurations and C-0018 (late incumbents moved by sub-noise amounts, currently parked). Estimate whether late improvements exceed the J re-measurement spread, then test a proposal rule against a random-restart baseline on the archive.
- **Who acts:** method designers choose between spending the budget on proposals or on repeated evaluation.

**Suggested order:** C-0090, then C-0091, then this search-method gap, with C-0089 as a task. C-0074 (complete-answer readout of the lookup edge) stays a task.

**Changes:** this adds a charter-relevant method candidate and removes the task from the top of the queue. **Replaces:** the draft's ranking and its shortlist item 1.

### I3 — C-0090 repeats a graveyard idea under another name, and its test is underpowered
- **It overlaps closed work.** G-0056 (on-policy O on the model's own greedy text) and G-0057 (first divergence from teacher text) were closed as metrics. The draft's `who_acts` is "benchmark-free metric designers", which is the same use. It does not state a met `revive_if`, nor does it say what prediction differs from those rows.
- **A reversal is the hard outcome to detect.** The test needs simultaneous paired intervals on opposite sides of zero at one cap. Fresh items in the verdict families are scarce (C-0022), so such a reversal is unlikely to be resolvable at 2–4 GPU-h.
- **Value 4 is too high.** Its likeliest outcome is "recovery is common to all configurations", which changes no action.

**Counter-proposal (cheaper and more decisive).**
- Run a zero-GPU stratification of the stored json_kv and ICL outputs. The 69 failures in C-0006 and the nine of 13 failed outputs in C-0079 are already generated.
- For each failure, record whether the output was a correct prefix followed by divergence, then compare knapsack and s0le by failure type.
- Only if the divergence types differ between arms, run the shared-prefix-error GPU pilot, and cite G-0056/G-0057 with the `revive_if` condition that is now met.
- Lower the value to 3.

**Changes:** it gates the GPU pilot on an observable difference. **Replaces:** the unconditional pilot.

### Minor points
- **I4 (minor), C-0091.** Check mask overlap before any accuracy ranking. Run one forward pass per layer under the two cache-commit boundaries, with the same prompt and ThinK on. Report the fraction of key channels pruned in the same positions. If the overlap is near 1.0, the idea is dead for about 0 GPU-h. If it is low, the 2–4 GPU-h pilot is justified. Value 2–3 is honest. The ThinK mask touches only the pruning axis, and the charter verdict protocol is one-shot, so a reuse protocol is outside the project's judge.
- **I5 (minor).** In the vote, `focus: [C-0089]` and `split: [C-0090, C-0091]` should follow the reordering above.
- **I6 (minor).** I verified MixQuant only. Right On Q (arXiv:2610.29378), KVzip and PM-KVQ are as cited by the draft and unchecked by me.

```verdict
pass: false
rank: []
issues:
  - id: I1
    issue: "C-0089 is presented as a value-4 research gap, but MixQuant (arXiv:2607.23047) already serves any budget with a single greedy pass that matches an ILP solver, which is a nested upgrade path. The draft's own evidence is an inventory of the project's archive, and the proposed retrospective best-compatible versus best-unrestricted comparison in one pool is biased by the winner's curse and by C-0003."
    counter_proposal: "Reclassify C-0089 as role task with value at most 2, parented to C-0003 and C-0009. Do only the zero-GPU inventory and cite MixQuant as the nested-greedy precedent. Keep the research question open only in the restated form: a nested greedy search over joint W/KV/prune against an unconstrained search at equal memory, after the inventory."
    severity: major
    changes: "C-0089 leaves the top of the ranking and the vote focus, and the 4-8 GPU-h fresh-pool pilot is not run."
    replaces: "The fresh-pool GPU pilot and the retrospective optimum comparison."
  - id: I2
    issue: "None of the three candidates is a search metric or search method, contrary to the 12-03 directive and the charter goal, and a charter-relevant method gap supported by C-0009 is missing."
    counter_proposal: "Add the gap 'is stage-2 search limited by evaluation noise or by proposal distribution?', with EvoPress (arXiv:2410.14649) as closest work, who_acts = search-method designers, and a zero-GPU first check on the 10,520 archived configurations (late-incumbent gains versus J re-measurement spread, then a proposal rule versus random restart on the archive). Rank order: C-0090, C-0091, the new search-method gap; C-0089 as a task; C-0074 stays a task."
    severity: major
    changes: "Adds a method candidate that can open a thread and reorders the shortlist."
    replaces: "Shortlist item 1 and the vote focus on C-0089."
  - id: I3
    issue: "C-0090 reuses on-policy and first-divergence ideas closed in G-0056 and G-0057 without naming a met revive_if, and a paired reversal test at 2-4 GPU-h is underpowered given scarce fresh items (C-0022). Value 4 is too high."
    counter_proposal: "First stratify the stored json_kv and ICL failures (the 69 failures in C-0006 and the 9 of 13 in C-0079) by whether a correct prefix was followed by divergence, compared across knapsack and s0le at zero GPU-h. Run the shared-prefix-error GPU pilot only if the divergence types differ between arms, citing G-0056/G-0057 and the revive_if that is then met. Set value to 3."
    severity: major
    changes: "The GPU pilot becomes conditional on an observed difference between arms."
    replaces: "The unconditional 2-4 GPU-h shared-prefix pilot."
  - id: I4
    issue: "C-0091 jumps to an accuracy-ranking pilot before showing that the cache-commit boundary changes the ThinK channel mask at all, and the charter verdict protocol is one-shot."
    counter_proposal: "Measure per-layer key-channel mask overlap between the two commit boundaries on one prompt with one forward pass; run the ranking pilot only if overlap is clearly below 1. Value 2-3."
    severity: minor
  - id: I5
    issue: "The vote's focus and split fields do not match the corrected ranking."
    counter_proposal: "Set focus to C-0090 and split to C-0091 and the new search-method gap."
    severity: minor
  - id: I6
    issue: "I verified only MixQuant (arXiv:2607.23047); the other citations in the draft were not checked by me."
    counter_proposal: "Owner re-fetches Right On Q (arXiv:2610.29378) before it is used as closest_work for C-0090."
    severity: minor
endorse: []
```

```searches-jsonl
{"query":"mixed-precision quantization nested budgets monotone bit allocation across memory budgets LLM weights KV cache upgrade path","where":"web","purpose":"Independent check of closest work for C-0089 under nested and any-size terminology","found":[{"id":"arXiv:2605.18475","title":"GAMMA: Global Bit Allocation for Mixed-Precision Models under Arbitrary Budgets","relevance":"partial","note":"Allocation under arbitrary budgets, re-solved per budget."},{"id":"arXiv:2602.17698","title":"ScaleBITS: Scalable Bitwidth Search for Hardware-Aligned Mixed-Precision LLMs","relevance":"partial","note":"Greedy allocation under an arbitrary global memory budget."}],"conclusion":"Nested or any-size precision work (Matryoshka Quantization, Bit-Stack, unverified recollection) exists; the joint cache and pruning extension is the only open part."}
{"query":"arXiv:2607.23047 MixQuant abstract","where":"arXiv","purpose":"Verify MixQuant's single-greedy-pass any-budget design","found":[{"id":"arXiv:2607.23047","title":"MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models","relevance":"high","note":"A single greedy pass serves any budget and matches an ILP solver, which is a nested upgrade path in effect."}],"conclusion":"The draft understated MixQuant; C-0089 is mainly a task."}
```