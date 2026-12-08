# Phase C': faithfulness check of `synthesis.md` (S2, iteration 1)

## 1. Items from A or B dropped without a stated reason

Every one of A's six problems (P1–P6) and both of B's problems appears in the synthesis. Each is either kept in the Divergent table and as a claim, or narrowed with a reason given in the Dropped table. A's P5 and P6 do not make the six-item shortlist, but they are kept as C-0018 and C-0019, and the text explains why they rank low. The remaining omissions are minor and do not block approval:

- **A's parking lot is not carried.** It held two items: using the AWQ draw as a search axis, and using arXiv:2608.15046's equivalence margins in place of the §7 no-loss clause. Both are out of scope, and the synthesis has no parking-lot section of its own.
- **A's P1 cost extrapolation is dropped silently.** A estimated that 5–6× the items, about 16–26 A100-h per configuration, would be needed. That figure rests on the comparator SE that R2 rejected, and the Dropped table's "MDE > 0.86" row covers the reason by implication. It would be cleaner to say so explicitly.
- **Two pieces of P3 evidence are omitted.** These are "crossed-context M scored quantized configs above FP16" and "low-margin versus confident tokens carry the signal by budget." They are supporting evidence, not separate problems.

## 2. Distortions, strengthening or misattribution

- **R1's correction about the 0.183 SE is carried accurately.** The synthesis describes it as pooled over ten budgets, six of them on HELMET-50 (`R9_codex.md`), not as A's mistaken "×2 ≈ four budgets."
- **Speculation stays tagged as speculation.** A's "common explanation for about 100 failures" stays [SPEC] and is explicitly parked. The historical numbers in A's P1 (1.22 / 1.12 points and the 18%) are relabelled as illustrative planning scenarios under stated independence assumptions. That is weaker than A's claim, not stronger.
- **The arXiv:2608.15046 attribution is corrected.** It now separates the five-of-eight reversals from the fivefold churn, following R2. R1 could not confirm the specific figures, R2 could, and both reviews recorded no suspected fabrication. Tagging this as [FACT] is acceptable given R2's check.
- **The arXiv:2407.09141 misattribution is fixed.** The Gaussian intervention perturbed log probabilities, not weights.
- **I spot-checked several numbers against the logs, and they match:**
  - `s0le` TREC coarse at 72.6 / 74.9 / 78.3 / 69.1 (`PROJECT_recent.md:12`);
  - AUDIT1's 591 Qwen pairs and 44–56% (`PROJECT_recent.md:36`);
  - J at 0.88 at 5.357 and D_zero at 0.92 / 0.27–0.41 (`PROJECT_recent.md:61`);
  - Qwen3 32K held-out J concordance of 0.327 (`LEDGER.md:11`).
- **One wording nit, not blocking.** C-0021 asks whether adjudication will "preserve a paired RAG advantage." The record shows no significant advantage: 22 versus 15 discordant items, p = .324. "The observed paired difference" would be more neutral. The `falsified_by` field and the main text already state the imprecision, so the claim is not strengthened in substance.

## 3. Conflicts settled by argument rather than by a resolving action

There are none. All five rows in the Conflicts table name a cheapest resolving action with a GPU-h figure:

- a CPU audit of verdict power and fresh items;
- a crossed seed-by-allocation contrast;
- R17 coverage and ordering checks, plus a matched FP16 verdict;
- blinded RAG adjudication;
- a deployment-memory check, plus a 32K test or a test beyond 32K.

R1 preferred A and R2 preferred B. The synthesis reports both views and does not declare a winner.

## 4. Fatal flaws or fabrication flags that were ignored

- **R1's fatal flaw on B's RAG problem is handled.** R1 said the effect is non-significant (p = .324). The synthesis puts the 22 versus 15 count and the Holm result beside the task means, drops "an established RAG factual improvement," and ranks the problem 5th with that limitation stated.
- **R2's three fatal flaws on A are handled:**
  - P1's feasibility bound is dropped, and only the CPU audit survives.
  - P2's allocation-rank inference is dropped. It is narrowed to fixed-allocation reproducibility, and C-0015 requires a crossed contrast for any ranking claim.
  - P3 and P4's universal conclusions are dropped, and only measurable questions survive.
- **Neither review suspected fabrication.**
- **R1's fixable points are all reflected:** the item-noise gate, the 48–64K Qwen3 boundary, the L40S/A100 mismatch, B's missing Calibrate Before Use and AUDIT1 precedents, R17's legal-set coverage and power, and the anchoring on the knapsack-versus-`s0le` cells.

## 5. Machine-readable blocks

- **Claims block.** I parsed it by inspection rather than with a script, because running the validator needed approval. The eight lines are valid JSON. IDs run C-0014 to C-0021 in order, starting from the given next free ID. All are `question` with status `open`, so no claim is marked `supported` or `refuted` without evidence. Every citation referenced in the claims (arXiv:2102.09690, arXiv:2109.05289) appears in the refs block.
- **Graveyard.** C-0018 and C-0019 sit next to closed rows: the optimizer's-curse rows and the free-running-metric family, G-0056 to G-0058. The synthesis states explicitly that they are descriptive reads and revive no closed family, so they comply with the graveyard rule.
- **refs-jsonl.** It has 8 entries with `arXiv:` IDs and exact titles. Each was verified in at least one candidate or review.
- **matrix-csv.** Every row has 9 fields, matching the header of `knowledge/literature/matrix.csv`.
- **Prereg.** Not applicable at S2.

```verdict
approved: true
issues: []
```