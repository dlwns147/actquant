## Faithfulness check: synthesis of the E-0003 analyses (thread T05, claim C-0033)

**Summary.** I checked the synthesis against both candidate analyses, both reviews and the raw E-0003 files. E-0003 was the planned seed replay of the Qwen3-8B compression search. The synthesis gets the core decision right. The numbers I checked match the raw files: hit rows per run, predicted-front sizes in the logs, the cost table and the 0.7996 / 0.2456 / 0.3083 GPU-hour figures. Its handling of candidate A's overstatements (the infeasibility claim, the mixed 93–167 range, the CUDA-specific cause) is well reasoned and matches the reviews. However, I am rejecting it for three faithfulness problems:

1. The ledger drops candidate A's main finding without saying why.
2. The PI brief leaves out the main conflict.
3. The research overview removes the paper citations behind one of its "established" items.

I am confident about all three.

### 1. Dropped items
- **The same-seed nondeterminism finding is missing from the ledger.** The two seed-0 replays had identical inputs but gave different predicted-front counts (15,308,028 vs 15,255,604). I confirmed both in `experiment/results/logs_text`. Both reviewers asked for this to be kept: R1 wanted it kept with its provenance caveat, R2 said "Retain A's comparison of the two seed-0 logs". The synthesis keeps it in the body (Divergent section and the first Conflicts row). But the new C-0064 claim records only hit counts, and the Dropped section gives no reason for leaving the front-count difference out.
- **The reframing of C-0033 is also dropped.** Candidate A argued that future tests of C-0033 should vary independent search runs, not seed values. R1 listed this as unique value that should survive. The C-0033 notes do not include it, and no reason is given.

### 2. Distortions
- **C-0064's predictions are circular.** Its prediction is "Recounting … returns 4 of 50", and its `falsified_by` is a recount. That is a bookkeeping check, not a scientific prediction. Candidate A's real falsifiable test was dropped: a replay with deterministic flags and the surrogate on CPU should propose identical batches. R1 had criticized candidate B's C-0064 for carrying no prediction, and the synthesis copies that weakness.
- **The Dropped section misstates A's proposal.** It lists "Using an archive subset to decide C-0033" as dropped. In fact A proposed *rewriting* C-0033 into a separate question about near-ties, and the synthesis ranks that same diagnostic third in its shortlist. Calling it "dropped" contradicts the shortlist.

### 3. Conflicts
All three conflicts in the table come with a cheap resolving action, which is correct.

### 4. Review flags
R2's "fatal" objection (the absolute infeasibility claim) is handled correctly: the synthesis drops it and states the reason. Neither review found a fabricated citation, and neither candidate cites any papers.

### 5. Machine-readable blocks
The `claims-jsonl` and `threads` blocks are valid. The new IDs are C-0064 and C-0065, in sequence from the given next free ID. C-0033 correctly stays `hypothesized`.

### 6. Brief
- **The Disagreements section is incomplete.** It mentions only the conflict over which question to pursue next. It leaves out the conflict over fixed-seed reproducibility (row 1 of the table) and the one over affordability (row 2).
- **"Why we think so" never says what the shared hits show.** It does not say that the two same-seed runs proposed different batches, so a reader cannot see why reproducibility is in question.
- **"Next" asks the PI to reconcile 0.7996 against 0.2456 + 0.3083 GPU-hours without explaining why.** The reason is that the charge matches the ledgered jobs being counted twice, and the inflated figure is already in the project budget.
- **"Prose fidelity" is never defined** for the PI.

### 7. Research overview
- **The literature item lost its citations.** The previous overview cited three verified papers: HELMET (arXiv:2410.02694), LongBench (arXiv:2308.14508) and Lost in the Middle (arXiv:2307.03172). The new text says only "Previously verified literature supports…", so a reader cannot tell what supports this established item.
- **G-0091 is called "parked", but it is a graveyard entry.** G-0091 is the archive search for configurations that beat the knapsack, estimated at about 300 A100 GPU-hours. "Parked" understates that the idea was killed and can only be revived under its `revive_if` condition.

```verdict
approved: false
issues:
  - "C-0064 drops candidate A's central observation without a stated reason, although both reviews asked to keep it: two seed-0 round-1 replays with identical inputs on L40S logged different predicted-front counts (15,308,028 vs 15,255,604). Add it to the statement with the provenance qualifier inside the statement (one run has no job-ledger entry), or give the claim status hypothesized and add a verifying rerun."
  - "C-0064's predictions and falsified_by are circular recount checks ('recounting returns 4 of 50'). Replace them with a falsifiable prediction, for example: two ledgered seed-0 round-1 replays with torch deterministic algorithms and a CPU surrogate propose identical 50-candidate batches; falsified if they still differ."
  - "C-0033's update notes omit the reframing that R1 marked for survival: because proposals differ at a fixed seed, any future test of C-0033 should vary independent search runs, not seed values. Add it, or state in the Dropped section why it is dropped."
  - "The Dropped bullet 'Using an archive subset to decide C-0033' misstates candidate A, which proposed rewriting C-0033 into a separate near-tie benchmark-spread question, and it contradicts shortlist item 3, which keeps that diagnostic. Reword the bullet to say what is actually dropped."
  - "Brief: the Disagreements section omits the fixed-seed reproducibility conflict and the affordability conflict (rows 1 and 2 of the Conflicts table); 'Why we think so' does not say that the two same-seed runs proposed different batches; 'Next' does not explain that the 0.7996 GPU-hour charge matches the ledgered jobs counted twice and is already in the project budget; 'prose fidelity' is not defined."
  - "Research overview: 'Previously verified literature supports…' removes the three verified citations that the previous overview gave (HELMET arXiv:2410.02694, LongBench arXiv:2308.14508, Lost in the Middle arXiv:2307.03172), so the established item has no named source; restore them. Also describe G-0091 as a graveyard entry with a revive condition, not as 'parked'."
```