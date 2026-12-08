# Phase C′: synthesis faithfulness check (thread T05, C-0033)

## Summary
I checked the synthesis against both candidates and both reviews. The claim under test is C-0033: changing only the stage-2 search seed selects materially different Qwen3-8B allocations with indistinguishable prose-fidelity J and different benchmark macro scores. The synthesis is faithful. Every substantive item from both candidates is either kept or dropped with a stated reason. The fatal flaw each review raised is turned into a resolving action rather than argued away. The brief states nothing more strongly than the body supports. I found a few minor gaps, none serious enough to reject, and I list them below so a later round can tighten them.

## 1. Dropped items
- **A's four-hypothesis table** (seed near-ties, convergence, under-convergence, verdict-noise ties) is kept. It appears as the four rows of the prereg hypothesis table, including the under-convergence case ("reproducible log-J gap outside the repeatability band, routed to S3").
- **A's CPU document bootstrap** is kept as a separate calibration-sensitivity diagnostic and ranked third. The stated reason is R2's counterexample: resampling the archive cannot reveal allocations the archived seed never visited. A's synthetic-archive sanity check is kept with R2's tie-splitting fix.
- **A's single-seed GPU run** is kept as shortlist item 2. Its "retire the claim after one matching seed" rule is dropped, with the reason given: one new seed cannot measure a range among three new seeds.
- **A's critique that the claim's ≥1-macro threshold sits at the random-pair level (1.08)** is partly reframed. The synthesis follows R2 in saying 1.08 is not a noise cutoff, because random pairs also differ genuinely in allocation. It keeps the threshold-noise concern by adding a paired query-cluster bootstrap and flagging the max-minus-min selection bias. That is a reasoned treatment, not a silent drop.
- **B's items** are all kept: the exact-match cache charged against the evaluation budget, locking picks before opening benchmark outputs, distances among the new picks, and the serialization and fictitious-seed known-answer checks.
- **R1's shared blind spot** is kept. The stage-1 sets exclude all three knapsack components, so a stage-2-only rerun cannot bear on reachability or settle C-0011 (the parent question of whether an independently generated pool beats both baselines). This appears in the body's scope paragraph and in the prereg's last line.

## 2. Distortion, strengthening, misattribution
- I found no case where speculation was promoted to fact. Ledger figures match what R1 verified: G-0112 (mean macro gap of 1.10 points for J-tied pairs versus 1.08 for random pairs), G-0123 (an arm 0.001 ln J from the minimum lost 2.54 macro), the 31–48 GPU-hour search cost, and roughly 4.4 A100-hours per benchmark evaluation.
- The "Dropped" section calls A's decision rules a "fatal mismatch". That is R2's wording. R1 judged the same rules non-fatal and said they should demote P2 rather than cancel it. Both reviews agree the rule should not cancel the seed test, so the outcome is faithful. The wording sides with one review without noting that the other disagreed on severity. This is minor.

## 3. Conflicts resolved by argument vs action
- **Which proposal goes first** is resolved by action: a 0-GPU-hour archive inspection settles whether the bootstrap is feasible.
- **One seed versus three** is resolved by action: a replay-and-pricing feasibility gate, with an explicit stop if a completion estimate within 64 GPU-hours cannot be justified.
- **How to measure noise** is resolved by action: separate fixed-input J repeats, a paired cluster bootstrap at 0 GPU-hours, and an optional identical-input repeat that is labelled as a single discrepancy.

## 4. Review-flagged fatal flaws
- **R1 on B** (no cost estimate; three seeds likely over the cap) is addressed. The synthesis states 93–144 GPU-hours, notes that 31–56% of search work would have to be saved, makes the GPU phase conditional on the feasibility result, and keeps the question open if the estimate fails.
- **R2 on A** (the bootstrap cannot rule out seed dependence; one seed cannot measure a three-seed range) is addressed through the dropped rules.
- **R1's point that the A P2(d) re-score may be degenerate** is addressed by relabelling it as an execution-variability check rather than a noise estimate.
- **R2's request to define the repeatability band when scoring reproduces exactly** is addressed: the band is the larger of two within-pair discrepancies, floored at one stored rounding unit.

## 5. Machine-readable blocks
- No new claims are added, so the next free ID, C-0035, goes unused. No status changes and no supported or refuted labels without evidence.
- The prereg is complete. It has a plain-words summary, target claim, a hypotheses table with contrary observations, design, metrics (including an explicit distance formula), known-answer checks, a decision rule per outcome, a budget with a cap and stop rule, wall-clock, and pseudocode.
- I can't confirm that the fence tags `~~~prereg` and `~~~brief` parse correctly; I am assuming the engine accepts tilde fences. Their content is valid Markdown.

## 6. Readability
The body is understandable on its own. J, the targets, G-0112, G-0123, the stage-1 restriction and the knapsack components are each explained at first use. Minor readability gaps:
- The prereg hypothesis table uses "0.3 standardized allocation units" before the Metrics section defines them.
- "S8" appears without a gloss; S3 and S7 are glossed.

**Brief:** it is in English, has no tags, IDs or A/B labels, and labels support honestly ("reasoning only", "we don't know yet"). It has two small gaps:
- The section headed **"Result."** describes the proposed design, not a measured result. A reader skimming it could misread it.
- It omits the scope limit that a stage-2-only rerun searches a space that already excludes the knapsack's components.

Neither gap overstates anything.

## 7. Research overview
The synthesis has no `research-md` block, so there was nothing to check.

```verdict
approved: true
issues: []
```

**Non-blocking suggestions for the next round:**
1. Rename the brief's "Result." heading to "Proposed test." so the PI doesn't read it as a finding.
2. Add the stage-2-only scope limit to the brief.
3. Note that R1 rated A's cancel rule as non-fatal.
4. Define "standardized allocation units" where the hypothesis table first uses them.