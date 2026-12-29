## Recommendation

**Make the next six hours about preserving useful information during thinking, while keeping the demonstrated benefit of higher precision during the answer.** Finish steps 251–253. In parallel, test whether delaying the cut of the **slow heads alone** until memory pressure requires it preserves the mathematics gain without losing long puzzles.

The strongest opportunity is at N16 .50. The project now has evidence that *when* a recurrent state is written matters enormously. It also has evidence that protecting answer writes alone cannot secure the lead. The missing decision is which memories can safely lose precision while reasoning is still underway.

I would run one additional natural-generation comparison at N16 .50 before building another score. At the same first-full-memory boundary as XE, lower only the slow, inexpensive heads identified by the existing calibration measurements, then let X allocate the remaining bytes. Compare against XE, which immediately lowers all 573 heads, and XW, which lowers the 162 slow heads from the start. Use the existing answer procedure for a matched diagnostic, followed by a causal implementation if the result warrants it.

The 162-head set is a diagnostic here. Its usefulness was discovered through graded experiments. A deployable selection rule still needs to follow from measured state dynamics and token effects, independently of those grades.

## What changed in six hours

The review window produced two substantial advances. It eliminated an attractive but poorly exposed mechanism and found a much larger, experimentally controllable effect.

### The previous recommendation was tested well

The 03:57 choice in `decisions.jsonl` asked whether the surprising preference for 2-bit over 4-bit state survives real consecutive writes, affects heads the allocator actually lowers, and improves allocation.

Step 242 answered the first two questions.

- The reversal survived on both original heads across four texts with 1,536 consecutive real writes.
- Taking the scale from the unrounded reference removed **91–92%** of their 4-bit state error. This supports the scale-feedback explanation.
- Only 0–2.9% of heads actually exposed to sustained 4-bit storage by X showed the reversal across the six deployment cells.

The earlier CPU decoding error involving the dither phase was found and corrected. The GPU evidence remained intact. The new exposure result justifies stopping before trajectory exchanges, despite the shorter replay than originally proposed.

The fitted price also received a fairer test. Its held-out log error improved from .709 to .284, yet plans selected by that price produced **6.1% more KL** than X on real schedules. Adding the remaining lifetime still produced 4.1% more. The separate age-aware calculation forecast at most 1.7% improvement, allowing eight queued runs requesting 2.3 GPU-hours to be withdrawn.

These are useful negative results. They distinguish an explanatory model of quantization error from a model that can choose better allocations.

*Evidence — `experiments/E-0194/log.md`, 03:59–05:29, r3430, r3442–3449, withdrawn r3450–3457, `read242.txt`, `read240b.txt`, `read243.txt`, `age243.txt`.*

### The new finding is considerably stronger

The project isolated a failure that initially looked like lost reasoning. Many puzzles were solved correctly, but their JSON failed during output.

Step 245 showed that raising the 162 heads from 2 to 6 bits during the answer recovered 17.9 points on closed puzzles. Step 246 paid for that increase inside the memory ledger and retained a large advantage. Step 247 showed that keeping the same heads at one intermediate precision throughout did poorly on mathematics.

Then step 250 localized the damage further. On identical thinking histories, moving the precision increase from the block following `</think>` to the block preceding it reduced strict JSON failures from **86 to 7 among 382 closed puzzles**. The corresponding benchmark gains were 6.2 and 7.0 points.

That is a credible intervention on the timing of state precision. It establishes that the affected interval matters and that restoring precision later cannot reliably repair its consequences. Step 253 is appropriately testing how much of this survives with the subsequent wording held fixed.

There are two remaining qualifications. Step 250 anticipates the boundary by up to 127 tokens, and moving the boundary also changes some final thinking writes. An immediate increase when the closing token is observed remains unmeasured.

*Evidence — E-0194 r3459–3466, r3467–3470, r3496–3499, `read245.txt`, `read246.txt`, `read247_b60.txt`, `gap248.txt`, `read250.txt`, `code/mk250.py`.*

## Why the next decision should move upstream

The most informative comparison is now a simple policy that reads the prompt and uses the already measured mathematics and puzzle configurations separately.

| Development setting | X | XR, selected 162 heads | Label-free 573 heads, early answer rise | Simple prompt choice |
|---|---:|---:|---:|---:|
| N8 .60 | 66.5 | 90.0 | 88.0 | **91.8** |
| N8 .50 | 58.2 | 87.5 | 83.0 | **88.2** |
| N16 .50 | 65.5 | 79.8 | Pending, different thinking schedule | **88.8** |

The prompt policy was assembled post hoc and deserves independent confirmation. Nevertheless, it is inexpensive, implementable and directly relevant to whether changing state precision during generation adds value. The user's December 28 15:50 concern about gains from weak utilization makes this comparison particularly important.

The remaining room for answer-only improvements is smaller than the strict JSON counts suggest. I checked the stored benchmark grades beside the diagnostic counts.

- At N8 .50, XR has 183 benchmark-correct answers among its 202 reanswered puzzles, with seven unfinished and twelve finished but incorrect. The strict diagnostic reports eighteen parse failures and one wrong grid.
- At N8 .60, XR has 183 benchmark-correct among 196, with two unfinished and eleven finished but incorrect.

Even recovering **every finished incorrect puzzle** while changing nothing else would take XR from 350 to 362 correct at .50 and from 360 to 371 at .60. The prompt choices already achieve 353 and 367. Those optimistic ceilings leave only 2.25 and 1.0 points, respectively.

For XE at N16 .50, I counted the raw thinking results. Of 400 texts, 352 close normally, eight stop inside thinking and forty reach the limit without closing. Even giving all eight exceptional cases full credit under the existing end rule, the ceiling is **360/400**, against 355 for the prompt policy. The answer run can establish useful recovery, but the thinking schedule already limits the maximum lead to 1.25 points.

These are ceilings on the particular interventions and saved histories. They say nothing against a better thinking schedule.

*Evidence — `read246.txt`, `read246_c50.txt`, `oracle248.txt`, `oracle248b.txt`, `kind248_b50.txt`, `read250.txt`, `code/read179a.py`, `code/grade246.py`; data-store `E-0194/b/results/side_246_yb{50,60}.json` and `E-0194/b/q179c50XE{0,1}.jsonl`, r3488–3489.*

**One reporting change would help immediately.** Have the diagnostic reader join each strict parse outcome to the actual benchmark grade and end-rule status. Report the recoverable benchmark errors alongside the mechanism counts. The two readers deliberately answer different questions, but their current separation makes it easy to overestimate the value of a repair.

## The decisive experiment

There is already unusually good evidence for separating the time of the cut from the heads affected.

On December 28, step 220 lowered only the slowest 162 heads among the inexpensive 2-bit candidates on common prefixes. Mathematics rose from 27.0 to 71.5, with puzzles falling from 52.0 to 43.5. Step 223 reproduced the mathematics gain on calibration items, while another set of 175 slow heads at 3 bits devastated puzzles without improving mathematics.

Today, step 249 found that waiting until memory first fills at N16 .50 raises puzzle closure from 77.5% under XW to 86%, while mathematics closure falls from 96.5% to 90%.

That comparison changes **both the moment and the set of heads**. The missing combination is unusually valuable.

| Thinking intervention | At token zero | At first full memory |
|---|---|---|
| Selected slow heads | XW, measured | **Missing comparison** |
| All 573 candidates | XC, measured at N8 | XE, measured at N8 and N16 |

The first experiment should fill the upper-right cell at N16 .50. Reuse `mk249.py` with only the initial cut set changed, run the same queue afterward, retain the cap and existing two seeds, and verify the resulting schedules against the ledger. Record subsequent head cuts and KV changes because these are consequences of the intervention.

Before launching, freeze the following interpretation.

1. **Check the attainable result first.** Count normally closed texts, eligible end-rule cases and irrecoverable cuts. A two-point lead over the current 355/400 prompt comparator requires at least 363 potentially correct texts. Stop the expensive answer branch if that is impossible.
2. **Test the mechanism on common prefixes.** Reuse the existing calibration texts around memory pressure. Compare delayed slow-only, delayed all-head and X schedules. Measure effects on later high-confidence factual tokens, structured commitments and their logit margins, separately from ordinary wording. Use the same comparisons on mathematics and puzzles. Treat closure as a failure diagnosis.
3. **Demand a prediction before selecting a new set.** A plausible explanation is that the mathematics benefit depends on disturbing a subset of long-lived, inexpensive state, while the additional cuts destroy information still needed by downstream reasoning. If delayed slow-only preserves those later reads and retains the mathematics benefit, derive the selection rule from measured retention and damage per byte. Test it on fresh head groups and texts before calling it a contribution.
4. **Use natural answers as the verdict.** Require a paired advantage over the prompt policy, compare against the strongest fixed-state progressive-KV rival and X at the same cap, and confirm measured peak memory before a deployment claim. The initial development screen is insufficient for the final claim.

The proposed experiment is approximately two GPU-hours for the thinking screen, based on r3488–3489, and up to another 2.4 requested GPU-hours for the answer branch, based on r3500–3501. It can proceed alongside the existing runs.

If the slow-only intervention loses puzzle closure or still cannot clear the attainable-result threshold, stop searching this family of fixed head sets at N16. That would give the current online write-sensitivity investigation a much clearer question to answer.

## Continuing the current course and the strongest alternative

**Keep steps 252 and 253.** They are the right inexpensive tests of the answer mechanism. Step 252 distinguishes groups of heads. Step 253 asks whether damage persists in fixed-text replay and whether an ordinary KL price sees it.

I would make one supplemental reading before interpreting step 253. The proposed comparison sums up to 512 subsequent tokens. The saved `q179c50V_w1..w8.json` specifications include texts with only 459, 665 and 681 tokens remaining from the answer boundary. Later interventions therefore have unequal observable horizons. Report the frozen result together with a common-horizon paired comparison and the number of eligible comma positions. In particular, compare L1 against L2 directly. Those rows most closely reproduce the accumulated low-precision history of the measured intervention. This requires no new replay.

Even a large positive result would explain why protecting answer writes helps. It would leave the reason for early low precision on mathematics unsettled. The entropy-drop candidate illustrates that danger. Step 244 initially obtained rank correlations of .816 and .821, then failed on eight unseen head groups, where ordinary negative KL ranked better. The prior failure argues for testing any new price on a genuinely unseen allocation before expanding it into a per-head estimator.

*Evidence — E-0194 `fork244.txt`, `fresh244.txt`, `code/mk252.py`, `code/mk253.py`, `code/read253.py`, r3502–3506; `process/consults/c176/mine.md`, log 09:40.*

**The strongest unmeasured alternative is a causal, immediate precision increase at the observed closing token.** This is worth a cheap engineering and mechanism test because the current 128-token boundary creates much of the measured damage. First establish whether the state store can switch independently of the KV block boundary under the same byte accounting. Then replay a small matched sample spanning the observed range of boundary offsets, with the immediate rule between the existing early and late controls. Measure the later comma logits and natural parse failures. If it recovers the early control, use it in the successful thinking arm. If it does not, the last thinking writes or other boundary-associated changes deserve attention.

I would prioritize that over an online predictor of the answer phase. The model already emits a usable event. Predicting it is valuable only if the necessary protection precedes that event.

The literature strengthens the need for this distinction. [ThinKV](https://arxiv.org/abs/2510.01290) already makes precision depend on the kind of reasoning underway for KV storage. [The recent recurrent-state precision study](https://arxiv.org/abs/2612.29580) documents increased budget exhaustion under reduced state precision across ten reasoning models. The project's particularly interesting evidence is the opposite response of some low-precision cuts on mathematics, combined with the irreversible damage of specific later writes. That is a stronger research claim than phase-dependent precision alone.

## What has slowed progress over three days

On December 26, step 123 already showed how strongly the conclusion changed between natural and enforced endings. On December 27, the step 164–172 comparisons showed that much of the apparent gain over fixed-state rivals was reach. On December 28, the stronger progressive-KV plus mixed-state controls, the correction ablation and the user's interventions clarified that a more distinctive contribution was needed. Steps 220–224 then found a much larger behavioral effect than the correction itself.

The weakness has been **testing a promising explanation without first checking how much of the remaining decision it can change**.

Three instances point to the same remedy.

- Step 236's promising large-cut result was subsequently found to require more time at the lowered width than deployment usually provides. Partner p117 corrected the interpretation at 04:46 and prompted the real-schedule test.
- The c175 consensus relied on the claim that X already lowered the 162 heads to 2 bits. The subsequent `end248.py` check found only two such heads at N8 .60 and ninety at .50. The earlier statement was specific to the tight N16 plan. The proposed rule was correctly revised before launch.
- The prompt comparator surfaced through p120 at 07:29. The answer-recovery experiment then continued to be judged against thresholds that could be passed while losing to that comparator. The N16 closure count now makes that limitation calculable before the answers finish.

The practical fix is a short, automatically generated table attached to each proposed experiment and blind consultation. It should contain actual exposure by cap, the strongest simple comparator, the number of benchmark failures the intervention can touch, the optimistic recoverable gain and the cheapest missing comparison. These are already mostly available from saved schedules and grades. Asking the models for explanations after supplying that table should improve idea selection without reducing independent invention.

The project has made useful corrections quickly. I found no evidence that sustained GPU scarcity was the principal bottleneck this window. The 09:40 storage refusal delayed the next launches by about five minutes, resolved by the verified archive at 09:45. The more consequential saving was the 2.3 GPU-hours canceled after p118's attainable-gain calculation. Automating that calculation is more valuable than maximizing occupancy.

The assessment remains limited to development results, ledger accounting and the recorded runs available at review time. I found no established reason to invalidate the running experiments. Their scope and the eventual causal implementation still matter.

```review
direction: {next: "At N16 .50 test lowering only the inexpensive slow heads when memory first fills, alongside the running answer-write diagnostics. Derive any subsequent selection rule from measured retention and downstream token damage.", why: "The answer-write intervention is real, but the existing thinking histories leave too little room over the prompt-based rival. The delayed slow-only comparison separates two decisions that XE changed together and tests whether the mathematics gain can coexist with preserved puzzle reasoning.", evidence: "E-0194 r3264 and r3280 isolate the slow-head mathematics gain. r3488-r3489 give XE 352 normal closures and eight additional end-rule candidates out of 400, compared with 355 correct for prompt choice. r3496-r3499 reduce strict parse failures from 86 to 7 among 382 closed puzzles. read250.txt, oracle248.txt, oracle248b.txt, code/mk249.py.", test: "Run the missing delayed slow-only arm on the same N16 .50 items and seeds, with X allocating remaining bytes. Compare closure ceilings and later factual-token margins against XE and XW. If at least 363 outcomes remain recoverable, run matched answers and compare paired benchmark accuracy against prompt choice, X and the strongest fixed-state progressive-KV rival. Check immediate causal restoration on a small sample.", cost: "About 2 GPU-hours for thinking, up to 2.4 additional GPU-hours for answers if justified, plus saved-output analysis and a small causal-switch smoke test.", decide: "If delayed slow-only preserves the mathematics gain and restores enough puzzle outcomes to beat prompt choice, derive and independently test a label-free retention-based allocation rule. Otherwise stop fixed-set timing variants at N16 and pursue online write sensitivity only where held-out token evidence predicts a decision the prompt policy misses."}
blockers: []
```