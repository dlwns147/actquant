# Make the width reversal earn a place in the dynamic allocator

**Keep step 240 running, and use the next six hours to test whether the cost of a state width depends on how long a head will remain there.** The strongest discovery this window is that repeated 4-bit writes can eventually cause substantially more damage than 2-bit writes. The opportunity is a method that predicts when to skip an intermediate width or delay entering it, while paying for that decision elsewhere in the same memory budget.

There is an important qualification. I checked the actual X schedules. **The two heads exhibiting the spectacular reversal never enter 4 bits in X.** Across all 2,400 schedules at .50 and .60, layer-0 heads 16 and 17 finish at 6 and 8 bits respectively. Protecting them cannot improve X. The immediate question is whether the same phenomenon occurs in heads that X actually exposes.

There is a particularly cheap place to look. Layer-0 head 6 is scheduled to spend at least 2,944 tokens at 4 bits in every N8 .50 schedule and 4,352 at .60. Actual generation reaches at least 1,024 tokens into that interval in **341/400 and 263/400** cases respectively. At .60, global head 75 enters 6 bits and stays there. Exchanging their width trajectories gives a concrete equal-memory intervention with unchanged KV timing. Use these as a diagnostic pair, alongside other exposed heads selected by the same rule before seeing outcomes.

I obtained these counts directly from `E-0191/specs/q179{a,b,c}{50,60}X{0,1}.json` and `E-0194/b/results/side_q179b{50,60}X.json` in the experiment data store. The counts concern scheduled exposure and generated length. They establish opportunity, not sensitivity.

## What changed in six hours

The previous review's chosen direction produced useful negative evidence and a much stronger question.

| Test | What it established | What remains open |
|---|---|---|
| 227, r3314–r3321 | Loss on digits and values separated harmful from harmless cuts by only 1.07× against the required 2×. All-token loss gave .87×. | The proposed binding-token account failed its first quantitative test. |
| 225, r3309–r3310 and companion runs | Lowering 98 third-quarter heads to 3 bits lost 36.5 puzzle points. Even 4 bits lost 24.5. Entropy forecast both harmful before grading. | The 4-bit entropy forecast was barely above threshold. The mechanism and a reliable price were unresolved. |
| 234–235, r3349–r3356, r3336–r3348, r3357–r3361, r3370–r3377 | None of six proposed scores passed the original joint criterion. On eight unseen sets, reverse KL ranked puzzle loss at .952, forward KL .905, entropy .762. Equal-byte 3-bit allocations achieved 81.9, 49.4 and 14.4% according to head selection. | Every score got that large equal-byte comparison right. No new score established an advantage over ordinary replay. |
| 236, r3378–r3401 | A fitted per-head price beat X by 29% in KL at 8 MB freed and 23% at the .50 endpoint. It also beat the layer-only price by 62% at 8 MB. At 2, 4 and 6 MB it was worse than X by 339%, 297% and 68%. | Head selection matters. Fitting on heavily damaged random plans failed to resolve cheap decisions early in the schedule. |
| 239, r3402–r3409 | On 40 paired texts, the two isolated heads at 6/4/3/2 bits incurred 9.8/419/138/53 nats. The 4-to-2 ratio was 7.9 [7.0, 8.9]. Keeping layer 0 at 6 while the rest ran at 4 reduced KL from 852 to 129. | The reversal is real for the tested intervention. Its prevalence, cause and value under actual memory pressure remain unmeasured. |

Sources throughout are `experiments/E-0194/log.md`, 12-28 22:34–12-29 03:45, `read227.txt`, `read234.txt`, `forecast235.txt`, `grade235.txt`, `read236b.txt`, and `read239.txt`.

The strongest benchmark improvement came from a separate intervention. XW put 162 heads at 2 bits immediately. It gained 21.2 points at N8 .50, 21.8 at N4 .50 and 16.5 at N4 .60. The early comparison largely answered the previous review's timing question. By token 5,120, before X lowered anything and while KV was identical, 31.2% of XW answers were right and closed against 2.2% of X. The early intervention itself changes generation.

But XW lost 16.5 puzzle points at N8 .60 and 22 at N16 .50. The diagnosis also changed materially. Many otherwise correct grids failed parsing because the model omitted a comma before `"solution"`. The earlier broken-key explanation was withdrawn. This is evidence about a specific output failure, and a reason to retain answer-region measurements in the next test. XW remains a valuable intervention and benchmark. Its selection rule does not yet meet the user's requirement for a derived method.

(`RESEARCH.md`, XW row; `log.md` 22:02, 22:38, 23:03; `early228.txt`, `fmt228.txt`, `code/key231b.py`.)

## Why this matters after three days

The user's latest instructions are unusually clear. The contribution must solve a problem inherent in mixed or changing state precision. Accuracy is the verdict. The proposed solution must follow from an explanation of changes in tokens, logits and errors. Existing methods using memory poorly are insufficient grounds for claiming a method contribution (`process/goal_sources.md`, 12-28 08:54, 09:48, 15:50, 21:44 and 21:48; `RESEARCH.md` Queue).

Three days of results narrow that problem considerably.

- **December 26.** Step 103c already showed the first-order price accounting for roughly .6 of measured damage on quiet plans but only .10–.15 on uniform 4-bit plans. The 07:33 entry explicitly proposed closed-loop growth, including feedback through the next rounding scale, and a per-head stability test. Step 116 again found that changing which tokens were priced could improve ordering without accounting for the size of the failures.
- **December 27.** Step 141 rejected the initial retention-based ordering and found little gain from choosing separately per text. Step 157a achieved .964 rank correlation for schedule damage, matched by bytes and exceeded by the simple state-last ordering. This was an early warning that a good aggregate ranking can leave the actual allocation decision unresolved.
- **December 28–29.** Step 200 reduced the targeted write-law discrepancy dramatically without improving read error. Step 201 found an unresolved +2.25 [0.0, 4.5] accuracy effect of the deployed correction across six cells. Step 214 established the competitive boundary. At .50 X beats the tested fixed-state PM-KVQ rivals. At .60 its leads over the mean-5-bit rival are 0, 4.5 and 2.5 points across N4/N8/N16, without a demonstrated lead across those settings. Step 239 now gives a concrete failure of the usual assumption that more precision reliably buys less damage.

(`E-0194/log.md`, 12-26 07:33 and 13:37, 12-27 03:11 and 04:54, 12-28 10:14 and 11:44, 22:14 and 22:41; r1679, r2114–r2117, r3066–r3067, r3214–r3219, r3291; `RESEARCH.md`.)

The weakest link has been **turning a known mechanism into a discriminating decision at the deployed operating point**. The project has generated plenty of ideas. The earlier closed-loop hypothesis was recorded, and the protected heads were remembered by p116. What was missing was an explicit check that the phenomenon an experiment isolates occurs in the schedule the method must improve. Step 236 exposed a second version of the same problem through the mismatch between its calibration masks and actual low-damage decisions.

Add one requirement to the experiment plan. Before expanding a mechanism into a score, show its exposure in the current schedule, the competing equal-byte action, and the observable predicted to change. That would have connected the December 26 clue to an actionable test sooner. The record does not establish that the earlier clue went unread.

## The decisive test

### 1. Establish what actually accumulates

Use several **non-repeated** recorded input sequences extending beyond the observed reversal, initially for exposed heads and the two positive controls. Replay the deployed write with the real preceding width and the actual transition time. Measure by time since transition:

- Fresh rounding error and its correlation with the accumulated error remaining after the exact update.
- Relative state error, next-read error and signed gain on the reference read.
- The distribution of scales and the fraction of small updates that disappear or reverse.
- Paired output KL in short and long windows, including confident tokens and the answer region.

There is a simple accounting identity worth using before choosing a model. If \(e_t\) is the state error, \(A_t\) the exact update's action on previous error for fixed inputs, and \(r_t\) the new residual from the deployed write, then

\[
\|e_t\|^2
=\|A_t e_{t-1}\|^2+\|r_t\|^2+
2\langle A_t e_{t-1},r_t\rangle.
\]

Summing these measured terms separates the survival of past error from fresh noise and coherent reinforcement or cancellation. It requires no assumption of independent noise. Project the same decomposition onto the next query where possible. The resulting method should predict **cumulative read damage over the scheduled residence time**, including the error inherited at a width change. A steady-state estimate alone can miss a reversal occurring after the next scheduled cut.

The evidence for this distinction is already on disk. For head 17 the periodic replay's late state errors at 4 and 2 bits are 18.04 and 5.17, while relative squared read errors are 1.986 and 1.641. For head 16 the corresponding reads are 1.737 and .478. State energy alone cannot explain the observed output ratio. Also, the 2-bit codec uses odd levels and dither, so the proposed explanation that narrower codes simply erase small components needs direct measurement (`longrun239.log`, `code/longrun239.py`, `E-0187/code/replay187d.py:79–85`).

The 03:45 explanation is plausible but preliminary. Its CPU replay repeats 256 inputs from one text. The earlier short replay and the correction-off comparisons do not isolate coherent bias. The researcher's withdrawal of that inference after p116 was appropriate.

This distinction also matters for originality. [Preserving Updates in Low-Bit Recurrent State Quantization](https://arxiv.org/abs/2610.15709) already identifies coherent rounding error, lost small updates and reversed updates, and proposes directional rounding. The stronger claim available here is that the preferred width can reverse **with residence time**, and that this changes a joint allocator's decisions. The live literature check and the project's k68 prior review support treating generic accumulation and replay-based KL pricing as existing ideas. Novelty of the proposed residence-time rule remains to be checked.

### 2. Test an exchange before building another full price table

Freeze the predicted ordering of a small number of exchanges from the CPU observations. Include head 6 versus 75 at N8 .60, conditional on the measured prediction, and additional pairs selected without answer labels. Compare the following on identical held-out texts:

1. X's actual trajectory.
2. Exchange the two heads' complete width trajectories, maintaining the same bytes at every transition.
3. A simple control that protects the early layer wherever the same exchange permits it.
4. The corresponding choice from the fitted step-240 price, once available.

Keep the KV trajectory, write codec, starting state, reference and trigger times identical. Verify bytes with the existing ledger. For pairs with different predicted short- and long-window orderings, require the predicted crossover in paired output damage. Use a few deliberately predicted non-reversing pairs as controls.

The cheapest informative outcome is a repeatable reversal in the deployed range and a lower cumulative KL for the predicted exchange, with a paired interval excluding zero. Before generalizing, require it to improve over the simple layer preference on additional exposed heads. If only the two already protected heads reverse, stop this line as an allocator. If the effect transfers but the same layer-only exchange wins equally well, retain the simpler baseline and investigate what the price adds.

If it passes, turn the measured duration-dependent cost into a choice among feasible width trajectories, allowing direct skips. Validate the resulting plan against X, the best surviving step-240 plan and the fixed mean-5 PM-KVQ rival at N8 .60, with .50 as the second setting. Report the measured peak, paired natural accuracy, maths and puzzles separately, and output failures. Accuracy must remain outside the price.

### 3. Continue step 240 as the strongest competing direction

Step 240 is well justified. Its masks include low-damage plans near X's ordering and vary KV alongside state. It addresses the measured weakness of step 236 directly. Keep its frozen rule and its stopping condition, including no third fit if it fails (`code/mk240.py`, r3410–r3425).

Its limitation is visible in the specification. Each calibration row applies a selected plan at one cut time. That can measure the damage of an allocation reached in one jump. It cannot establish whether reaching the same widths through different earlier widths and residence times produces the same damage. The paired trajectory test buys exactly that missing information.

I would choose step 240 alone if the exposed-head screen fails. It has already earned that position through the large-budget results of step 236. Conversely, a successful duration-dependent exchange would identify a mechanism that a more accurate static price can still miss.

The strongest other alternative is a write-codec change that prevents coherent accumulation. Its cheapest observation is the signed cross-term measurement above, with correction on and off, followed by a directional-rounding control only for heads showing persistent reinforcement. Step 200 makes another broad correction search unattractive without that evidence.

## Speed and resources

The work can proceed concurrently. The CPU screen and schedule audit need no training or generation allocation. Step 239 consumed **2.33 GPU-hours** in total for 40 texts and 19 rows per text (`jobs.jsonl`, r3402–r3409). A smaller paired exchange screen should fit within roughly 1–2.5 GPU-hours on similar hardware, allowing for batching and sequence length. This is an estimate. The natural-answer comparison is a subsequent expense conditional on the screen.

One avoidable loss is established. The first step-235 replay used 100 launcher slots for groups of 19 despite the intended 95. Three runs consumed **0.6831 GPU-hours** before failure or termination. Five others were withdrawn before starting. The replacement launcher and whole-group check were already installed at 00:56 (`jobs.jsonl`, r3362–r3377; `log.md` 00:52; `code/k235.sh`, `code/refill235.py`). Make that group-size assertion common to every replay launcher. The earlier wrong end-rule runner cost seconds. I found no evidence sufficient to charge a material interval of idle cards or a duplicate completed accuracy experiment.

As of the 03:47 status record, all eight gs14 cards were occupied and 16 runs were active. The user permits all eight and continued Slurm use. Keep the paired diagnostic small and ready for the next available allocation. The greater speed gain comes from pruning hypotheses before a full price-table build.

The current step is valid for its stated calibration question. Its ability to settle a different question about the history of width changes remains open.

```review
direction: {next: "Finish step 240 while testing whether residence time reverses the preferred state width in heads that X actually lowers. Use non-repeated closed-loop replay and an equal-byte exchange of complete head trajectories.", why: "A duration-dependent width reversal could supply the missing dynamic-state contribution. The two spectacular examples are already protected by X, so transfer to exposed heads is the decisive question.", evidence: "E-0194 r3402-r3409, read239.txt: isolated 4/2-bit KL ratio 7.9 [7.0, 8.9]. E-0191/specs/q179{a,b,c}{50,60}X{0,1}.json: heads 16 and 17 never below 6 bits in 2400 schedules. N8 head 6 reaches 1024 writes at 4 bits in 341/400 at .50 and 263/400 at .60. r3394-r3401: fitted price +339% KL at 2 MB and -29% at 8 MB.", test: "Measure inherited error, fresh rounding, their signed cross-term and next-read damage over real width transitions. Freeze short and long predictions, then replay X against matched trajectory exchanges including heads 6 and 75 at N8 .60, a layer-only control and step 240. Keep KV timing and bytes identical.", cost: "CPU screen in parallel with step 240, then approximately 1–2.5 GPU-hours for a small paired replay, based on 2.33 GPU-hours for step 239. Natural generation only after transfer.", decide: "If exposed heads show the predicted crossover and exchanges lower held-out cumulative KL beyond the layer control, derive a residence-time trajectory allocator and test natural N8 .60 and .50 accuracy against X and the strongest rivals. Otherwise retain step 240 under its frozen rule and drop the reversal as an allocation method."}
blockers: []
```