# Make the timing of state compression the next contribution test

**Finish step 224, then isolate the benefit of lowering selected state heads early from the benefit of spending the released memory on KV.** This is the most promising route to a method of the project's own in the next six hours.

The important discovery today is that a state compression decision can improve generation even when memory is still available. X cannot represent that possibility. Its price is nonnegative, and its search waits until memory fills. Changing that decision could be a substantive contribution to dynamic mixed precision.

The evidence is unusually strong for an opportunity, but still insufficient for a method. The user specifically rejected using accuracy to construct the score at 21:44. Keep that distinction throughout the next investigation.

## What changed in six hours

The biggest advance came from letting the model generate freely after a controlled intervention. This changed the understanding of the problem considerably.

| Intervention | Maths change | Puzzle change | Evidence |
|---|---:|---:|---|
| All state heads lowered to X's final widths | +37.0 | −49.0 | Step 215, 17:19 |
| Fastest half of heads to 2 bits | −1.5 | +3.5 | Step 219, r3252 onward |
| Third quarter by retention time to 3 bits | −3.0 | −39.0 | Step 221, r3274 |
| Slowest quarter to 2 bits | +47.0 | −32.0 | Step 219 |
| 162 slow heads X considers cheap, to 2 bits (W) | **+52.0** | **+3.5** | Step 223, r3280–r3283 |
| 175 slow heads X considers expensive, to 3 bits | 0.0 | **−41.5** | Step 223 |

Changes are percentage points against the corresponding unlowered reference. Step 215 used benchmark prefixes at 6,144 tokens. The remaining rows used calibration prefixes at 2,048 tokens. These are unconstrained forks, so their magnitudes cannot be projected directly onto the main benchmark.

Three findings matter.

1. **The existing price contains useful information.** It separates two groups of slow heads with dramatically different consequences. Retention time alone failed that distinction.
2. **The existing search uses that information incompletely.** W typically reaches 2 bits at 92–100% of the length limit. Much of its potential effect consequently arrives after generation has already ended or nearly exhausted the budget.
3. **Finishing earlier is insufficient as an objective.** In step 215, only 15.8% of ended puzzle answers were correct after the full state cut. In step 223, W's ended puzzle answers were 78% correct against 100% for the reference. A method can improve completion while damaging reasoning.

The independent benchmark intervention supports the W finding, though with a warning. W alone gained 44.5 maths points [36.0, 53.0] and lost 8.5 puzzle points [−17.0, 0.0] in step 220, r3264–r3267. The direction of the maths effect replicated across items and fork positions. Puzzle safety remains open.

### The main benchmark established where a better method is needed

The new fixed-state GGA+PW with progressive KV comparisons are particularly valuable.

| Setting | X | Best measured fixed GGA+PW with PM-KVQ | Difference |
|---|---:|---:|---:|
| N4 .50 | 64.2 | 47.8 | +16.5 |
| N8 .50 | 58.2 | 45.5 | +12.8 |
| N4 .60 | 75.2 | 75.2 | 0.0 |
| N8 .60 | 66.5 | 62.0 | +4.5 [−1.2, 10.2] |

Source: `experiments/E-0194/log.md`, 20:59, steps 214, r3185, r3191, r3202, r3208. Differences use unrounded measurements.

At .70, X showed a lead over PM-KVQ on 8-bit state at N16, +6.2 [1.0, 11.5]. At .80 it showed no lead at any length. The stronger .60 fixed-state rival is especially important because it removes much of the advantage available from simply utilizing memory better.

**N8 .50 is the right discovery cell. N4 and N8 .60 are the consequential confirmation cells.** A method that improves those comparisons would answer the user's 15:50 concern much more convincingly than extending the .50 baseline table.

These remain development results under a memory ledger. The charter's equal measured peak-memory requirement, fresh evaluation and model transfer remain outstanding.

## What the previous review's direction established

The researcher followed the combined recommendation from the 15:45 review and moved beyond it appropriately.

- **The initial closing-probability test failed.** Step 213b, r3161–r3167, obtained V/X .91, T/X 1.18 and O/X .97. T had the wrong sign. The selected traces contained only .03 expected closes per text. Selecting traces known to remain open through the measurement interval removed much of the information needed for this question.
- **The corrected replay recovered a real signal.** Step 216, r3220–r3225, used whole original traces. V/X closing probability was .91 [.84, .96] while the average likelihood difference was effectively zero. O still had the wrong sign and T was indistinguishable. B's forecast was +1, measured −2.5 [−9.0, 4.0] at N4 .50, r3146–r3147.
- **Exposure time matters.** Step 213, r3168, found 1.45 times [1.27, 1.74] as much late state loss after a long exposure as after a short exposure. KV's corresponding ratio was 1.04 [.93, 1.17]. This is evidence that the duration of a state cut belongs in the model.
- **The larger-cap check localized the opportunity.** At N8, inside the .50 deadline, moving to .80 improved puzzles by 8.3 [3.7, 12.8] and changed maths by −2.7 [−9.3, 3.8]. N16 did not reproduce the split (`log.md`, 18:49–19:36).

The last review's closing hypothesis therefore survives as a diagnosis of some failures. The new free-generation evidence rules out its use as the sole criterion. The researcher made the right move by progressing from replay to interventions.

## Why the project has been slower than the ideas warrant

The weakest link is converting a discovered mechanism into a decision that can be made before seeing accuracy.

The preceding three days show a recurring pattern.

- On December 25–26, steps 91 and 97 established that changes in the state write law affect both solving and finishing. Step 97 showed that the heads implicated in finishing also affected broken answers.
- On December 26, step 121 and consultation c117 raised the problem of full-size codec perturbations behaving differently from infinitesimal sensitivities.
- On December 27, step 148 established that postponing state compression gained 4.0 [1.0, 7.0] at N8 under the earlier codec and write law. Changing KV history alone gave +0.5 [−2.8, 3.8].
- Today, steps 215–223 showed why a universal preference for postponing state compression is inadequate. Some heads benefit from early exposure to their compressed dynamics, while others suffer severe damage.

These records suggest a stronger research question than estimating a more accurate average damage per bit.

**When should a recurrent state change precision voluntarily, before memory pressure requires it?**

There is also an important mathematical limit. For an unlabelled continuation distribution, changing the unknown definition of correctness can reverse the sign of every accuracy difference while leaving the observed distributions unchanged. A label-free score needs an explicit assumption linking a measurable property of generation to useful reasoning. Round 6 correctly recognizes this (`process/consults/c167/`, especially the Codex and Fable answers).

The round-5 replacement using covariance with correctness violated an existing user requirement. G-89 already states that accuracy cannot define, calibrate or train the cost (`process/goal_sources.md:124`). The new objection at 21:44 reaffirmed it. The proposal was abandoned before implementation, so there was no GPU loss. The procedural fix is to put the allowed inputs of the score in every blind idea prompt before authors derive their proposals. Round 6 has already done this.

## The decisive experiment

Step 224 is a useful opportunity test. Its implementation also reveals exactly what additional comparison is needed.

`experiments/E-0194/code/mk224.py` lowers W from the first generated token and returns 1.87 MB to the allocator. The 21:08 record says this postpones KV cuts by 190–300 tokens. Consequently, XW changes both recurrent dynamics and KV precision history.

Add **one control**, keeping the original X schedule except for W.

| Arm | W timing | Other state and KV decisions |
|---|---|---|
| X, existing | When selected by X | X |
| Early W, reserved bytes | First generated token | Replay X's original schedule exactly |
| XW, running | First generated token | Reallocate released bytes through X |

For the middle arm, remove W's subsequent state transitions from the original schedule, retain every other transition and preserve X's original deadline. Verify the resulting memory trace before launch. Unused bytes are intentional in this diagnostic.

The two paired differences then have clear interpretations.

- Early W minus X measures the effect of early state compression with everything else held fixed.
- XW minus early W measures what is gained by reallocating those bytes, conditional on early compression.

Run N8 .50, the same 200 items and two seeds, natural answers. Retain step 224's frozen primary decision and report paired task differences, unfinished answers and ended-wrong answers separately. Approximately **1.6 GPU-hours** for the additional arm, using the resource estimates of r3285–r3286.

My forecast is that early W alone accounts for most of any maths improvement, with a meaningful risk of puzzle damage. The prior KV-history result and the modest 190–300-token postponement motivate that forecast, though the earlier codec differs.

**What each result changes**

- If early W alone gains at least three points overall with a positive paired lower bound and puzzle loss within five points, pursue a label-free criterion for beneficial early state transitions. Confirm at .60.
- If only XW gains, concentrate on the allocation opportunity created by releasing cheap state bytes. There is little reason to pursue a signed theory of improved reasoning from that result.
- If early W helps maths and materially harms puzzles, investigate selective protection of vulnerable state heads. Do not optimize for shorter texts.
- If neither gains, abandon the early-W method claim. The large unconstrained fork effects have failed to transfer to the deployment decision.

The first comparison is particularly important because the user's stated concern is that existing gains arise from poor memory utilization by rivals. It directly tests whether there is a separate contribution.

## How to search for the label-free rule in parallel

Of the round-6 proposals, I would give the first cheap test to **excess dependence on a continuation's own history**, proposed independently in `process/consults/c167/codex/answer.md`.

The assumption is that useful deductions tend to persist across independent continuations of the same problem, while some unnecessary repetition is specific to the particular continuation. A compression intervention that reduces the latter while preserving shared predictive information could be beneficial.

This is speculative, but it has an important advantage over the current signed-gradient proposal. Its reference differs from the model's own sampled next-token distribution, so its expected first-order effect need not vanish.

Use the existing paired, ungraded calibration continuations. Freeze the statistic and its normalization before inspecting its relation to the group results. Test the group interventions first, using the actual codec at full perturbation size. Require the following predictions without fitting:

- W at 2 bits has positive value on maths.
- The expensive slow heads and third quarter at 3 bits have negative value on puzzles.
- The slowest quarter at 2 bits changes sign across tasks.
- The two fastest quarters have comparatively little effect.

The existing groups provide a retrospective rejection test only. A successful score still owes a prospective prediction on previously unmeasured head subsets, followed by a per-head allocation test. Do not tune a threshold or choose a head count from the observed accuracy differences.

The external evidence supports investigating this mechanism, with limited confidence. [Quantization Inflates Reasoning](https://arxiv.org/abs/2606.25519) reports longer reasoning accompanied by more intermediate steps and semantic repetition across several domains. It also finds inconsistent accuracy-length trade-offs from prompting and sampling. Its interventions concern low-bit model quantization, so it does not establish the proposed mechanism for recurrent-state precision.

The most likely failure is that legitimate deductions also depend on their particular reasoning history. If the cheap group test fails, end this line before building a per-head implementation.

### Strongest alternative

The strongest alternative is protecting the expensive third-quarter heads against the damage of repeated 3-bit writes.

Step 225 is already buying the first observation. It compares the 98 implicated heads at 3 and 4 bits, with the remainder at 8 bits (`code/mk225.py`, r3297–r3300 and replacements r3309–r3310). If 3 bits reproduce the puzzle collapse and 4 bits remove it, the next discriminating observation is the same 3-bit intervention with the measured retention error compensated, keeping the quantization width fixed.

This matters because partner p110 corrected the earlier retention estimate. The third quarter's median lost old content is .14% per write, its 90th percentile .49%, and its maximum 1.3%. The earlier .07% figure belonged to a different group. A few damaging heads could still explain the result (`log.md`, 21:10).

If restoring retention repairs puzzles, derive the correction from the deployed write law. If it does not, investigate accumulated fresh error and its readout. A hand-selected 4-bit floor alone would remain an empirical workaround.

I rank this second because the severe puzzle collapse occurs under simultaneous unconstrained cuts. The main X schedules have much less exposure, and the observed N8 puzzle opportunity inside the common deadline is about eight points. Early W addresses the considerably larger unresolved maths deficit.

## Making the next six hours faster

The project is generating good ideas. The blind rounds and partner readings produced several decisive corrections this window. The most useful process change is to prepare the distinguishing control when the opportunity experiment is specified.

- The 15:50 decision already recognized that V's initial queue required a separate arm. Apply the same reasoning to XW's released bytes now. The intervention and its control can run concurrently.
- Retain the calibration design from step 219. The earlier close replay selected against observing the event it needed, and step 213b used R-generated traces for a likelihood comparison that could not establish distance to the original. Record generating model, selection condition and expected event count before launching future replay studies.
- Make successful specification generation a dependency of job submission. Steps r3301–r3304 were submitted after `mk224b.py` stopped at a count check. `jobs.jsonl` records only **0.014 GPU-hours** lost, and r3305–r3308 replaced them promptly. The fix is a single checked build-and-submit sequence.

The apparent duplicate hP1 and hQ1 launches were accounted for. `jobs.jsonl` marks r3297 and r3299 cancelled before GPU execution. The six moved N16 baseline jobs were also cancelled while pending. I found no consequential duplicate completed accuracy purchase or evidence sufficient to charge material idle GPU-hours in this window.

The newest resource instruction permits all eight gs14 cards and continued full Slurm use (`process/goal_sources.md`, 21:18). Keep the N16 baseline work at its requested lower priority. The remaining time is sufficient to run the timing control, screen an unlabelled hypothesis and condition the next diagnosis on step 225.

At the latest record available to this review, 21:44, steps 224 and 225 had no recorded verdict. Neither running step is invalid for its stated diagnostic purpose. The unresolved issue is what can legitimately be inferred from a successful result.

```review
direction: {next: "Finish step 224 and add one N8 .50 arm that lowers W immediately while replaying X's original KV and other state transitions, reserving the released bytes. Screen the round-6 unlabelled history-dependence hypothesis on existing calibration forks in parallel.", why: "A beneficial state cut before memory fills would be a distinctive dynamic mixed-precision contribution. XW currently changes both state timing and KV timing, and accuracy cannot be used to construct the score.", evidence: "E-0194/log.md steps 220 and 223, r3264-r3267 and r3280-r3283: W maths +44.5 and +52.0, puzzles -8.5 and +3.5. Step 214 r3191: X ties fixed GGA+PW @5 plus PM-KVQ at 75.2 at N4 .60. Step 224 at 21:08 releases 1.87 MB and delays KV cuts 190-300 tokens. goal_sources.md G-89 and 21:44.", test: "Compare X, early W with X's unchanged remaining schedule, and running XW on identical N8 .50 items, seeds and deadline. Read paired total and task accuracy, unfinished and ended-wrong answers. Require a label-free score to predict the W, expensive slow-head and retention-quarter contrasts without fitting before building it.", cost: "About 1.6 additional GPU-hours for the two-seed timing control. Existing calibration continuations support the initial unlabelled screen, with additional replay cost dependent on available logits.", decide: "If isolated early W gains at least 3 points with a positive paired lower bound and puzzle loss at most 5, pursue a prospective label-free early-cut rule and confirm at .60; if only reallocation gains, pursue allocation timing; if puzzle damage dominates or neither gains, use step 225 to distinguish retention loss from accumulated fresh error and retire the early-W method claim."}
blockers: []
```