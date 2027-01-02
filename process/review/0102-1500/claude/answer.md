# Research review 0102-1500 (blind reviewer: claude)

## Recommendation

**Stop looking for +3 points inside contributions 1 and 2 on Qwen at .50. Give the user the measured cause in one table, and spend the next GPU hours on the same ceiling test on Falcon-H1R-7B.** Falcon is the one place on file where a state code loses content, and generality is the user's own order (12-31 02:27).

Nothing is running, so there is no blocker. Round i53 (log 14:15) reached the right conclusion; what is missing is a terminal step, so the project keeps reopening the same question.

### The cause, with its numbers

Lowering on demand puts units at low width only shortly before the wall, so the damage has no time to reach answers. What remains lost is length, and length is set by bytes at the floor.

| Room for any score, order or state code | Number | Source |
|---|---|---|
| State left at 8 bit, same KV cuts and wall | −2.50 [−5.50, 0.50] maths + puzzles; −0.48 [−3.37, 2.16] KOR; −0.25 counter lines | step 432, r5446 |
| KV never cut, by the wall | −1.25 [−5.00, 2.50] | p217 correction, log 14:56 |
| W4 alone inside the method's wall | +1.78 [−1.17, 4.72] over three tasks | step 422, r5275 |
| Perfect choice among four cut orders | +0.75 [0.12, 1.50] | step 427 |
| At .60, W4 alone minus method | −1.3 [−4.3, 1.6] | step 422 |

Two pieces of arithmetic bound the rest:

- **Every state-side idea is bounded by bytes.** The whole state at its floor is 768 × 7,488 B = 5.75 MB, which is 1,248 tokens of 2-bit KV (facts52 item 4). Step 424 priced 308 tokens at 1.84 to 2.22 points, nearly all at 4K and none on 16K puzzles. Even a state that cost nothing could not earn much beyond 4K.
- **The state's share shrinks as tokens grow.** At 16K the 2-bit KV is about 75 MB against 6 to 15 MB of state. This is why goal part (b) fails at N16 (RESEARCH.md Now).

So the user's question of 02:05 ("안되는 근본적인 원인이 뭔데?") has a measured answer. It is owed as one message, not as another permission question.

### The test: the Qwen ceiling, repeated on Falcon-H1R-7B

The Falcon evidence points both ways, which is why the test is worth buying:

- **For room:** on counters with nothing lowered, an exact state gains +3.13 [1.00, 5.66] lines over the 8-bit code (step 402, r5239). Published stochastic rounding still leaves +3.12 [0.76, 5.58] to uncompressed (step 403, r5240).
- **Against room:** on puzzles the method scored 78.9 / 78.4 (step 375, r4985) against an uncompressed mean of 74.5 (r4377). These are different samples, not a matched pair.

Sequence:

1. **Files first (CPU job, not the login node).** Uncompressed texts of r4377 stopped at the method's wall, minus the method's saved texts of step 375. This is a screen only; 109 puzzles give an interval of about ±5.
2. **Matched run at .50, same prefix, slots and draws, on puzzles, KOR logic and counters.** Arms: the method; the method with its state left at 8 bit (step 432's arm); exact state and uncut KV stopped at the method's wall. The exact engine exists (step 402 engine test, r5234).
3. **Cost:** my estimate is 12 to 20 GPU-h of the roughly 84 left. I did not find Falcon's answer speed on file, so smoke it first.

What each outcome changes:

- **Room under 3 on puzzles and KOR:** the result holds on two recurrent families. Contributions 1 and 2 are closed with evidence, and the claim becomes: joint on-demand lowering matches the uncompressed model up to the wall, the state's bytes are worth reach, and closeness scores do not order answers. The remaining hours go to equal measured peak on Falcon, which D1 requires and only Qwen has.
- **Room of 3 or more from the state:** contribution 2 has a home inside the user's setting, on the Mamba-2 state, with stochastic rounding as the published rival and a measured ceiling to aim at.

### Against the alternatives

- **Continuing idea rounds on Qwen.** Rounds i39 to i53 each ended in "none found" because the room is below the bar. Another round cannot change that.
- **Codex's crossed write-timing test with a transformed-problem agreement score (i53, 34 GPU-h).** This is the strongest idea nobody has measured. It selects among plans whose perfect content choice is worth 0.75, and its other arm (once in 9) is 7.0 points behind over four draws (r5424). No observation is worth buying until a cell with room exists; the Falcon ceiling is that observation.
- **A state code with less overhead (lead, i53).** Bounded by the 1,248-token arithmetic above; about 0.7 to 2 points, at 4K only.

## Progress

**Six hours (09:00 to 15:00).** The direction chosen from review 0102-0900 (D1 + D2) was carried out fully:

- **Step 429 (r5407 to r5424):** with nothing lowered, every-write rounding keeps the exact state's length (×1.014) and accuracy (66.0 against 67.4). Once in 9 loses 4.5 points, and loses again on new seeds under .50 (−6.75).
- **Steps 430 and 431:** slow heads lose 15 to 66 % of each step's net change at 6 to 2 bit. This is a real mechanism.
- **Step 432:** that loss costs no answers. This is the decisive result of the window.
- **Still open:** why once in 9 lengthens texts although its error is smaller (step 430 rule 1), and KV cuts on KOR logic (+2.16 [−0.96, 5.29], by endings; kor433.txt).

**Three days.** The joint queue met D1 (b) at .50 at equal measured peak (+5.53 [1.72, 9.52] over PM-KVQ, step 420), by reach. Every finer lever was then shown to be worth nothing: head price and cut order (396, 404, 406, 427), scores outside closeness (423 to 428), state code repairs (410, 417, 418, 429 to 432).

**Root cause of the stall.** The weakest link is the choice of problem instance, not a shortage of ideas. On these tasks and widths, precision is not what binds, so contributions aimed at precision have nothing to recover. This was on file several times before today: c177 (12-29), step 298 (12-30, "at .50 the rest is reach"), i40 (01-01), step 422 (01-02 02:22).

## Work bought before the answer

- **Steps 429 to 431 (about 33 GPU-h by their run lines) ran before step 432 (about 5 GPU-h).** The order should have been reversed: leaving the state at 8 bit in the real schedule bounds every state-code repair. Round i53's Claude answer says the same.
- **Why it could happen.** Each round asks "what next inside 1 or 2" and judges each lever alone against M = 3, so "none" is never a resting state. The limits of the setting also went to the user as separate permission questions (5, 8, 9, 10, 12), which they read as widening.
- **The one change.** Keep a room table in RESEARCH.md Now: per model, task and cap, the uncompressed model stopped at the method's wall minus the method, from the same prefix. Open no lever round on a cell whose upper end is under the bar.
- **GPU use.** gpu_use.txt shows 17.7 of 79.2 gs14 card-hours as slow. The log attributes this to one Python thread launching kernels (r5001: removing the wait gave ×1.016), so little of it is recoverable, and it does not change the recommendation.

## Uncertainties

- The Qwen ceilings are strict on 8K maths + puzzles and KOR only. Maths alone still allows +3.30 (p217), and the 4K and 16K cells rest on files.
- The Falcon cost is my estimate.
- Falcon's frozen gate narrowly failed (puzzles end 78 %, KOR median 2,456 tokens; r4143), so its KOR cell may rarely reach the cap.
- I made no literature search. The recommendation stays inside what the project has tried, and the project's own prior checks (k6, k112) cover the nearest published work.
- I ran no code and wrote nothing.

```review
direction: {next: "Tell the user the measured cause in one table (room inside the wall is under 3 on Qwen; the whole state at its floor is worth 1,248 tokens of KV), then run the same ceiling on Falcon-H1R-7B at .50: files first, then the method against the method with its state left at 8 bit and against exact state with uncut KV stopped at the method's wall, on puzzles, KOR logic and counters.", why: "On Qwen no score, order or state code has 3 points to recover, so more rounds there cannot succeed. Falcon is the only place on file where a state code loses content, and generality is the user's order of 12-31. Either outcome settles what contributions 1 and 2 can be.", evidence: "E-0194 log.md: step 432 r5446 (-2.50 [-5.50, 0.50]; KOR -0.48 [-3.37, 2.16]; counters -0.25), p217 14:56 (-1.25 [-5.00, 2.50]), step 422 r5275 (+1.78 [-1.17, 4.72]), step 427 (+0.75 [0.12, 1.50]), step 424 r5372 (308 tokens = 1.84 to 2.22 points, at 4K), facts52.md item 4 (7,488 B a head, 589,824 B a KV block), step 402 r5239 (Falcon exact state +3.13 [1.00, 5.66]), step 403 r5240 (+3.12 left to uncompressed), r4985 and r4377 (Falcon puzzles 78.9 / 78.4 against 74.5), ideas/i53", test: "Falcon-H1R-7B, .50, same prefix, slots and draws: exact state with uncut KV stopped at the method's wall minus the method, and state left at 8 bit minus the method; before it, the files-only version from r4377 and step 375's saved texts.", cost: "CPU for the files step; about 12 to 20 GPU-h for the matched run (reviewer's estimate, smoke first) of about 84 left", decide: "if both differences have upper ends under 3 on puzzles and KOR then contributions 1 and 2 are closed on two architectures, the claim is the joint on-demand queue plus the finding that state precision is in surplus, and the remaining hours go to equal measured peak on Falcon; otherwise (3 or more from the state) contribution 2 is worked on the Mamba-2 state against stochastic rounding, with that number as its ceiling."}
blockers: []
```
