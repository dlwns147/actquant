# Research review 1228-2145

## Recommendation

**Price each cut in the cap's own unit: bytes freed now plus the KV bytes the text will no longer need because it ends sooner. Keep X's price as the harm term. Test this first on the fork files already on disk (0 GPU-h), while step 224 finishes.**

**Why this is the next step.**
- **The maths gain is ending sooner, and it goes beyond the original.** The uncompressed model leaves 55.0 % of 160 maths items unfinished at 16,384 tokens; with 4-bit weights alone it is 66.9 % (log 12-24 11:16 and 12:55, r210). So no fidelity score (KL, NLL, state error) can call cut W a gain; c167/facts.md line 26 and the 21:05 check (first-order sign −.0002 [−.0007, .0003]) already say so.
- **The user has closed the other route.** At 21:44 they rejected any score that uses the right rate, also on calibration items.
- **Length is the one signed quantity left that is neither.** Whether a text stopped and how long it ran need no grading, and under a fixed cap a token is bytes. This also matches the user's 07:54 word that forgetting is acceptable if it is not heuristic and follows from the goal.
- **The harm side already works without labels.** X's price ranks the slow heads correctly: W .012 against V .366 at 2 bit (step 223, r3280: W maths +52.0 / puzzles +3.5; V 0.0 / −41.5).
- **It was on file and set aside for a reason that has since changed.** Prior k64 (17:48, GO / GO) found no published "needed-length forecast per cut under a cap". It was dropped because a cut can also make ended answers wrong; step 223 has since shown the price catches those heads.

**The form.**
- Effective bytes of an action = bytes it frees + (KV bytes a token) × (fall in expected remaining tokens).
- The fall in tokens comes from paired unlabeled forks, by head band (half life × price, as in steps 219 and 223).
- Order by price per effective byte, in one queue with the KV.
- Trigger when the projected need at the expected end exceeds the cap, not when memory is full now. Early cutting of W then follows without a threshold, and heads that lengthen the text are never preferred.

**Cheapest decisive test (0 GPU-h).** Every fork file holds `stopped` and the generated length (read215.py line 14). Freeze the rule, then read the change in restricted-mean tokens for every cut set on file: A, B, C, D at 2 and 3 bit, W, V, step 225's two arms, and the benchmark forks fS, fK, fL, fU, fH, fT, fW, fY.

Pass requires all three:
- W shortens texts with its interval off zero, and V and C at 3 bit do not.
- Price per effective byte gives the sign of the measured accuracy change in at least 8 of 9 calibration sets, and beats price alone and half life alone.
- D at 2 bit on puzzles (−32.0, only 58.8 % right among ended) is not ranked as a gain. This is the case most likely to break it.

**Against continuing unchanged.** Step 224 is a valid test of the cause and should finish. But its set W was chosen by calibration accuracy, so a PAYS verdict is still not a method by the user's 21:44 rule. Round 6's own opening note (c167/mine.md) expects the fidelity route to fail and falls back to "unsigned, timing only, small gain".

**Strongest unmeasured alternative: the state is not needed for this gain.** A zero-byte termination control (the close-token logit penalty of 2606.00206, cited from the last review and not re-opened here) could give every arm the same maths gain. On file only the presence penalty was tried, and it moved little: right 21.2 → 23.8 (r210). One fork pair on step 223's calibration prefixes, nothing lowered plus the penalty, costs about 1.5 GPU-h. If it matches W's +52, the length term belongs to the sampler and the contribution must be judged with termination equalised.

## Progress

**Six hours (15:45 to 21:45).**
- **The fork harness is the main advance.** Eleven frozen steps (213 to 223) ran in five hours at 30 to 50 point effect sizes, against the ±5 point noise of main-table cells.
- **Time held is real for the state.** Loss per token is 1.45 [1.27, 1.74] times higher 10K tokens after a cut than 2K after; KV is flat (step 213, r3168).
- **A state cut is signed by task.** Maths +37.0, puzzles −49.0 (step 215, r3179).
- **Two label-free head properties sort the effect.** The fast half goes to 2 bit free (step 219); slow cheap heads carry the maths gain; slow dear heads carry the puzzle harm already at 3 bit (steps 221 to 223).
- **Retention is not the carrier of the puzzle harm.** Steps 220 and 222 returned NOT, which refuted round 4's agreed form.
- **The main table gained two user baselines.** At .70 and .80 X has no shown lead except N16 .70 (+6.2 [1.0, 11.5]). PM-KVQ on a mean-5-bit GGA+PW state ties X at .60 N4 (75.2 each).

**The last chosen direction** (close hazard on real schedules, step 213b).
- Established: the hazard reading failed its frozen rule (T had the wrong sign) because closes are too rare 5,000 tokens early.
- Established later, post hoc: at the true close, V / X is .91 [.84, .96] where likelihood differs by 1e-5 nats (step 216).
- Left open: whether any reading on given text can carry the sign. The 21:05 check says no.
- Never tested: D2's free ceiling check was done in part; the shared pool stays with the user.

**Three days and root cause.** The table's largest effect is whether maths texts end, which the original itself fails. The stated contribution is a fidelity price. The two are orthogonal, so every candidate judged by accuracy today (O, V, T, B) was read through an effect the price cannot see. What is known did not reach the choice: the 12-24 record already held "forgetting helps beyond the original" (step 42 KZ +17.8 closed; added forgetting worth about 30 points to PM-KVQ at N16 .50).

## Work bought on an answer partly on file

- **Rounds 3 to 5 (c164 to c166) agreed on retention and fidelity forms that the 12-24 record argues against.** Steps 220 and 222 (about 5 GPU-h by requested length) refuted them. I count about 34 GPU-h requested for steps 215 to 223, most of it well spent.
- **Why it could happen.** RESEARCH.md keeps the 12-24 findings in one line of "Results that hold". The "beyond the original" fact enters the consult facts only in round 6. I could not see the long lines of the c163 to c165 facts files, so they may mention it.
- **The one change.** Each joint round's facts.md opens with the reference rows: original and W4-only, unfinished and right, r210.
- **The W4 reference row, owed since 12:0x, is largely answered by r210** (one seed, 160 maths). Tell the user so rather than wait.

## Uncertainties

- I did not open the fork result files, so whether D at 2 bit shortens puzzles is unknown.
- The log ends at 21:44, with step 224 and step 225 not yet read.
- Band-level length estimates may be too coarse for 768 heads (the lead's power note, 17:31).
- GPU-hours are requested run lengths, not measured.
- I ran no code and wrote nothing.

```review
direction: {next: "Give round 6 one concrete label-free candidate: price per EFFECTIVE byte, where effective bytes = bytes freed + KV bytes a token x fall in expected remaining tokens (from unlabeled paired forks by half-life x price band), trigger = projected need at the expected end exceeds the cap; test it first on the fork files on disk; let step 224 finish as a cause test; tell the user r210 already answers most of the W4 reference row", why: "The maths gain is texts ending sooner and goes beyond the original (uncompressed 55.0 % unfinished at 16K, W4 66.9 %), so no fidelity score can sign it; the user rejected right-rate scores at 21:44; length is the one signed quantity that needs no labels and is the cap's own unit; X's price already separates harm (W .012 vs V .366); prior k64 found no published length forecast per cut under a cap", evidence: "log.md 12-24 11:16, 12:55 r210; step 215 r3179 maths +37.0 / puzzles -49.0; step 219 r3252; step 221 r3274; step 222 r3278; step 223 r3280 W +52.0 / +3.5, V 0.0 / -41.5; log 21:05 first-order sign -.0002 [-.0007, .0003]; c167/facts.md lines 25-26; goal_sources.md 21:44; prior k64 17:48; read215.py line 14 (stopped, length in every fork file)", test: "0 GPU-h, frozen before reading: change in restricted-mean tokens for every fork cut set on file; pass = W shortens (interval off 0) while V and C at 3 bit do not, price per effective byte gives the accuracy sign in >= 8 of 9 calibration sets and beats price alone and half life alone, and D at 2 bit on puzzles is not ranked a gain", cost: "0 GPU-h for the reading; about 1.5 GPU-h for one zero-byte termination control fork pair; about 3 GPU-h for N8 .50 two seeds if it passes", decide: "if the reading passes then build the effective-byte queue with the projected-need trigger and run N8 .50 against X, with XW and a termination-penalty arm beside it; otherwise (D at 2 bit ranked a gain, or no better than price alone) state the method as unsigned, report XW only as a cause, and ask the user whether termination is to be equalised across arms"}
blockers: []
```
