# Research review 1229-0945

## Recommendation

**Before building a price by position (steps 252, 253), test whether the early 2-bit cut is added forgetting delivered through the codec.** Run the 162 slow heads at X's own widths with the 2-bit code's loss of old content (4.7 % a write) put into the write law, and read whether maths thinking closes as it does under XW. Let steps 251, 252 and 253 finish; none is invalid.

Every gain since step 224 (XW, XR, XC, step 250's 88.0 / 83.0) comes from maths texts closing early. The record already holds a one-parameter account of when that happens, and nobody has tested it:

| Arm on file | 2-bit code loss a write | Heads affected | Maths texts that close |
|---|---|---|---|
| X, N8 .50 | none early | – | 49.5 % |
| Z (315 fast heads at 2 bit from the start) | 4.7 % | fast heads only | no shortening (N8 .50 34.1 against X 39.6 right) |
| XF3 / XF4 (162 slow heads at 3 / 4 bit) | .14 % at 3 bit | slow heads | no maths gain (57.7 / 59.3 right at .60) |
| XW (162 slow heads at 2 bit) | 4.7 % | slow heads | 96.7 % |
| XC (573 heads, 161 of the slow ones) | 4.7 % | slow + fast | 93.4 % |

A loss with a half life of about 14 writes changes little in a head that already forgets within 32 tokens, and changes everything in a head that does not. That fits all five rows without a free parameter. It would also explain the "jump between 3 and 2 bit" (a 34-fold jump in loss rate, log 07:22). I think it would explain the other two findings of the window as well, though that is my reading and unmeasured:

- **Broken JSON (step 250).** The first answer tokens written at 2 bit are erased before the rise, so a later 6 bit cannot bring them back.
- **16K puzzles that never close (step 246 at N16).** The lead's own reading at 08:05 was "results of earlier steps are not kept".

The lead named this risk at 07:22 ("the gain may be forgetting under another name"), and all five models in c175 named forgetting as the likely reason. No arm separates the two. The closest fact on file is plan.md line 43: Z's 2-bit heads "still lose 4.7 % of old content a write (the 2-bit codec itself)".

**Why it matters now.** Three things turn on it.

1. **The comparison.** The user ruled on 12-28 08:19 that no arm carries added forgetting, and RESEARCH.md records that forgetting is worth about 30 points to PM-KVQ at N16 .50 (M 83.8 against N 52.5). If XW is forgetting, the XR rows against N are the unequal treatment that page already warns of.
   - R with added forgetting scored 86.2 / 89.8 at N8 .50 / .60 on 12-28; XR now scores 87.5 / 90.0. R used other widths (A2), so this is suggestive only.
   - The fair rival on file would then be M: 79.0 at N8 .50, and 83.8 at N16 .50 against XR 79.8.
2. **The method.** Width gives only two doses, .14 % and 4.7 %. Retention is continuous, set per head, and need not wait for a multiple of 128 if the law can change at any token (I did not check the engine). A middle dose might shorten maths without losing the 16K puzzles, which is the cell where the prompt-choice rival wins by 9.0.
3. **The user's own frame.** On 12-28 07:54 and 07:58 the user allowed forgetting if it is derived from the problem and not set by hand. "Below 3 bit the code itself forgets, so width and retention are one decision, priced by each head's own half life" is such a derivation. Plan.md line 42 proposed that idea and step 186 dropped it on a KL test, before anyone knew that the effect that pays is length.

**The test.**

- **No GPU first.** From the tables on file, compute each head's native half life against the code's 14 writes. Check that this one number separates the 162 from Z's 315 and orders XC's 573. Compare maths closing position of R (A2F + U8a) with XW on shared items.
- **Then one GPU arm, thinking half only.** N8 .50, two seeds, about 1.6 GPU-h. X's widths, with the 162 heads' law carrying −4.7 % a write from token 0; U8a already does this at 8 bit. Add two doses (about 1 % and 2 %) if cards are free, about 3 GPU-h more.
- **Not the converse arm.** Compensating the 2-bit loss collapsed texts in E-0191 step 17c.

**What each outcome changes.**

- **Maths close ≥ 85 %** (XW 96.7, X 49.5): the cause is retention.
  - Tell the user before any further XR / XC row; this is the "which setting next" answer owed.
  - Reframe step 253's price as a price of retention by position.
  - Run the dose arm at N16 .50 puzzles.
  - Owe arm M-style rivals with the same law.
- **Maths close ≤ 65 %**: 2-bit noise itself shortens. The reversible-width claim stands apart from forgetting, and the current course (252, 253, 251) is right as it is.
- **Between**: both contribute; the dose curve says how much.

**Against continuing unchanged.** Step 253 measures paired KL of a 2-bit stretch by position on given text. It can show that the answer's first tokens are dear. It cannot say why 2 bit shortens thinking: haz244, step 244b and c167 found that nothing taken on given text forecasts length. So the course would end with a price for the rise and still a hand rule for the cut.

**Strongest alternative nobody has measured.** A prompt-blind rule that matches the prompt-choice rival (2 bit for maths, 3 bit for puzzles; 91.8 / 88.2 at N8). The dose arm is its cheapest observation: if a middle loss rate closes maths and keeps puzzles, one setting serves both kinds.

## Progress

**Six hours (03:57 to 09:45).** About 80 runs were started. Nearly every step had a frozen rule and a written forecast.

- **The last review's test finished in 35 minutes.** Step 242 (r3430 to r3433) showed the width reversal is real on non-repeated writes. It reaches 0 to 2.9 % of the heads X holds at 4 bit, and 92 % of it is the published scale feedback (2610.15139). It was stopped as an allocator by its own rule.
- **Prices fitted from replays are dead.** Step 240b (r3434 to r3441): +18 % at 6 MB, −16 % at the .50 end. Step 243 (r3442 to r3449): +6.1 % [4.8, 7.6] on real queues, and +4.1 % with tokens left. X keeps its gradient price.
- **The ceiling of "what to lower" was measured (05:29).** KV makes 71 to 95 % of X's forecast damage. At .50 every miss is a text that fills the memory; at .60 and above none is. Choice of units can win about 10 points at .50 and nothing above.
- **A new finding: a state width can be taken back.**
  - Step 245: raising the 162 heads 2 → 6 bit for the answer gives +17.9 [10.9, 25.0] on puzzles.
  - Step 246: paid inside the cap, XR reaches 90.0 / 87.5 at N8 .60 / .50, against X 66.5 / 58.2.
  - Step 247: one fixed width (3 or 4 bit) is beaten by 13 to 18 points.
  - Step 250: no answer token at 2 bit cuts unparsable JSON from 22.5 % to 1.8 %.
- **What that finding does not yet beat.**
  - The post hoc choice by kind of prompt: no lead at N8, and −9.0 [−13.0, −5.2] at N16 .50.
  - Its own label-free form: 83.0 at N8 .50, missing the frozen bar of 83.5.
  - Step 250's moment needs to know `</think>` up to 127 tokens ahead.

**Three days.** The project moved from hand orders to X on 12-27. On 12-28 it removed added forgetting on the user's word, and X fell from R's 86 to 58 at N8 .50. It then spent 12-28 and the first half of 12-29 on prices of state error (correction formula, six score forms, two fits, the reversal). On 12-29 05:29 it found that prices cannot matter much, because the misses are texts that do not end. Since step 224 the gains have come back by a route that looks like the forgetting that was removed.

**Root cause.** The weakest link is "what is known not reaching the choice". Text length was known to be the lever since 12-28 (step 142; the M rows; E-0187 r51, +1,422 tokens). So was the 2-bit code's 4.7 % loss (plan.md line 43). The search stayed on error prices for a day, and the retention account of XW is still a "risk to name", not a test.

**One change that would end it.** When an arm gains or loses more than 10 points, name every known side effect of its codec from plan.md (loss of old content, dither, correction) and give the control arm that isolates each. Do this before the next arm is built on it.

## Records and time

- **GPU time lost is small.** r3482 and r3483 failed at the start (a head cannot re-enter the 8-bit store). r3450 to r3457 were withdrawn before starting, on p118's size argument, which saved 2.3 GPU-h. r3426 and r3427 were withdrawn while queued.
- **Step 240's fit started twice from a void start** (04:24). The same start may have made step 236's H, which cost about 14 GPU-h; the log marks it "to check". The fitted line is dead either way, so the check is not worth buying.
- **CPU replays decoded 2-bit rows without their dither phase** (03:59). It was caught and withdrawn before use.
- **Step 247 was launched in the same command as a check that refused it** (06:30). Held by hand afterwards; no harm. The fix is already named in the log: the check ends before the launch.
- **Step 248's first forecasts rested on a wrong premise.** "X ends the 162 heads at 2 bit anyway" is true at N16 .50 only. end248.py caught it before the run.
- **Disk quota.** 49 GB were left on /data-store1 at 09:40 and runs were refused for about five minutes.

## Uncertainties

- I did not open the write-law code. I take from plan.md that a per-head loss can be set at X's widths, and I do not know whether it can change at a token that is not a multiple of 128.
- The 4.7 % and .14 % figures are the log's; I did not recompute them.
- The fit of the five arms to the retention account is my reading of numbers on file, not a measurement. Z and XW differ in more than which heads are at 2 bit.
- R and XR use different widths, so their near-equal scores are suggestive only.
- I made no literature search this round. The neighbours I rely on (2611.40077: faster decay shortens traces; 2612.29580: slow heads decide endless texts) are cited from the project's k73 to k76 records and were not opened by me. If the test passes, a prior check on "codec-induced forgetting priced with width" is owed before any claim.
- I ran no code and wrote nothing.

```review
direction: {next: "Test whether the early 2-bit cut is forgetting through the codec: the 162 slow heads at X's own widths with the 2-bit code's loss of old content (4.7 % a write) in the write law from token 0, thinking half; first the no-GPU check that native half life against the code's 14 writes separates the arms on file. Steps 251, 252, 253 finish as sent.", why: "Every gain since step 224 is maths thinking that closes; the arms on file fit one account (slow heads + 4.7 % loss shorten; fast heads at 2 bit and slow heads at 3 bit do not); if true, XR against N is the unequal treatment the user ruled out on 12-28 08:19, the fair rival is M, and retention is a continuous knob that width is not, which is what N16 puzzles and the prompt-choice rival need.", evidence: "log 07:22 (risk named, untested), c175 (all five name forgetting), plan.md line 43 (2-bit code loses 4.7 % a write; Z's 315 fast heads), chk248 (Z does not shorten: N8 .50 34.1 vs X 39.6), step 247 r3467-r3476 (3 / 4 bit: 77.2 / 76.2 vs XR 90.0), step 248 r3484-r3485 (maths close XC 93.4, XW 96.7, X 49.5), RESEARCH.md (R with added forgetting 86.2 / 89.8 vs XR 87.5 / 90.0 at N8; M 83.8 vs XR 79.8 at N16 .50; M 79.0 at N8 .50), step 250 r3496-r3499 (unparsable 22.5 -> 1.8 %), step 246 N16 r3471-r3472 (45 of 200 puzzles never close)", test: "N8 .50, two seeds, thinking half: X's widths with the 162 heads' law at -4.7 % a write, share of maths texts that close against XW 96.7 and X 49.5; doses of about 1 % and 2 % beside it if cards are free", cost: "no GPU for the half-life check; about 1.6 GPU-h for the arm, about 3 more for two doses", decide: "if maths close >= 85 % then the cause is retention: tell the user before further XR / XC rows, owe rivals with the same law (arm M), price retention by head and phase, and run the dose arm at N16 .50 puzzles; if <= 65 % then 2-bit noise itself shortens and the current course (steps 251 to 253, rise by a position price) goes on unchanged; between: read the dose curve"}
blockers: []
```
