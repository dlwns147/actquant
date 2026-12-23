Reading is done (E-0191 plan and log to 21:46, both consults, partner p12, ideas i2, goal records); here is the review.

# Research review 1223-2145

## Recommendation

**Keep steps 15 and 16 running, and add the test nobody has run: change the deployed codec's per-head write law at zero bytes, with W5S as the primary case.** Every causal result today either adds something to the exact state or swaps whole plans; none removes or alters the systematic part inside a deployed plan.

The idea is already on file and was "kept for after step 11" (log 19:15): the outside author's law compensation in the transition coefficients (`ideas/i2/outside/answer.md`). Step 11 was read at 19:59, and the compensation has not been launched.

Run it with two targets, not one:

- **Target = exact law.** Each head's decay and write are pre-divided by the share that survives rounding. This asks how far apart equal-byte plans are once the accidental law is removed.
- **Target = HX1017's law in the help block (layers 7–10, 15, 16), on W5S.** This asks whether the incumbent's advantage can be handed to another plan without moving a bit.

### Why this, now

Today's records fit one reading. It is my inference, not a result on file: plans differ by an accidental per-head retention bias, and widths set that bias as a by-product.

- **W5S fails late, on text that is fine.** Its text to 6,144 is as good to finish from as HX1017's (share lost −0.03 [−0.26, 0.15]). From the same open maths texts W5S then closes 10.1 % and HX1017 29.7 % (step 14, log 20:53).
- **W5S keeps the most and updates the slowest.** It has the fewest leaking heads (260 against HX1017 373, DB7 438) and the largest lost decay plus lost write (sum b + c −281 against −235 and −202; log 19:59).
- **More forgetting in the help block is what separates HX1017 from W5S.** Giving those layers W5S's gains costs 11.0 [7.5, 14.75] of 15.25, in gain-only arms (step 8, r62).
- **The published neighbour describes the same symptom.** 2612.29580 reports that bf16 rounding stalls decay in the slowest Gated DeltaNet heads and that runs then hit the token limit more often. I opened the arXiv page through an automated summary; it did not return the abstract verbatim.
- **DB7 is the opposite sign.** It has the most 2-bit heads losing old content at 4.3 % per write, and its text degrades all along (share lost 0.17 / 0.29 / 0.56).
- **The exact law is not the best finishing law.** Exact state plus HX1017's gain finishes and is right on 28.1 % of maths prompts against 20.0 % for exact, +8.1 [3.8, 12.5], with no rise in the wrong share (log 17:25, 18:35).

If that reading holds, it also explains three weeks of failed costs. KL, JSD and error-size costs price noise, while the plan order is set by a bias those costs do not see. W5S has the lower forced KL and finishes least.

### The cheapest decisive test

Free generation, 200 non-benchmark prompts × 2 seeds, cap 16,384, KV 3 bit, deployed codec with RSR:

| Arm | Plan | Target law |
|---|---|---|
| WX | W5S | exact |
| WH | W5S | HX1017's in the help block, exact elsewhere |
| HX | HX1017 | exact |
| DX | DB7 | exact |
| WS | W5S | WH's constants shuffled across heads within each layer |

- **Before the full runs:** a one-write check that the measured law moves to the target, with the same threshold step 5 used (residual below one third). The 2-bit loss of old content is amplitude-dependent and levels off near 0.25, so it may not compensate; if it does not, compensate slow heads only and say so.
- **Cost:** about 0.5 GPU-h of fits plus 5 arms × 0.8 GPU-h, roughly 4.5 GPU-h of the 60 budgeted. It runs beside steps 15 and 16.
- **Freeze first:** WH passes if it closes at least 39.0 % (half of the 16.4 gap above W5S's 30.8) with the CI of WH − W5S off 0 and WH − WS off 0.

### What each outcome changes

- **WH passes.** The incumbent's advantage is a zero-byte retention bias, not a width allocation. The width cost then prices noise at a matched law, and W5S-like plans with lower noise become candidates to beat 89.6. Re-rank the five law-matched plans by the existing forced measures before any new allocation.
- **Exact-law arms collapse to a spread under 5 points.** Same conclusion by the other route: widths only buy noise once the law is fixed.
- **Spread stays above 10 and WH does not pass.** The bias is not separable from the noise, which step 11 already hints at (the noise-free law is 14 points too harsh on the W plans). Then the backward chain is the right course, and step 15's verdict picks the head blocks.
- **WH equals WS.** A generic increase in forgetting does it, not each head's law. That is still a zero-byte method, but a cruder one, and it needs the user's word.

### Compared with continuing

The backward chain (steps 14–16) is good work and found the most useful fact of the day. Its next move after a "later writes" verdict is to hand blocks of heads to HX1017's widths from 6,144. That swap changes noise and retention together, so it localises without separating them. The WH arm is the same swap with the bytes held fixed, which makes the block handover interpretable.

### Strongest alternative nobody has measured

The signed first-order price of a, b, c from one backward pass on exact free texts (ideas i2, decision author). It is the only proposal that would directly give a per-head, both-signed cost. It is set aside because gradient costs need the user's word (G-52). The cheapest observation is CPU-only on existing numbers: check whether its sign agrees with step 8 (help block positive, harm block near zero). I would not buy it before WH, because WH tells whether a per-head price of the law is the right object at all.

KV key rounding at 2 bit remains unopened; the user ordered state first.

## Progress

### Last six hours (15:45 to 21:46)

The last chosen direction was "both": finish step 5, add a W5S gain arm, replay own texts for a trap.

- **Step 5 established sufficiency for three plans.** Gain alone in an exact state reproduces HX1017 − DB7 (+12.75 [9.25, 16.5] of 13.5) and HX1017 − W5S (+15.25 [11.5, 19.5] of 16.4). The trim half was invalid (blow-up), so necessity is not shown.
- **Step 6 found no trap.** My D1 hypothesis failed by its frozen rule in all plans (r53–r58).
- **Step 5b broke the gain account on W5E.** Forecast 38.2, measured 46.2; all four W5E pairs miss by 7–11 points.
- **Steps 7, 9, 10b replaced "shrink = forgetting".** 2-bit heads lose old content; slow heads lose a quarter to a third of the decay and of each new write, and the two nearly cancel in the gain. Both mechanisms are published (2610.15709, 2612.29580).
- **Step 11 gets the order of five plans and the wrong size.** The linear law is 14 points too harsh on W5S and W5E, and mistimes HX1017 − DB7 (partner p11).
- **Step 12: common update speed carries none of it** (−1.25 [−5.0, 2.5] of 9.5).
- **Step 13: the loss per write is not task-specific** (4 texts per kind).
- **Step 14: two different losses at one final score**, as above.
- **Step 15 lost 1.2 GPU-h** to a dither-phase mismatch in re-encoding, caught by partner p12 before anything was read; the corrected smoke (r136) is running. Step 16 outputs are written and unread.

Left open: necessity in the deployed codec, which heads, and whether anything transfers to the 634 benchmark items. All of today's verdicts are finishing on non-benchmark prompts.

### Three days

- 12-21: protecting middle layers recovers capped histories, but the bits cannot be funded from early layers.
- 12-22: RSR lifts HX1017 from 83.8 to 89.6 at equal bytes; lower forced KL (Q9, W5S) does not give higher accuracy.
- 12-23: the gap is in what is written, not the stop probability; error renewed at each write; the write's law measured per head; two loss patterns located in time.

G-80 is still not met: no benchmark-free width cost exists, and the best accuracy-free plan is HG7 at 85.5.

### Root cause of the stall

Testing is not the bottleneck: 136 runs in a day, frozen rules, forecasts scored, partner catches taken. The weak link is the shape of the experiments. Almost all are "add a modelled piece of the error to the exact state", and each such forward model has failed on one plan (cue odds, gain, linear law). The noise is 87–98 % of the error energy and interacts with the law, so a noise-free model will keep missing. The one experiment type that sidesteps modelling, changing the deployed codec's law and watching the plan gap, was proposed at 19:15 and queued behind localisation. The idea was found and not chosen.

A second, smaller cause: the problem is framed as "which widths", while the evidence since 17:55 says widths act through a side effect that can be set separately.

## Uncertainties

- I ran nothing and read no raw rows; step 16 outputs and the step 15 rerun are unread by anyone.
- The retention-bias reading is post hoc and rests on gain-only arms (step 8), which have the wrong form in slow heads (step 5b).
- The compensation may blow up or fail in 2-bit heads, as trim did; the one-write check is there for that.
- Finishing by the cap is not accuracy, and maths correctness uses a makeshift grader (log 18:35).
- A target law other than the exact model's changes behaviour beyond reducing error. The outside author flagged this as needing the user; I agree it should be asked, and the exact-law arms do not depend on the answer.
- Log entries carry hand-written clock times that disagree with the run stamps by up to an hour.

```review
direction: {next: "Keep steps 15 and 16; add zero-byte law compensation in the deployed codec (outside author, ideas i2) with W5S primary: arms WX, HX, DX (target = exact law), WH (W5S with HX1017's law in layers 7-10, 15, 16) and WS (WH's constants shuffled within layer).", why: "Every result today adds a modelled error to the exact state or swaps whole plans; each forward model failed on one plan, and necessity in the deployed codec is untested. Records fit widths acting through an accidental per-head retention bias: W5S keeps most, updates slowest and fails late on good text; HX1017 wins by forgetting more in the help block; DB7 loses old content and degrades all along.", evidence: "E-0191 step 14 (W5S share lost -0.03 [-0.26, 0.15]; open maths texts 10.1 vs 29.7 %), log 19:59 (leaking heads 260 / 373 / 438; b + c -281 / -235 / -202; law 14 points too harsh on W plans), r62 step 8 (GH - Hw +11.0 [7.5, 14.75]), r48 / r56 step 5 (+12.75, +15.25; trim invalid), r61 step 5b (W5E 46.2 vs forecast 38.2), log 17:25 (GH - exact correct and finished +8.1 [3.8, 12.5]), log 19:15 (compensation kept, not run), ideas/i2/outside/answer.md, arXiv 2612.29580", test: "Free generation, 200 prompts x 2 seeds, cap 16,384: WH against deployed W5S (30.8 %) and against WS, plus the spread of WX, HX, DX; one-write check first that the law reaches its target (residual below one third)", cost: "about 4.5 GPU-h (0.5 fits + 5 arms x 0.8), beside steps 15 and 16", decide: "if WH closes at least 39.0 % with WH - W5S and WH - WS both off 0, or the exact-law spread falls under 5 points, then treat retention bias as a zero-byte setting, price widths by noise at a matched law and re-rank the five law-matched plans; otherwise (spread above 10 and WH fails) keep the backward chain and let step 15 choose the head blocks"}
blockers: []
```
