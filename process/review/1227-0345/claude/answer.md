# Research review 1227-0345

## Recommendation

**Keep step 142's idea (hold the forgetting law, let bits change only noise) but point it downward, below 4.4 bits, and test it where state bytes can buy something.** Upward the answer is already on file and is small; downward nobody has measured.

The records now support one chain of the kind the user asked for at 02:4x:

- **Finding.** A state width changes two things: noise, and how fast old content fades. The fading decides when the text ends, and the score at a token limit is who ends in time.
  - Exact state 77.0, exact state with HX1017's mean law 84.4, HX1017 real codec 80.9 (r1093, 12-25).
  - Old-content retention alone carries .91 of the gap between laws (r1111).
  - Texts both arms ended are 99 % right in every comparison (r1480, r1501, r1659).
- **Difficulty.** The value of a state bit has no fixed sign, so the state cannot be ranked against KV. This is why the exact start, the 8-bit start and the joint arm all lost (r1501 -9.6, r1615 J - D -2.1, r1659 -7.8).
- **Solution.** Set the law by the compensation constants, which cost no bytes, and spend bits only on noise.

What the chain is worth depends on the side of 4.4 bits:

- **Upward, the room is known.** Removing all noise at HX1017's law buys about +2.5 to +3.5 (84.4 against 80.9 / 81.9) for at least 7.6 MB more. Step 142's FL - AL is forecast "PAYS 20 %" by the lead itself.
- **Downward, it is unmeasured.** The 12-15 collapse at 6 MB and A2's failure at 6 MB (r1165) were measured with the law moving along with the widths. If the collapse is the law and not the noise, the state has a slope below 7 MB. That is the second slope the lead said a trade needs (log 01:32, point A).

### Cheapest decisive test

- **Arms.** Static, law held at A2F's accuracy-free law (HX1017's law beside it), state plans at about 3.5 and 3.0 mean bits (5.5 and 4.8 MB).
- **Setting.** The 634 items, right by 8,192, natural, same KV rule, one seed. This reads directly against the standing table (84.4 / 81.9 / 77.0).
- **Cost.** About 5 to 7 GPU-h for three or four arms at 1.7 GPU-h each. The smoke must show retention and new-write gain are actually held at 3 bit (c126's condition).

### What each outcome changes

- **The 5.5 MB law-held state is within 2 points of HX1017.** The collapse was the law. The method becomes "law by constants, bits by a noise price", for which a GGA-type price is valid again because damage is now monotone. The joint arm then runs in N4 at a cap below the floor (see root cause).
- **It loses 5 or more with the law verified held.** The state is a step, not a slope. Tell the user with these numbers that the joint precision trade has no state side on this model. The state's only lever is then the law, which works through text length.

### Against continuing as planned

- **N4 arm U** (r1723–r1738) starts the state at 8 bit + PW. FH showed that stage loses before anything is lowered, so U buys that answer again.
- **Step 141's queue** ranks state against KV in a unit whose sign is wrong for the state (see blockers).
- **FL - FH** mostly re-measures r1093; the lead forecasts +7.

The lead's own forecasts for the three running lines are 12 %, 15 % and 20 %.

### Strongest alternative nobody measured

The state law is a length control, and length is memory. I worked this out from the lead's figure of 1 MB = 214 tokens of 2-bit KV:

| Comparison | Later answer | Equivalent 2-bit KV |
|---|---|---|
| Exact state against HX1017 (r1501) | 1,192 tokens | about 5.6 MB |
| 8-bit start against HX1017, texts both ended (r1659) | 587 tokens | about 2.7 MB |

Both are as large as the state's own bytes. Outside work treats this as the central problem:

- [ThinKV](https://arxiv.org/html/2510.01290v1) §5.3: KV quantization inflates generation up to 5.1× and "absolves the compression gains".
- [Not All Bits Are Equal](https://arxiv.org/html/2510.10964v1) §5: eviction beats KV quantization for small models at equal memory.

The rival a referee will name is plain early exit. The project noted budget forcing on 12-24 (log line 58), and [DEER](https://arxiv.org/pdf/2504.15895) is a training-free version. The cheapest observation is the exact state with a constant bias on the end-of-thinking token, sized without answers to match HX1017's ending rate on calibration text, on the 634 (about 2 GPU-h). If it reaches about 84, the law is a decoding trick and the state claim shrinks to "do not undo it". I rank it second because the user set aside rules built on ending (log 21:35, 01:58).

## Progress

**Six hours.** About 270 runs across steps 133–142.

- Step 133 confirmed E32 - DB7 at +5.0 [2.3, 7.6].
- Step 134: the closed-loop error is not shown to earn answers (+2.2 [-0.9, 5.4]).
- Steps 136 and 137 closed two score ideas quickly (about 1.5 GPU-h requested).
- Step 135, the last review's D1: NONE. The exact state loses 9.6 on the long class; KV lowering to 2.31 bits costs +0.5 [-1.4, 2.5].
- Step 138, the first head-to-head table: lowered-when-full 92.7, PM-KVQ 92.0, static 2 bit 89.3, joint 90.7.

**What the last direction established.** D1 predicted the state's worth grows with length; it does not. Its "otherwise" branch fired: simple lowering with the 7 MB state is near lossless at every allowed length (4 bit against 3 bit +1.4 [-2.7, 5.5]; the original about 94 against 92.7).

**Three days.** 12-24 found that the ranking is who stops. 12-25 found the law reproduces HX1017. 12-26 and 12-27 gave nine nulls for any state/KV exchange. Goal: NOT MET.

## Root cause

The problem as posed has no room.

- **The cap is the floor.** Step 140 sets each cap to the bytes of the lowest plan at the limit (plan.md line 1142). Every method ends at the same plan, and that plan loses about 1.5 points.
- **A joint method can only show where the floor does not fit.** There a smaller state means tokens kept instead of dropped. Step 123 gives the scale: 48 MB with drops -4.4 natural, stopping -17.
- **The last review's "step the cap down until it binds" is still untested.** The user's 03:0x words ("메모리 제한을 더 낮춰서") allow it. One N4 cap at 0.9 × floor is the cell for the joint arm.

## Work bought twice

"A near-exact state ends later and loses" was on file on 12-25 (r1093) and 12-26 (split133.py, r1218). It was bought again in:

- step 138 J (22 pieces × 0.35 h requested),
- step 139 (a) (8 parts finished, ungraded),
- step 139 (c) FH,
- N4 arm U, now running.

Step 135 was a fair test of a different prediction.

It could happen because the standing table (RESEARCH.md line 21) has no row for the exact state, exact + law, or 8 bit + PW. The user's "did you measure this" at 02:1x was therefore answered with runs instead of the record. **The one change:** add those three rows, with tokens-to-answer, to the table.

## Uncertainties

- Whether constants can hold a law at 2 to 3 bits is unknown; step 92 says 2-bit heads lose old content.
- r1093's 84.4 is a mean law without residual, not a coded 8-bit state.
- I read the E-0194 log and plan from 21:35, RESEARCH.md "Now", and goal_sources for 12-27. I did not open E-0195–0198 or any raw outputs.
- Results after 03:45 (N4, step 141) are not in this review.

```review
direction: {next: "Turn step 142 downward: static state plans at about 3.5 and 3.0 mean bits with the forgetting law held by the compensation constants (A2F's accuracy-free law, HX1017's beside it), against HX1017 4.4 bit; then the joint arm in N4 at a cap of 0.9 x the floor plan. Stop N4 arm U as built (8-bit stage without the law) and hold step 141's queue until the law is held. Add exact / exact + law / 8 bit + PW rows with tokens-to-answer to the standing table.", why: "Width moves noise and forgetting together, so a state bit has no fixed sign; upward the noise-only room is known and small (+2.5 to +3.5 for 7.6 MB or more), and at caps equal to the floor plan simple KV lowering is already within about 1.5 points of the original. The only unmeasured place a state/KV trade can exist is a law-held state below 7 MB under a cap the floor plan does not fit.", evidence: "E-0194 r1093 (exact 77.0, exact + HX1017 law 84.4, real codec 80.9); r1111 (retention share .91); r1501 step 135 (-9.6 [-13.7, -5.5], 1,192 tokens later); r1615 / r1618 step 138 (D 92.7, P 92.0, S 89.3, J - D -2.1); r1659 FH (-7.8 [-11.7, -3.9], before any lowering); r1671 FA; log 01:00 (KV 4 bit - 3 bit +1.4 [-2.7, 5.5]); r1367 (48 MB drops -4.4 natural); plan.md lines 1142, 1175-1178", test: "634 items, right by 8,192, natural, one seed, same KV rule: law-held 5.5 MB and 4.8 MB states minus HX1017 7 MB (81.9), read beside 84.4 and 77.0; smoke first that retention and write gain are held at 3 bit", cost: "about 5 to 7 GPU-h, 1 h wall in parallel; the N4 below-floor joint arm about 4 GPU-h more", decide: "if the 5.5 MB law-held state is within 2 points of HX1017 then the collapse below 7 MB was the law: build the method as law by constants plus a noise price and run the joint arm in N4 at 0.9 x floor against KV-only with drops; otherwise (loss of 5 or more with the law verified held) the state is a step: tell the user the joint precision trade has no state side here and that the state's lever is the law acting through text length"}
blockers:
  - {claim: "Step 141's kill test and queue RQ rank state-head against KV-block downgrades by forward KL to the reference, but for the state that unit has the wrong sign on record, so the order it yields cannot answer which memory to lower first", evidence: "plan.md line 1175 (the lead: 'the value of a state bit has no fixed sign, so state and KV cannot be ranked in one queue'); r1501 -9.6, r1659 -7.8 (the state nearer the reference loses); step 114 (lower KL, worse answers); plan.md line 1127 (the arm runs unless P1 and P3 both fail)", fix: "run the kill test and RQ from the law-held 8-bit state (step 142's FL constants) as start and reference, so KL measures noise only; hold RQ until FL's smoke passes"}
```

Sources:
- [ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models](https://arxiv.org/html/2510.01290v1)
- [Not All Bits Are Equal](https://arxiv.org/html/2510.10964v1)
- [Dynamic Early Exit in Reasoning Models](https://arxiv.org/pdf/2504.15895) (search result only; not opened)
