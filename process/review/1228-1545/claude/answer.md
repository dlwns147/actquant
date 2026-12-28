# Research review 1228-1545

## Recommendation

**Change what the criterion is judged by: from average next-token damage on fixed texts to the unit's effect on closing the answer (the `</think>` / end hazard). Test that first as a zero-risk retrodiction of today's three missed forecasts, inside the replay c161 already proposes.**

**Why this is the next step.** Today the price was asked to forecast three accuracy rows and missed all three, each time towards texts that do not end.

| Arm | Forecast from the price | Measured against X | Where the loss sits |
|---|---|---|---|
| O (write correction off, steps 199/201) | +6 to +10 | +2.25 [0.0, 4.5] over six cells | not shown in any single cell |
| V (queue length priced with bits, step 207) | +4 [2, 6] | N4 +3.2, N8 −5.0, N16 −8.2 [−13.0, −3.5]; pooled −3.3 [−6.4, −0.2] | not ended 41.8 against 32.5 at N16; right among ended 98.3 against 97.0 |
| T (dither at 3 bit, step 210) | −5 to +2 | −7.0 [−12.5, −1.5] | mostly finishing (ended in one arm only: 65 against 83), though T also ends wrong in 10 of 239 |

- **The outcome is ending, and the score cannot see it.** In every arm since step 179, texts that end are 96 to 100 % right. The score is half the squared effect on later log-probs, averaged over all tokens (RESEARCH.md Now). A delayed close is a rare-token, signed, first-order effect that this average hides.
- **The tool is already on file.** Step 7 and step 9a (12-24, r46, r54 to r95; log.md:119-174) measured the close hazard and its gradient for all heads on forced maths texts. The signal was large: summed close hazard ×2.95 [2.17, 3.93], mean log p(`</think>`) +1.10 nat, visible in 97 % of texts from the first 512 tokens.
- **It was set aside for a reason that does not hold.** At 07:25 bytes-to-finish was dropped as "not computable before generation". The expected shift of the close hazard per unit and width is computable on calibration texts, as step 9a did.
- **It is the user's own wording.** At 07:58 they said not ending is one problem quantization error causes, and it should be built into the method without heuristics. At 09:0x they asked for a problem of the joint setting and its solution. A late close is paid twice under a shared cap: as damage, and as extra tokens bought as KV from the same memory (step 192: 1,393 tokens = 6.4 MB against 7.6 MB freed).
- **The literature has the problem but not this solution.** [2606.00206](https://arxiv.org/abs/2606.00206) (listed as a NeurIPS 2026 oral) shows quantized reasoning models think longer and fail to commit; its fix is a logit penalty on hesitation words. [2606.02011](https://arxiv.org/abs/2606.02011) reports the same failure at 2 bit and repairs it by loop detection and FP16 reruns. Neither prices bit allocation by its effect on termination, and neither has a memory cap where length costs bytes.

**Cheapest decisive test (about 2 GPU-h, the c161 replay with a different primary reading).**
- On held-out long forced traces, set each arm's real configuration at two or three points of its .50 schedule (X, O, V, T, and B).
- Read the summed close hazard against X beside the KL per token.
- Freeze beforehand: the hazard reading must give the right sign for V, T and O, and V's deficit must grow from N4 to N16.
- Add B (r3146, r3147) only as a true forecast if the reading is frozen before its answers are opened; otherwise use the next arm.

**Decide.**
- **Signs right (3 of 3, V growing with length):** build the price as damage plus (expected extra tokens × bytes per token at the current widths), per state head, KV head and width. It is signed and additive at first order, so the greedy queue stays valid. Then buy one cell, .50 N8, against X.
- **Hazard on forced text does not separate arms that differ by 9 points in ending:** the effect is feedback through the model's own words. No fixed-text price can see it, so stop price work. State the method as it is and put the derived-retention arm K to the user once.

**Against continuing unchanged.** c161 as written makes KL per token against time-held the primary reading. The researcher's own forecast for it is "probably V's own fault, X little changed" (c161/mine.md), and c161 itself forecasts 0 to +2 points. That would be the eighth candidate term judged by the same reading that has not moved accuracy.

**Strongest unmeasured alternative: the loss is not compression at all.** Maths at N8 is 39.6 at .50 and 40.1 at .60, and PM-KVQ's 8-bit state has 35 to 41 (log 11:44 (b)). The uncompressed original ends about 73.5 on other items. The W4 reference row has waited for the user's word since 12:0x. A free observation is already running: read not-ended maths by cap in step 212's .70 and .80 rows of X and N. If maths stays near 40 at .80, where little is lowered, the loss is W4 or the 8-bit state, and the reference row becomes the first thing to ask the user for.

## Progress

**Six hours (10:00 to 15:45).**
- **Write correction on/off is closed as open.** Six cells give +2.25 [0.0, 4.5]; it stays in the codec and is not the contribution (log 11:44).
- **The main table is complete at .50 and .60.** X leads N by +36.2, +23.5, +13.0 at .50; at .60 the lead is shown at N4 only (N8 +3.8 [−1.8, 9.3], N16 +3.8 [−1.4, 8.9]).
- **Nine candidates were tested and none shown.** Derived write rule (step 200, failed on read error), decay kept outside codes (203a), queue length per head (204), price adapted on the text (205), raising a head again (206), V (207), 3-bit dither T (210), and the shared pool (put off by the user). B (211) is running and is tidying only.
- **Two useful facts came out.** A ceiling estimate says a perfect lowering could add 9.2 / 8.1 / 5.1 points to X at .50 (log 11:44 (c)). And the maths loss does not depend on the cap.

**The last chosen direction (D2 with D3's guard removal).**
- Established: the correction's size, and that the derived guard-free rule holds the write law but does not lower read error (r3066).
- Never tested: the fixed-pair rival (arm J), dropped on the user's word at 10:27.
- Never run: the reference row (D1).

**Three days and root cause.** The arc ran from the forgetting law, to a joint win, to a per-head queue, to "accuracy is reach and ending". The chain is weakest at the test: every idea is forecast with a quantity that is not the outcome. Ideas are plentiful and tried quickly, but the filter passes losers (V, T) and cannot rank winners.

## Work bought on a forecast that could not see the outcome

These share one cause: plan.md freezes an accuracy forecast from first-order damage and nothing else.

- **V:** about 10 GPU-h of accuracy runs (r3100 to r3108, by requested run length) plus about 4 for constants and smokes, and an agent build.
- **T:** about 4 GPU-h (r3096 to r3111).
- **O at .60:** about 8 GPU-h, bought after N4 .50 already read +3.0.

The one change that ends it: every frozen accuracy step also carries a not-ended forecast from a 0.3 GPU-h forced-text close-hazard reading of the new arm against X. The row is bought only if that forecast clears the rule.

## Uncertainties

- I did not read the result lines of step 9a itself, only step 7's (r46). The harness may need porting to the step 179 codec.
- Forced texts are the original's; a closed-loop text that wanders may not be represented. That is exactly what the "otherwise" branch decides.
- I read only the abstract-level summaries of the two arXiv papers. log.md cites 2606.02011 at line 969; I did not confirm whether 2606.00206 was ever read.
- The GPU-hour figures are requested run lengths, not measured.
- I did not open B's results or step 212's outputs. I ran no code and wrote nothing.

Sources: [2606.00206](https://arxiv.org/abs/2606.00206), [2606.02011](https://arxiv.org/abs/2606.02011), [2504.04823](https://arxiv.org/html/2504.04823v2)

```review
direction: {next: "Make the close hazard (log p of </think>/end on forced texts) the primary reading of the c161 replay and retrodict today's arms O, V, T (B as a true forecast if frozen before its answers are opened); if it orders them, price each unit as damage + expected extra tokens x bytes per token and run one cell at .50 N8; meanwhile read not-ended maths by cap in the running .70/.80 rows", why: "Three price forecasts missed today, all toward texts that do not end, and V's loss grows with length; ended texts are 96-100 % right in every arm, so the all-token squared-KL price measures the wrong outcome; the close-hazard gradient of all heads exists since 12-24 and was never used as the price; the user's 07:58 and 09:0x words ask for exactly this problem and a non-heuristic handling; published work shows quantized reasoning models over-think but fixes it by logit penalty or reruns, not by allocation under a cap", evidence: "log.md 15:41 V-X +3.2/-5.0/-8.2 [-13.0,-3.5], pooled -3.3 [-6.4,-0.2], not ended 41.8 vs 32.5, right among ended 98.3 vs 97.0 (r3100-r3108); 14:43 T-X -7.0 [-12.5,-1.5] (r3109-r3111); 11:44 X-O +2.25 [0.0,4.5] vs forecast +6 to +10; log.md:174 r46 close hazard x2.95 [2.17,3.93], +1.10 nat; step 9a r54-r95; step 192 1,393 tokens = 6.4 MB vs 7.6 MB; log 11:44 maths N8 39.6 (.50) vs 40.1 (.60); c161/mine.md, answer.md; arXiv 2606.00206, 2606.02011", test: "Forced long traces, each arm's real .50 configuration at 2-3 schedule points: summed close hazard vs X beside KL per token; frozen pass = right sign for V, T, O and V's deficit growing N4 to N16", cost: "about 2 GPU-h (the c161 replay, reading changed); conditional price build plus about 3 GPU-h for .50 N8 two seeds; the .70/.80 reading is free", decide: "if the hazard reading gets 3 of 3 signs and V's length trend then build the termination-priced queue and run .50 N8 against X; otherwise stop fixed-text price work, state the method as it is, put arm K to the user once, and ask for the W4 reference row if maths stays near 40 at .80"}
blockers: []
```
