Status: I've read the records and checked two papers; the review follows.

# Research review 1225-0945

## Recommendation

**Read step 76 by its frozen rule, then stop pricing heads and change the endpoint to "right answer in hand by T tokens under one common reader", expressed in bytes.** Run the comparison owed since 12-24 23:48 on that endpoint: a published-cost plan with the same compensation, against HC and the switch, on the hard items. Tell the user now that their 12-24 04:04 criterion was met on never-used items at 01:49; only they can lift the hold on E-0193.

Three reasons:

1. **The six-hour chain explains a difference that a common reader removes.**
   - Steps 68 to 71 localised F1's later stop well: freeing layers 8-15 of the codec's error gives +14.7 [10.8, 18.5] closed by 4,096, and the 76 cut heads give +9.9 (r872, r876, r896).
   - Step 72 then opened the table at 4,096 with one exact reader on 264 large puzzles: F1u 50.4 against HC 53.4, +3.0 [-1.5, 7.6]. The gate was not met and "solves later" was withdrawn (r908, 08:12).
   - The 03:49 choice set its own stop rule: end the line if a repair cannot give back half of the 4.7 points on large puzzles. Step 72 could not show that, yet steps 73 to 76 followed and the budget went 330 → 350 → 365.

2. **Every per-head price has failed for the same reason, and step 73 measured that reason.**
   - On fixed text, freeing the band moves the closing chance +0.7 [-1.0, 2.6]; in free generation it moves closing +14.7 (r917). The effect travels through what is written.
   - The fixed-text or one-step quantities C5, the summed E (step 40), the third number (step 44), the fixed-text stop chance (k16) and the likelihood price (step 75, dropped at 09:33 before it was built) all failed or were set aside.
   - The 'Wait' log-chance (tok74) is the next fixed-text quantity. It was picked post hoc as the token that falls most, so I would not build a price on it either.

3. **Closing speed is worth something only as memory, and nobody has put it in that unit.**
   - A cached token costs 6,656 bytes at KV 3 bit; the whole state is 7.0 MB, about 1,050 tokens (`stop_table.md`). The arithmetic below is mine, from logged values.
   - F1u states a full solution 187 tokens after HC (txt74e, 08:50): about 1.2 MB, 18 % of the state.
   - Forgetting only while thinking gave 3,240 against 6,221 tokens in the exact state (RESEARCH.md, step 35): about 20 MB, nearly three times the state.
   - So the main effect of a state plan on memory is the length of the text it writes. That is the link between the state findings and the dynamic goal, and it is measurable without lifting the hold.

## The test

**Endpoint.** For each arm and each T in {2,048, 4,096, 8,192, 14,336}: the share of items right when the text has closed by T, or else when one common reader is opened at T. Report it against computed bytes (state + ring + T × KV bytes). This is step 65 / 72 / 74 a's machinery; 74 a already does it at 1,024 and 2,048 on small puzzles.

**Arms.** HC, the switch SW, F1u, the FP16 state, and DB7u (the published Eq. 8 cost with our DP and the same compensation, step 39 a). Most generations are stored; mainly reader passes are needed. Add K1 only if step 76 says MEDIATOR.

**Items.** The hard ones, where tokens pay: 264 puzzles of 5 to 6 houses and the 200 never-used maths. Small puzzles are 98 % in hand at 4,096 in every arm and can only show speed.

**Cost.** About 4 to 6 GPU-h, my estimate from r901 to r909 (about 0.4 GPU-h per reader part). The log's last count leaves roughly 25 after step 76.

**What each outcome changes.**
- **All compensated plans level at every T (lower bounds above -2):** thinking-phase placement at 7 MB is not a lever once compensation, a deadline and answer protection are applied. Report the cause as three factors, two of them published remedies, with the HC limit. Move effort to where effects are large: KV 3 → 2 bit lost 14.9 points and removing the gain returned 11.6 (E-0193 r27).
- **Plans differ at early T and converge late** (as HX1017 - DB7 did uncured on maths, +5.8 [2.7, 9.2] in hand sooner, step 1d): placement buys progress per token. That is the quantity to price, by free-generation exchanges, and it enters the dynamic goal as bytes.
- **Plans still differ at 14,336:** a solving difference survives the deadline, and the head work has a target that deserves it.

**Step 76.** It is valid and cheap; let it finish.
- MEDIATOR with HD also positive: the slowdown is a dose of doubt that a published sampler penalty moves in any plan ([NoWait](https://arxiv.org/abs/2506.08343); [Lotfi et al.](https://arxiv.org/abs/2606.00206) report quantised models oversampling "wait" and a logit penalty cutting length 12 to 23 %). That penalty then becomes a common condition, like the deadline. I read only the abstracts.
- MARKER: 'Wait' is a symptom; do not pursue it.
- Neither result justifies a new price.

## Against the alternatives

**Continuing (a doubt price per head).** The prize is 8 points of closing by 4,096 at a size where accuracy cannot be resolved (half-width 4.5 against a gap of 3). Five price attempts have failed, and the mechanism found says fixed-text prices should fail.

**Strongest alternative nobody has measured: stop earlier and keep KV wide, against narrowing, at equal peak** (last review's D2 stage 2). It is still the strongest rival of the goal as worded. `stop_table.md` shows the missing cells: hard items with KV 2 bit at a stop, and KV 4 bit or wider with an early stop. It needs the hold lifted, so the cheapest observation is the user's answer. The test above fills the state half of that table meanwhile.

## Progress

**Six hours (03:45 to 09:43).** About 90 runs, steps 66 to 76.
- Step 66 failed with the sign reversed: by mean laws alone F1 stops earlier than HX1017's widths (70.1 against 59.0, r861).
- Steps 68 to 71 put the harm in the codec's error beyond the mean law, in layers 8-15, mostly the 76 heads F1 cuts; the same repair in HC gives +0.2.
- Step 70: random signs keep 0.69 [0.4, 1.0] of the harm, so size matters more than sign over time (r924, one seed).
- Step 73: the stop chance on fixed text is not what moves.
- Post hoc: the FP16 state is as slow as F1 (43.6 against 47.3 closed by 4,096). Forgetting shortens the text and F1's noise takes that back.
- Three findings were withdrawn within hours ("solves later", the nll74 price, "only bits help"). Partners p25 to p30 each caught an overstatement before it cost a run.
- `stop_table.md` was built (04:00).

**Three days.** 12-22: local fidelity does not predict completion. 12-23: the write law matters more than widths. 12-24: forgetting helps stopping and harms answering; a plan built from that equals HX1017 as deployed on never-used items (r853). 12-25: the remaining gap to HC is speed, located but not linked to accuracy.

**What the last direction left open.**
- D1's line: speed is explained to a band and a head set; its accuracy link is untested and at this sample size untestable.
- D2's table: built from records; its missing cells are unfilled.
- Owed since 12-24: rivals under a common deadline, a one-store switch with measured peak, a second seed on never-used items.
- The user has sent nothing since 12-24 10:47 (`goal_sources.md`), and the E-0194 notebook records no report to them after r853 (01:49).

**Root cause of the stall.** Not ideas and not speed of execution. The endpoint drifted to the largest measurable difference (closing by 4,096) after the accuracy difference became too small to resolve. The stop rule written for that case was not applied. The price attempts repeat a form the project's own data rule out.

## Uncertainties

- Numbers are as logged in `experiments/E-0194/log.md`, `plan.md`, `stop_table.md` and `RESEARCH.md`; I opened no raw step files and ran nothing.
- Step 74 a (r929 to r936) and step 76 (r938 to r949) were unread at the cutoff; either could change the middle branch.
- Bytes are computed, not measured, and the reader's own answer tokens are not counted.
- Step 72's reader is exact, so "in hand" is an upper bound on what a 7 MB answer map delivers. The decision should use A2 as the reader once, as a check.
- DB7u is our DP on the published cost, not the released GGA+PW recipe; say so if it is reported as the rival.

```review
direction: {next: "Read step 76 by its frozen rule and build no price from it; make the endpoint 'right answer in hand by T under one common reader' in computed bytes, and run HC, SW, F1u, FP16 state and DB7u (same compensation) on it at T = 2,048 / 4,096 / 8,192 / 14,336 on the 264 large puzzles and 200 never-used maths; tell the user the 12-24 04:04 criterion was met at r853 with the HC limit and ask about the E-0193 hold", why: "The closing-speed gap is located (layers 8-15, 76 heads) but a common reader shows no resolved accuracy gap, fixed-text prices fail because the effect goes through what is written, and speed matters only as KV bytes: one token is 6,656 bytes and the whole state about 1,050 tokens", evidence: "E-0194 log.md: r872 K1 +14.7 [10.8, 18.5]; r896 76 heads +9.9, same in HC +0.4; r908 step 72 F1u 50.4 vs HC 53.4, +3.0 [-1.5, 7.6], gate not met; r917 fixed text +0.7 [-1.0, 2.6] vs free +14.7; r924 kept share 0.69 [0.4, 1.0]; 09:33 step 75 price set aside; txt74e FP16 43.6 vs F1u 47.3 closed, HC states solution 187 tokens earlier; stop_table.md bytes; decisions.jsonl 03:49 stop rule; step 1d HX1017 - DB7 in hand sooner +5.8 [2.7, 9.2]; arXiv 2506.08343, 2606.00206", test: "Paired by item, share right when closed by T or else read by one common reader at T, per arm and T, on hard items, against computed bytes; A2 as reader once as a check", cost: "about 4 to 6 GPU-h of reader passes on stored generations (estimate); no GPU for the user report", decide: "if all compensated plans level at every T (lower bounds above -2) then thinking-phase placement at 7 MB is not a lever: report the cause with the HC limit and move to KV and tokens; if they differ early and converge late then price progress per token by free-generation exchanges and carry it into the dynamic goal as bytes; if they differ at 14,336 then a solving difference remains and the head line has a target"}
blockers: []
```
