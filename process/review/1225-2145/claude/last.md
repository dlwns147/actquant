# Research review 1225-1545 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-25 15:00.
Reviewers: codex, claude (Gemini is off in kit.json: Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 1225-1545 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Let steps 83 and 84 finish; read step 83 in tokens and bytes; then, in place of the 5 MB test, run a real-codec map with layers 8-15 at 6 bits (8 as a second arm) plus forgetting while thinking, and compare right answers with HCF and A2F at equal computed peak memory. Register A2F vs HC noninferiority beside HCF vs HC in the never-used run. Report to the user that the cause is found on development and ask about the E-0193 hold.
- why: At 7 MB the benchmark is at the original's ceiling and only 1-2 point speed contrasts remain; speed matters as KV bytes, 1 MB of state is only about 158 tokens, and the oracle cost of band noise is over ten times the break-even, so the fixed-memory goal may want a larger, quieter state, not a smaller one.
- evidence: E-0194 log.md: r996 HC 94.3/93.5 vs original 90.9/94.6; r1009 A2F - HC +0.8 [-0.8, 2.4] / +0.2 [-0.8, 1.3], A2F - A2u +9.9 / +3.3; r1011 HCF - HC +2.05 [0.47, 3.63] / -0.24; r959 band freed +8.3 [2.7, 14.0] in HC, +18.2 in F1u on 264 large puzzles; r979 fast-head noise +8.2; stop_table.md 6,656 B per token, state 7.0 MB, 70 MB at 8,192, hard items 57.6 -> 76.5 and 53.5 -> 67.0
- test: Step 0, no GPU: tokens A2F needs to match NM and NA right-by-8,192 from step 83, all 634 and the 264 large puzzles. Step 1: QF (band at 6 bits + forgetting, real codec) vs HCF and A2F, 634 items, seed 1, each read at equal computed peak (QF's token budget cut by extra state bytes / 6,656), paired by item; cost: 0 GPU-h for step 0; about 10-15 GPU-h for step 1 (estimate, as step 83); idle Slurm pools allow it beside steps 83 and 84
- decide: if QF is above HCF at equal peak with its interval off 0 then make right answers per peak byte the state cost model's objective and let a DP choose state size per token budget; otherwise (level or below, or step 83 reads NO ROOM) report the cause as solved with forgetting plus compensation as the remedy, drop the 5 MB test, and ask the user to lift the hold for the KV side

### D1: the reviewer's whole analysis (read it all before choosing)

#### Research review 1225-1545

#### Recommendation

**Stop judging the state at a fixed 7 MB and judge it at equal peak memory (state + ring + tokens × KV bytes). The next test is whether a wider, quieter state in layers 8-15, with the forgetting put in, delivers more right answers than HX1017 at the same peak.** Let steps 83 and 84 finish, read step 83 in bytes, and run this in place of the planned 5 MB test.

Three facts on file point there.

1. **At 7 MB the development benchmark has no room left at the cap.**
   - HC scores 94.3 maths / 93.5 puzzles against the uncompressed original's 90.9 / 94.6 (r996, 14:46).
   - A2F, built from the cause without HX1017, equals HC: +0.8 [-0.8, 2.4] by 8,192 and +0.2 [-0.8, 1.3] at the cap (r1009).
   - HCF leads only on speed: +2.05 [0.47, 3.63] by 8,192 and -0.24 at the cap (r1011).
   - What remains at 7 MB is a 1 to 2 point speed contrast, which steps 83 and 84 and the planned fresh-item run all target.

2. **Speed is worth something only as bytes, and state bits are cheap in that unit.** The arithmetic here is mine, from `stop_table.md`.
   - A cached token is 6,656 bytes, so 1 MB of state is about 158 tokens.
   - At 8,192 tokens the peak is about 70 MB, of which the state is 7.
   - Hard items gain roughly 1.5 to 2.2 points per 1,000 tokens (large puzzles 57.6 → 76.5; never-used maths 53.5 → 67.0), which is about 0.2 to 0.35 points per MB.
   - This slope is rough: the large-puzzle endpoints use different readers and the rows differ in seeds.

3. **The measured cost of noise in layers 8-15 is far above that break-even.**
   - Freeing the band gives +8.3 [2.7, 14.0] right by 8,192 in HC and +18.2 [12.9, 23.5] in F1u on the 264 large puzzles (r959).
   - Two extra MB of state must buy about 0.5 to 0.7 points to pay for themselves, so the oracle shows over ten times that.
   - The 5 MB test goes the other way: it frees about 315 tokens, worth under a point on hard items, and can only show how much is lost.

So the cause found today suggests a larger state, with bits in layers 8-15 and forgetting supplied by constants, may be right for the fixed-memory goal. This is state-only work, so it stays inside the E-0193 hold.

#### The test

**Step 0, no GPU, when step 83 lands.**
- Convert NM - A2F and NA - A2F into tokens: how many more tokens does A2F need to reach NM's right-by-8,192 rate? Use A2F's own delivery curve on the same items (texts on file to 16,384).
- Report all 634 items and the 264 large puzzles separately.
- If NA - A2F reads NO ROOM (upper bound under +3) and the large-puzzle contrast is also null, skip step 1.

**Step 1, real codec.**
- Build one map, QF: HX1017 or A2 widths with layers 8-15 raised to 6 bits (8 bits as a second arm if cheap), compensation on, F1's forgetting while thinking.
- Run the 634 items, seed 1, to 8,192 tokens with the end rule and own answers.
- Read each arm at equal computed peak: QF's token budget is cut by its extra state bytes ÷ 6,656, about 300 to 400 tokens by my estimate; the exact byte count is the researcher's.
- Compare paired by item against HCF and A2F at 8,192, and again at the peak of 4,096.
- Cost is about that of step 83, roughly 10 to 15 GPU-h. All three Slurm pools showed 0 of 4 in use at 14:45 (`process/status.txt`), so this can run beside steps 83 and 84.

**What each outcome changes.**
- **QF above HCF at equal peak, interval off 0:** the state cost model's objective becomes right answers per peak byte. Next, price band bits against the token slope and let a DP choose the state size per token budget. That is a rule of our own, not a re-ranking at fixed bytes.
- **Level (upper bound under +2):** the state is at its ceiling at 7 MB in both frames. Report the cause as solved, with forgetting plus compensation as the remedy, and ask the user to lift the hold, since KV is 55 of the 70 MB.
- **QF below:** noise at 3 to 4 bits is already cheap enough once forgetting is supplied, and the oracle gain needed FP32. Same report as the level case.

#### Against continuing, and the strongest alternative

**Continuing (steps 83, 84, then HCF against HC on never-used items).** Finish 83 and 84; they are valid and cheap. Three cautions:
- Step 83's own forecast (NM +2.5, NE +1.5, one seed) will most likely read OPEN on place. Its useful numbers are NM and NA against A2F, especially on large puzzles.
- Step 84's contrast is diluted because 75 and 87 of the 187 heads are shared with A2F (`plan.md`, step 84).
- The fresh-item run as planned registers only HCF against HC. HCF carries HX1017's accuracy-picked widths, so it cannot answer the user's 12-24 04:04 criterion that a rule from the cause builds as good a plan without accuracy. Register A2F against HC as noninferiority in the same run, with the same HC seeds.

**Strongest alternative nobody has measured: the KV side at equal peak.** KV 3 → 2 bit lost 14.9 points and removing the score gain returned 11.6 (E-0193 r27, as cited in the last review). It is the largest byte lever and is on hold by the user's order. The cheapest observation is the user's answer. They wrote at 12:58, so a short report now is timely: say the cause is found on development (A2F = HC, lower bounds -0.8), that the never-used check is pending, and ask about the hold.

I made no literature search this round. The recommendation rests on the project's own numbers, and the published neighbours are as the log records them (prior k18, 11:27).

#### Progress

**Six hours (09:45 to 15:32).** About 75 runs, steps 76 to 84. The last review's endpoint change was adopted at once and paid off.
- **Delivery curves (09:50, records only):** the speed gap is a gap in delivered right answers. On large puzzles by 8,192, switch - HC is -8.3 on development and -18.2 on never-used; at the cap it is -3.4 and -6.1.
- **Step 74a (r932):** the band's error delays the solution itself, not only the stop (+5.1 [2.9, 7.2] in hand earlier).
- **Step 76 (r955):** 'Wait' is mostly a symptom, frozen label PART, and the line was ended with no price built.
- **Step 77 (r959):** with the band's error gone the two maps are level (51.5 / 50.8), and HC itself loses 8.3 to it. Development and never-used disagree in size (+1.5 against +18.2).
- **Step 78 (r964):** forgetting put in by constants takes A2 from 37.4 to 60.6 closed by 4,096. HCF equals A2F, so the gain is the forgetting, not the widths.
- **Step 79 (r979):** "noise that lasts" was withdrawn. Fast heads matter as much (+8.2 against +5.9).
- **Step 80 (r1009, r1011):** forgetting is worth +9.9 by 8,192 and +3.3 at the cap on the same widths. A2F equals HC, and the published slowest-heads rule harms (-4.5 at the cap).
- **ref82 (r996):** the first reference for the uncompressed original shows the ceiling.
- Three overstatements were caught by partners and withdrawn within the hour (p33, p34, p35).

**Three days.**
- 12-22: local fidelity does not predict completion.
- 12-23: the write law matters more than widths.
- 12-24: forgetting helps thinking and harms answering; the switch meets the rule against deployed HX1017 on never-used items (r853).
- 12-25: the cause is two parts, forgetting while thinking and noise in layers 8-15. A plan built from it without HX1017 equals compensated HX1017 on development.

**What the last direction's test established and left open.**
- Established: the right endpoint; forgetting as a cause in right answers; the middle-band error as the F1-to-HC gap at 8,192.
- Open: whether noise still costs once forgetting is supplied (step 83) and whether the particular heads matter (step 84).
- Never tested: anything in bytes. The 09:49 choice said "and as bytes", but the tables stayed in tokens at a fixed 7 MB.
- Also untested: A2F on never-used items, a one-store measured peak, and the owed rivals (GGA+PW and STEPQuant widths with the same forgetting).

**Root cause of the stall.** It is not ideas or speed; this window was fast and well controlled. The frame "equal state bytes at 7 MB" has run out of headroom, and each further mechanism step now resolves a smaller contrast there. The frame the user set on 12-24 02:20 is fixed memory with growing tokens, and it has not been applied to the state. In that frame the day's findings point the other way from the planned 5 MB test.

#### Uncertainties

- The slope and break-even are my arithmetic from `stop_table.md` and r959. Bytes are computed, not measured.
- The +8.3 comes from an FP32 oracle without forgetting supplied. How much 6-bit real-codec heads recover is unknown; the per-write noise sizes above 3 bits are guesses (`plan.md`, step 79). Step 83 measures the with-forgetting ceiling first.
- The band effect is uneven across sets (development +1.5, never-used +18.2) and partly timing rather than solving (p33).
- The extra bytes for QF are my rough estimate.
- I read `log.md`, `plan.md`, `stop_table.md`, the goal files and `last.md`. I opened no raw step tables and ran nothing. Steps 83 and 84 were unread at the cutoff.

## D2 (direction)
- next: Finish steps 83 and 84, then compare HC, A2u and A2F under one enforced answer deadline with their own compressed states, starting with the 16K-fitting class.
- why: The large causal gain from added forgetting may be obtainable by a simpler decoding policy. Establish what remains before spending more on head placement, HCF confirmation or smaller budgets.
- evidence: E-0194 r1009 A2F minus A2u +9.9 [7.8,12.2] by 8192 and +3.3 [1.9,4.8] at 16384, r1011 HCF minus HC +2.05 early and -0.24 late, r813 natural A2u deficit 13.1 reduced to 1.7 with a deadline, r959 step77.txt common-reader differential +9.8 but own-answer differential -1.5, r996 591 of 634 fit twice.
- test: Replay stored step 80 prefixes only where needed. Reserve answer space within 8192 total generated tokens, force the same close and answer opening, retain each plan's own codec, grade complete correct answers with paired item intervals over two seeds, then repeat the deciding contrast at 16384.; cost: Estimated 2–5 GPU-hours initially from step 65, subject to a one-chunk replay timing check.
- decide: If A2u is within two points of A2F and HC with lower bounds above -2, take the simple deadline and memory-preserving allocation. If A2F retains at least three points over A2u with its interval above zero and matches HC, use steps 83 and 84 to predict a 5 MB allocation. If HC retains a material lead, localize the remaining write-law deficit. If unresolved, add paired observations only for that contrast.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Test whether HX1017’s advantage survives a common deadline

**Finish steps 83 and 84, then compare HC, A2u and A2F with the same enforced answer deadline, using each plan’s own compressed state and answer generation.** Start with the items that fit within 16K, as the user requested. Make correctness within the total token budget the deciding outcome.

The project now has a credible explanation of why HX1017 works. It combines forgetting that helps reasoning finish with sufficiently little rounding damage to preserve progress and answer generation. The missing question is how much of that combination a good allocation actually needs once the decoder itself handles the deadline.

That question should come before testing HCF on more items or moving to 5 MB. It could simplify the solution considerably.

#### What changed in six hours

The most consequential result is a successful intervention on the mechanism, followed by a much smaller improvement over the incumbent.

| Plan | Correct by 8,192 | Correct by 16,384 |
|---|---:|---:|
| A2u, widths chosen to preserve memory | 72.6% | 90.5% |
| A2F, same widths with added forgetting while thinking | 82.6% | 93.8% |
| HC, HX1017 with compensation | 81.8% | 93.6% |
| HCF, HC with additional forgetting while thinking | 83.8% | 93.4% |
| A2P, published slowest-head intervention | 78.8% | 89.1% |

*634 development items, two seeds. E-0194 r1009 at 14:51 and r1011 at 15:27, `step80.txt`, `step80h.txt`.*

Adding forgetting to A2 buys **9.9 points [7.8, 12.2]** by 8,192 and **3.3 [1.9, 4.8]** at the cap. That is substantial causal evidence. The same intervention family on HX1017 buys only 2.05 [0.47, 3.63] early and −0.24 [−1.18, 0.71] at the cap. HX1017 already supplies much of what A2 lacks.

A2F against HC is +0.8 [−0.8, 2.4] early and +0.2 [−0.8, 1.3] late. Its development results support a practical alternative to the heuristic allocation. They establish neither superiority nor transfer to other budgets.

The published intervention deserves a more precise reading than its overall loss suggests. On maths it reaches 87.5% by 8,192 against HC’s 74.4%. On five- and six-house puzzles it reaches 36.0% against 44.3%, falling to 59.8% against 75.4% at the cap. The same intervention helps one task and seriously damages another. This is useful evidence against a universal prescription to shorten the longest memories (`step80h.txt`).

#### What the previous review’s direction established

The researcher adopted delivery curves and common-reader comparisons at 09:49 (`decisions.jsonl`). This was productive.

- **Delivery curves were built.** On the 132 harder development puzzles at 8,192, HC delivers 44.3%, SW 36.0%, A2u 34.5%, DB7u 18.2% and the FP16 state 43.2%. There is a real early deficit to explain, particularly for DB7u (`curve79.txt`).
- **The middle-layer intervention worked on the common-reader endpoint.** Across 264 hard puzzles, removing residual error in layers 8–15 improves F1u by 18.2 points and HC by 8.3. The differential is +9.8 [2.7, 17.0], sufficient to account for their observed 9.1-point gap (r959, 12:08).
- **The same intervention did not establish a gain in usable answers.** The differential in answers available to the reader is −2.3 [−8.0, 3.0], and in the plans’ own correct answers it is −1.5 [−9.5, 6.4]. The improvement mainly concerns timely completion. F1’s answer-writing failure remains consequential (`step77.txt`).
- **The hesitation hypothesis weakened.** Penalizing “Wait” recovered about 30% of the speed gain, while the reverse intervention removed about 1%. The achieved changes in hesitation frequency were partial. Ending this line without constructing a head price was reasonable (r955, 10:56).

The planned common-reader comparison over several deadlines, both tasks and all incumbent plans remains incomplete. Step 77 answered a narrower and worthwhile question. Step 80 then changed to actual answer delivery, but without a common enforced deadline. The combination of those two controls is still missing.

#### Why this is the next question

The strongest evidence comes from experiments that already put a deadline into the decoder.

- On 88 maths items, A2u trails SW by 13.1 points naturally. With both forced to answer at 14,336, the difference falls to 1.7 points. Of 38 A2u continuations that ran on, 34 already yielded the correct answer when prompted (E-0194 r813, December 24, 23:44).
- On 200 harder maths items, HC rises from 30.0% naturally to 67.0% with the deadline. SW reaches 69.0% (r848, December 25, 02:10).
- On 546 puzzles at 4,096, HC leads SW by 12.5 points in closing but only 2.6 in answers available. Maths at 8,192 gives both 53.5% available (r856, 02:56).

These results make an external deadline a serious competing explanation for the value of engineered forgetting. [s1’s budget forcing](https://arxiv.org/abs/2501.19393) already establishes forced termination as an available inference intervention. Its performance on this compressed recurrent model is the empirical question here.

There is now a particularly clean comparison. A2u and A2F use the same widths, and the added forgetting ends when answering begins. Their difference under a common deadline measures whether the extra forgetting improves the usefulness of the reasoning accumulated by that time, beyond its effect on voluntary stopping.

If that difference disappears, the project can explain a substantial part of HX1017’s success and derive a simpler solution from it. If it survives, the project has a much stronger reason to investigate exactly where forgetting belongs.

#### The cheapest decisive test

**First reuse the stored two-seed trajectories from step 80.** No new full-length generations should be necessary for the initial comparison.

1. Start with the original model’s 16K-fitting items. Use step 82’s independent-draw procedure for comparisons against the original. Show the harder puzzles separately. Report mixed and nonclosing items alongside them.
2. Fix an 8,192-token total generation budget. Reserve a common answer allowance for each task before inspecting scores. Use the same closing instruction and answer opening in all arms. Include that instruction and the answer itself in the budget.
3. Keep completed answers. For unfinished reasoning at the intervention point, replay the stored prefix through its own codec, force the close and generate the answer with its own state. Count malformed and unfinished answers as failures. Restore the relevant sampling and end-rule conditions.
4. Compare A2F versus A2u first, then each against HC. Include HCF as a secondary comparison if inexpensive. Report paired item intervals, averaging the two seeds within each item.
5. Repeat at the 16K budget only for the comparison that changes the decision. Record actual cached lengths including prompts and answers. Keep computed bytes distinct from measured peak memory.

The initial cost should be approximately **2–5 GPU-hours**, extrapolating from step 65’s 1.5 GPU-hour budget and the additional arms and seeds. Prefix replay may cost more. Check one chunk before committing the rest.

I would freeze the following reading before scoring.

- **A2u is within two points of both A2F and HC under the deadline**, with paired lower bounds above −2. Prefer the memory-preserving allocation and explicit deadline. Treat the large natural advantage of forgetting as a remedy for stopping. Carry that simpler solution into the next budget test.
- **A2F still beats A2u by at least three points with its interval above zero and remains within two points of HC.** Forgetting contributes to useful reasoning under a common budget. Take the placement evidence from step 84 and test the resulting allocation rule at 5 MB.
- **HC retains a material advantage over both.** Use step 83 to determine whether the remaining advantage can plausibly be bought by changing where precision is spent. If the all-layer repair has little room, investigate the other differences in the write law before building another noise objective.
- **Intervals remain too wide.** Buy the additional paired observations for the unresolved contrast. Do not promote a development winner using the point estimate alone.

A forced answer can itself disturb reasoning or formatting. The interpretation is therefore the value of each allocation under an available decoding policy. It does not establish the exact instant when the model internally discovered the solution.

#### How the last three days change the recommendation

On December 22, Q9 roughly halved forced-window KL while losing 1.7 points [−4.1, 0.6] to HX1017. The asymmetric cap failures already identified the weakness of local fidelity as an allocation objective (`decisions.jsonl`, December 22, 16:56).

On December 23, the investigation moved through later writes, rounding and the separation of matrix shrinkage from other errors. The decision at 21:50 explicitly asked whether saved handovers contained correct answers. That was the beginning of the distinction now supported experimentally.

On December 24, the selective-forgetting experiments showed that a small subset of heads could change the likelihood of closing without the general damage caused by indiscriminate shortening. The real switch subsequently reached 92.4% on development items (r765). On the separate 746-item evaluation it matched deployed HX1017, +0.54 [−1.34, 2.41], while trailing equally compensated HC by 1.74 [−3.89, 0.40] (r853, December 25, 01:49).

Today’s results finally show that the forgetting intervention can be separated from width selection and can recover actual correct answers at fixed widths. This is substantially better evidence than another successful fit to HX1017’s head choices.

**The limiting factor is now the choice of counterfactual.** The project generates and tests ideas quickly. It repeatedly measures how to repair natural completion before establishing how much advantage remains over an available decoding remedy. This makes a mechanism that explains the incumbent appear to require a particular new allocation, even when a simpler combination may suffice.

The original-model comparison reinforces the point. Of 634 items, 591 closed in both original runs, 24 in one and 19 in neither. On puzzles selected by closure in one original run and evaluated on the other, HC is only 0.6 points behind at 16K and 2.0 behind at 8K (r996, 14:46). The shorter class offers little room for a large final-accuracy improvement. The credible prize is retaining accuracy at a smaller actual budget.

#### Continuing versus the strongest alternative

**Continue steps 83 and 84.** Their controls are useful. Step 83 asks whether the location of residual noise matters after forgetting is supplied. Step 84 asks whether the forgetting vector matters beyond its dose within layer and memory classes. Neither requires changing the proposed deadline comparison. Neither alone establishes the need for forgetting under a deadline.

Step 84’s two permutations retain 75 and 87 of the 187 original heads. Its negative result would support those matched alternatives within the tested tolerance, with limited evidence about arbitrary head choices. Step 83’s outside-layer control removes somewhat more slow-head residual energy. Interpret its location contrast with that asymmetry in view (`plan.md`, amendments at 15:13 and 15:32).

**Testing HCF immediately is less valuable.** Its two-point early gain is encouraging, especially the +5.68 [1.13, 10.61] on large puzzles. It retains the heuristic widths whose success the user wants explained. Moreover, the 746-item set has already influenced the investigation through r853, r848, r856 and step 77. It can support a predeclared replication of HCF on previously untested generations, but the items are no longer untouched evidence for the broader research strategy. Preserve genuinely independent items for the eventual method claim.

**The strongest unmeasured alternative is an allocation that depends on the memory budget, with forgetting supplied separately.** At 5 MB, the cost of preserving every memory may become large enough that selective precision becomes decisive. The cheapest observation that would move me directly there is a positive step 83 location contrast accompanied by a substantial all-layer ceiling and a surviving A2F advantage under the common deadline. That combination would justify a prospective prediction about which heads deserve scarce bits, followed by one real 5 MB allocation comparison.

The longer-term joint state and KV problem remains important. E-0193 r27 recovered 11.6 of 14.9 points lost to KV narrowing by removing the gain error. But the user explicitly ordered the state explanation and derived solution first, and most recently requested the shorter class first (`process/goal_sources.md`, December 24, 04:05 and December 25, 12:58). Keep that order. The current evidence does not yet establish an equal-measured-peak joint improvement.

I reviewed the records and stored score tables through the 15:32 entry. Steps 83 and 84 were still pending in those records. No project code was run and no files were changed.


## The researcher's choice
{"review": "process/review/1225-1545", "time": "2026-12-25 15:48", "chosen": "both", "why": "D2 first: a deadline is published and was worth more than the map on maths (r813, r848), so what forgetting adds under one enforced 8,192 budget decides whether the cause gives a method or only a stopping remedy; reuses step 80 texts, cheap. D1: read step 83 in tokens and bytes, and only if it shows room, test layers 8-15 at 6 bits at equal computed peak in place of the 5 MB test; A2F non-inferiority registered beside HCF in any fresh run", "test": "steps 83 and 84 finish; step 85: HC, HCF, A2F, A2u, A2P under one enforced 8,192-token deadline with their own codecs, two seeds, 634 items, A2F - A2u first; then step 0 of D1 from step 83"}
