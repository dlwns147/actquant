# Research review 1228-0945

## Recommendation

**Let step 199 (ours with and without the write correction, r3057 to r3062) finish, and beside it measure the one row the new table lacks: W4 weights with nothing compressed, on the same items, seeds and target lengths.** Then read every arm as tokens-to-finish against that row, not only as right answers.

**Why this is the next step.** In every step 179 arm, texts that end are 96 to 100 % right; all the lost accuracy is texts that do not end (`read179b50_XYZNG.txt`, log 07:11, 07:40). So the table measures output length under a cap, and nothing on file says how much of that length the compression causes.

- **An older record says much of it may not be compression at all.** On items the original closed by 16K, W4 weights with an FP16 state closed only 68.1 % (log.md:1641), and W4 alone cost 12 points of finishing (log.md:561). The class items were picked because the original ends them in one draw (plan.md Settings; c148).
- **At .60 N4 our arm never fills the memory**, yet 24.8 % of texts run past the target length (r3047). If the uncompressed W4 row misses about as many, X is already at the ceiling there.
- **The same row decides what the forgetting result means.** Forgetting gave R +24 to +34 points and took PM-KVQ from 52.5 to 83.8 at N16 (r2904, r2905, r2976). It also helps the unquantized state (step 37), so it may be an edit of the base model, not a repair of compression.

**What this gives the user's question** (08:41 to 09:44: a problem of the joint setting and its solution, not a mix). The candidate problem is already on file, measured but unused:

- **A state head's error is paid twice under a shared cap**: once as token damage, once as extra tokens that must be bought as KV from the same memory.
- **The second payment is as large as the first.** Equal-byte state plans differ by up to 1,393 tokens, 6.4 MB of 2-bit KV against 7.6 MB freed by the whole state drop (step 192, `len192.txt`).
- **No published score prices it, and ours does not either.** GGA+PW's cost in our queue gives the same order (.97 to .99, step 191).

Step 199 can show whether the write correction is the solution to that problem, but only if length is read. Its frozen reading has right answers and the reach split; add, before output lands, paired tokens on texts both arms end and the not-ended share. The reader already prints both.

**Decide.**
- **Reference ends at least 95 % and X − O shows shorter texts with the lower end of right answers above 0:** the claim is "lowering a state head lengthens the output, length is memory, holding the write law through each width change removes it". That is the user's 09:44 wording, with a mechanism.
- **Reference itself misses about what X misses at .60:** compression damage is small there and the table shows reach only. State the contribution as releasing state bytes (X − N +36.2, +23.5, +13.0 at .50), and report forgetting as a base-model edit in all rows or none.
- **X − O holds 0:** the write correction is not the contribution inside our method. The pairs on file already lean that way (C − N −2.5 [−7.8, 2.8] at 8 bit; D against G 2.0 against 1.2 at 2 bit). The only lever on file that moves length is then retention; put arm K to the user once (KL-derived, zero at 8 and 6 bit, smoke passed r3028).

**Against continuing unchanged.** X − O alone gives a number in points with no ceiling, and its forecast (+6, +10, +10) comes from static plans.

**Strongest unmeasured alternative: retention chosen per head by whole-text KL (arm K).** The user paused it at 08:57. The cheapest observation is the reference row itself: if the reference misses as much as X, K would be editing the base model and is not worth buying as a compression method.

## Progress

**Six hours.**
- **A table at the new caps, nothing added, now exists.** X against PM-KVQ on a plain 8-bit state: +36.2, +23.5, +13.0 at .50 (N4, N8, N16); +24.5 at .60 N4; +3.8 [−1.8, 9.3] at .60 N8, open. GGA+PW and 2611.38968 are far below. N16 .60 is pending.
- **The lead is reach.** At PM-KVQ's own length limit it is −1.0 at N4 and +6.2 at N8 (r3017, r3019), and Z has nearly all of it (p99).
- **Six candidate terms for the criterion were tested and none changed held-out damage by 3 %**: decay price, forgetting per head and width, ramp, age, text-own price, cross terms (steps 181, 186, 196, 198, 197, 197b).
- **Stepwise against at-once is open**: X − Z averages +4.5 [1.8, 7.2] over three lengths, post hoc.
- **Engine**: fused state write, same bits, 1.81 times faster (r2832).

**Last direction (D1 D2 D3).**
- The kernel gate was met.
- The reach split was done and changed the reading.
- The measured damage of the queue on fresh texts (step 182) passed its smoke (r2891); I found no result of its main parts. The menu limit was removed by argument at 07:50 (arm X), not by that test.

**Three days and root cause.** The arc went from the forgetting law, to a joint win, to a per-head queue, to finding that reach and ending carry the accuracy. The stall has one cause: every idea is judged by first-order KL on fixed texts, which cannot see length, while accuracy is almost only length. Bytes-to-finish was found at 07:25 and set aside as not computable before generation; it does not need to be a score to be the problem statement.

## Work bought twice

These share one cause: settings inherited in constants and drivers, listed nowhere. `settings.json` and `setcheck.py` (08:30) end it for specs. The one remaining change is to have the check also read each driver's forgetting constants, PW and menu file.

- **2611.38968 ran without PW**; every row was withdrawn (about 12 GPU-h by the logged run lengths).
- **Added forgetting was hidden in U8a and U8h**; all R, Q, P and M rows became side rows (tens of GPU-h; I did not sum them).
- **The served-menu leftover**: Y was rerun as X (about 8 GPU-h, +1 to +2 points).

## Uncertainties

- I found no uncompressed W4 row under step 179 settings; if one exists, use it and skip the run.
- The 68.1 % figure is from other items and a 16K cap.
- I made no literature search and did not open the cited arXiv papers; the recommendation rests on the project's records.
- I ran no code and wrote nothing.

```review
direction: {next: "Let step 199 (X against O) finish with paired length added to its reading, and run the reference row (W4 weights, BF16 KV, unquantized state, nothing added) on the same items, seeds and target lengths at N4 and N8, then N16; read every arm as tokens-to-finish against it", why: "Ended texts are 96 to 100 % right in every arm, so the table measures length under a cap; no row says how much of that length compression causes, and an older record says W4 alone leaves a third of such items unfinished; the same row decides whether 'state error is paid twice, as damage and as KV for extra tokens' is the joint-setting problem the user asks for and whether forgetting is a repair or a base-model edit", evidence: "log.md:1641 (W4 + FP16 state closes 68.1 % of items the original closed), log.md:561; r3047 X .60 N4 never fills memory, 24.8 % past target; step 192 len192.txt 1,393 tokens = 6.4 MB vs 7.6 MB freed; step 191 GGA score same order .97-.99; r2904/r2905/r2976 forgetting +24 to +34, PM-KVQ 52.5 -> 83.8; C - N -2.5 [-7.8, 2.8]; read179b50_XYZNG.txt", test: "Reference against X and O on the same item-seeds: share ended by the target length, and paired tokens on texts both end", cost: "about 5 to 6 GPU-h for N4 and N8 two seeds, 4 to 6 more for N16; the length reading of step 199 is free", decide: "if the reference ends at least 95 % and X - O has shorter texts with the lower end of right answers above 0 then claim: lowering state lengthens output, length is memory, the write law held through each width change removes it; otherwise (reference misses about what X misses) state the contribution as released state bytes and treat forgetting as a base-model edit in all rows or none; if X - O holds 0, put KL-derived retention (arm K) to the user once"}
blockers: []
```
