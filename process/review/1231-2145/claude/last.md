# Research review 1231-1545 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-31 15:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1231-1545 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>" [--for <the investigation that owes it>]` (one answer per review, the root decisions.jsonl; it puts the test and each open blocker into `lab.py owe` itself: add there only what else you take). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Make the 8-bit state store the main line: read step 345 (waiting writes in FP8 against matrix codes, INT8 writes at equal bytes), repair the part that carries the KL, then run the same arms on Nemotron, Tiny-R and Qwen. No further score, search or head-choice answers work until then.
- why: The score is at the ceiling of single-cut prices and all cuts together make 29 % of the queue's KL on Falcon-H1R; the 8-bit state with nothing cut makes about two thirds, an error that does not shrink with bits. It is the largest measured lever and it is contribution 2.
- evidence: read338.txt: start .708 [.481, .797], state cuts .166, KV cuts .121; read341.txt: state 8 bit .948 [.921, .967] of the start, E8 19 to 353 nats against Z8 1.6 to 8.6 on natural texts; r4386: M2 / SP .980 [.915, 1.019]; r4383: KV price rank .994 to .997; r4334: W - G +0.41 [-0.50, 1.32]; r4369: SP - G2 -5.5 [-13.8, 2.8]; p173: uncut - G +1.63 [0.73, 2.50]; log 12-27 00:20 (FP8 queue, 1.5 % of readout)
- test: Step 345 as frozen in mk345.py: Qo / E8 and E8w / E8 name the part; SPi / SP <= .90 with the interval below 1 names the repair; cost: Step 345 is running (8 x 0.6 GPU-h budgeted); the same arms on three more models up to about 5 GPU-h each at that budget; a 12 / 16-bit matrix arm about 5 GPU-h if needed
- decide: If the writes carry it and INT8 repairs the queue then prior check, the three other hybrids, the same format for the rivals, and Qwen counters as the answers readout if Qwen shares it; if the matrix codes carry it then 12 and 16 bit and an unclipped scale in one KL run, and ask the user about a start above 8 bit if only more bits remove it; otherwise 8 bit rounded at every write against fold once in 9. Owed 25 waits for the repaired store.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Research review 1231-1545 (blind reviewer: claude)

#### Recommendation

**Continue the course started at 15:35 and make it the main line: find what in the 8-bit state store makes the KL on Falcon-H1R-7B, repair it at equal bytes, and carry the repair to the other three hybrids before any further score, search or head-choice answers work.** This is contribution 2 (a state quantization method for hybrids in general), and it is now the largest measured lever on file.

**Why this and not the score.** Today's tests closed the score question from both sides and opened the store question:

| Part of our queue | What today showed | Source |
|---|---|---|
| Head score (stored-path price, SP) | A queue ordered by measured one-cut KL gives .980 [.915, 1.019] of SP's KL; SP is at the ceiling of single-cut prices. | step 333, r4386 |
| KV price | Rank .994 to .997 against measured cuts; a queue on measured prices has the same order. | step 337, r4383 |
| Head choice in answers | W − G +0.41 [−0.50, 1.32] on Qwen counters; SP − G2 −5.5 [−13.8, 2.8] on H1R puzzles, where a 3-point effect needs about 22 seeds a side. | r4334, r4369, r4377 |
| All cuts together | 29 % of the queue's KL on H1R; +1.63 [0.73, 2.50] right lines on 200 Qwen counter texts. | read338.txt, p173 |
| Starting codes, nothing cut | 71 % of the queue's KL on H1R (79 % without the counters); the 8-bit state alone is 95 % of that. | read338.txt, read341.txt |

On the six natural H1R texts, the 8-bit state with nothing cut costs 19 to 353 nats over about 8K tokens. KV at 8 bit costs 1.6 to 8.6 on the same texts, so the state store is 12 to 41 times worse (read341.txt, rows E8 and Z8). Lowering every state head from 8 bit onward adds less than the 8-bit store itself. An error that does not shrink with bits is not rounding of the matrix; it points to the format.

**The test is already running and is the right one.** Step 345 (r4433 to r4440, mk345.py) is a 2 × 2 of matrix codes against the eight waiting writes, which are kept in FP8 (up to 6 % off a value at any matrix width). It adds an INT8 write format at the same bytes in the real queue. I have no blocker against it.

**What each outcome changes.**

| Step 345 reads | Next |
|---|---|
| Writes carry it (Qo / E8 ≥ .5) and INT8 repairs the queue (SPi / SP ≤ .90, interval below 1) | Run the prior check. Run the same four arms on Nemotron, Tiny-R and Qwen (KL, 8 texts each). Give the rivals the same write format as an arm, so the gain is credited to the codec. Retake the 6-bit price level once. |
| Matrix codes carry it (E8w / E8 ≥ .5) | One KL run with the matrix at 12 and 16 bit under the same scale rule, and at 8 bit with a scale that clips nothing. If 16 bit does not remove it, the scale rule or clipping is the cause; Q-Mamba reports outlier states and channels on Mamba-2 and uses separate scales. If it does, ask the user whether the state may start above 8 bit while the cap is not full. |
| Neither or both | 8-bit state rounded at every write against fold once in 9. The fold gate of step 322 (a) was read at 6 and 4 bit only. |

**Answers readout.** Use Qwen counters only, and only if Qwen shares the cause; step 344 (r4428 to r4432) is measuring the starting codes there. On H1R puzzles no arm is below the uncompressed model beyond sampling (SP 71.6, G2 77.1, four uncompressed samples 70.6 to 78.9), so a codec gain cannot show there.

**Against the strongest alternative nobody has measured.** That is owed 25: prices of cuts taken from an already lowered prefix, reopened by p173. Its prize is bounded by what all cuts cost (29 % of KL on H1R, about 1.6 lines on Qwen counters), and 80 real queues on Qwen found no better order (step 294). The cheapest observation is about 50 disputed cuts from one lowered prefix on H1R, 0.5 to 1 GPU-h. I would not buy it before the store is repaired, because the repair changes the base every such price is taken from.

**What to stop.** No more answers tests of head choice, including the shared-prefix fork (owed 33), until a setting has a measured loss to recover. No new price forms.

#### Progress

**Six hours (09:45 to 15:45).** The last choice (D1 D2 D3) was carried out in full and both of its tests were read.

- **Falcon-H1R on clean prices:** SP / G2 .709 [.645, .746], 8 of 8 texts, and against PM-KVQ on GGA+PW .53 to .65 (r4340). The price level holds at 6, 4 and 3 bit (r4335). The "3 to 20 × too high" finding was the wrong forward pass alone.
- **Head choice in answers on Qwen counters:** a tie, and KL ties there too (1.001 [.905, 1.135], r4351). KL was not a wrong verdict.
- **Head choice against width mix:** both carry; head choice alone is .904 [.857, .988] at our counts and .818 at GGA's (step 334, r4361).
- **Present method against settled rivals on counters:** G 48.0 against the best rival 43.2, +4.9 [2.2, 7.4] (r4404). The write rule differs, so this is not credited to allocation alone.
- **Tiny-R:** a tie on the tasks it was priced on (1.008), a loss on counters outside its calibration (r4276, post hoc).

**Three days.** 12-28 and 12-29 built the one queue and showed gradual lowering beats fixed plans. 12-30 closed the search over orders and found the fold-once write rule. 12-31 took the method to three other hybrids, found the stored-path price, proved it is at its ceiling, and found the store's error at the top of the menu.

**What the last direction left open.** The score has no answer evidence on any model, and today shows why: at the .50 cap the whole method sits within about 2 lines of exact on Qwen counters (+2.06 [0.43, 3.67], r4413) and within sampling on H1R puzzles.

**Root cause of the stall.** Every KL table on the Mamba-2 hybrids since 02:4x compared arms that all carried the same starting codes, and no table held the uncut row. Two thirds of the KL was therefore invisible for about twelve hours while work went into the 29 % that cuts make. The first exact-against-uncut row on a hybrid is step 338 at 14:49.

This answers the user's question of 05:06, "그니까 왜 아직도 점수에 기존 방법보다 더나은 방법을 못찾는 거지?": a better score was found in KL, it is at its ceiling, and what remains is not in the score.

#### Records missed, work bought twice, GPU time

- **The uncut row was never a standing arm.** The notebook recorded on 12-27 00:20 that the kernel reads its write queue after FP8 rounding (1.5 % of the readout), and it was never priced as a cost. One change: every queue table carries the uncut row (state 8 bit, KV 4 bit) beside exact, so the start's share is always on the page.
- **H1R answers bought without power.** Room arms, SP and G2, and three more uncompressed samples (r4352 to r4354, r4369, r4370, r4376 to r4379) were budgeted at about 9 GPU-h. They ended at "22 seeds a side". The ±8 interval on 102 Nemotron puzzles (r4216) and the researcher's own 09:52 choice text already said so. It could happen because the room gate is a point rule (≥ 3) with no interval. One change: two uncompressed samples first, and compressed arms only if their flip rate is below the effect sought.
- **Verdict frozen on one set.** Step 336's "cuts under 1.9" (14:16) was corrected at 14:59 by p173 from step 305b, which was on file; round i25 was asked on the wrong premise. The pooled read (pool343.py) now exists; keep it in the read script.
- **Step 331 redone as step 334** (about 2.8 GPU-h budgeted): the arms mixed the price with the hand-out rule, caught by p170. The reading stood in kind.
- **09:57 host memory:** eight price passes at 35 GB each filled gs14; five parts were rerun, minutes lost, rule set.
- **GPU use.** gpu_use.txt shows 160 gs14 card-hours in 24 h at 65 % mean utilization, 25 % slow, with no slow spell listed after 09:03; 146 runs were not seen. The 15:45 measurement answers the user's 15:43 question: one Python thread, 361 s of prompt reading at 0 % GPU per arm, and cuts row by row (4.45 steps a second against 14.6). The cure (step 346, prompt cache and batched cuts) is being built.

#### Uncertainties

- Step 345 may be read before this review is. My forecast is that the waiting writes carry it; that is a forecast.
- The store finding is KL on 8 given texts of one model. The two counter texts behave the other way (start share .076).
- Qwen's share (.264) used another reference (p173); a cause shared across models is not shown.
- I did not check whether the prices already include the write error.
- For Q-Mamba I opened the abstract page only; Quamba2 I know from the search summary only.
- I ran no code and wrote nothing.

Sources: [Q-Mamba, ACL Findings 2025](https://aclanthology.org/2025.findings-acl.551/), [Quamba2, arXiv 2503.22879](https://arxiv.org/abs/2503.22879v3)

## D2 (direction)
- next: Finish running Steps 344 and 345 (~30 min), then follow Step 345's root cause (FP8 waiting writes vs 8-bit matrix codec) into an equal-byte state-codec fix (Contribution 2) tested across Falcon-H1R-7B, Nemotron-3-Nano-4B, and Qwen3.5-4B under matched exact references (owed #34), while landing step 346 (prompt cache + batched cuts) and equal-measured-peak closure (owed #2, #12, #13) in the bounded engine side line.
- why: Contribution 1's single-cut prices are now at their measured FP32 KL ceiling on both state (M2/SP 0.980, MJ/SP 0.999) and KV (rank 0.994-0.997), whereas Step 341 just revealed that the 8-bit starting state alone causes 94.8% of starting-code KL (~67% of the entire 8K .50 compressed queue's KL) on Falcon-H1R-7B. Fixing that equal-byte state-codec bottleneck is the highest-leverage path to a general Contribution 2.
- evidence: E-0194/code/read333.txt (r4386: M2/SP 0.980, MJ/SP 0.999), read337.txt (r4383: KV rank 0.994-0.997), read338.txt (r4398: start share 0.708, state cuts 0.166, KV cuts 0.121, interaction 0.005), read341.txt (r4419: state 8-bit share 0.948 [0.921, 0.967]), read339b.txt (r4413: EE-G +2.06 [0.43, 3.67], EE-C8 +1.20 [-0.72, 3.18]), log.md 15:45 (step 346 CPU bottleneck).
- test: Read Step 345 (Qo vs E8w, SPi/SP on H1R) and Step 344 (200-text pooled EE-C8 and C8-G on Qwen counters). Branch immediately: if Qo/E8 >= 0.5 and SPi/SP <= 0.90, test INT8 vs FP8 waiting writes in 8K .50 queues on Nemotron and Qwen (KL with matched exact-KV reference + 100 Qwen counters on step 346); if E8w/E8 >= 0.5, run a 1-text codec-scale diagnostic on H1R and test the top equal-byte hardware-friendly matrix codec fix across H1R, Nemotron, and Qwen.; cost: ~3-4 GPU-h after Steps 344 and 345 complete (~1.5-2.5 GPU-h cross-hybrid KL + ~1-1.5 GPU-h Qwen counters on step 346), fitting easily in the six-hour window.
- decide: If the equal-byte state-codec fix cuts real-queue KL <= 0.90 (CI < 1) on at least two of three hybrids and gains >= +1.5 right lines on Qwen counters (or preserves/improves H1R puzzles), lock it as Contribution 2 (after prior check) and close D1 with equal measured peak (owed #2, #12, #13) and owed #1/#22; if the 8-bit floor is H1R-only and Step 344 shows Qwen C8-G >= 1.9 while EE-C8 < 1.9, pivot to conditional cut damage (owed #25) and the coupled-prefix SP vs G2 fork (owed #33); otherwise freeze SP + fill + best codec and finish equal-measured-peak closure.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Let Steps 344 and 345 finish (~30 min left), then follow Step 345’s root cause into an equal-byte state-codec fix (Contribution 2) tested across Falcon-H1R-7B, Nemotron-3-Nano-4B, and Qwen3.5-4B—while landing the engine utilization fix (`step 346`) and equal-measured-peak closure (`owed #2, #12, #13`) in the bounded side line.**

#### Why this is the strongest direction for the next six hours
1. **Contribution 1’s single-unit price is now empirically at its ceiling.**
   - On Falcon-H1R-7B (8K .50), clean stored-path pricing (`SP`) beats GGA+PW’s head cost by 29% KL (`SP / G2 = 0.709 [0.645, 0.746]`, 8/8 texts, `r4340`, [read328q_h1r7_a50.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read328q_h1r7_a50.txt)) and matches the **measured FP32 single-head KL oracle** to within 0.1–2.0% (`M2 / SP = 0.980 [0.915, 1.019]`, `MJ / SP = 0.999 [0.973, 1.017]`, `r4386`, [read333.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read333.txt)).
   - On the KV side, `step 337` (`r4383`, [read337.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read337.txt)) confirmed our KV price matches measured FP32 single-unit KV KL (`rank 0.994–0.997`, `increment rank 0.991–0.994`, identical KV queue `0.993`). Further tweaks to single-cut scores have almost no remaining upside.
2. **Step 341 just exposed a massive, unexploited bottleneck in Contribution 2 (the state codec itself).**
   - On Falcon-H1R-7B 8K .50, starting codes alone (`C8`: 8-bit state + 4-bit KV, zero cuts) generate **`70.8% [48.1%, 79.7%]`** of the entire compressed queue’s KL (`78.7%` on puzzles/KOR/math), versus `16.6%` for all state cuts, `12.1%` for all KV cuts, and `0.5%` for interaction (`r4398`, [read338.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read338.txt)).
   - Splitting `C8` at `15:35` (`step 341`, `r4419`, [read341.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read341.txt)) proved that **8-bit state alone (`E8`) accounts for `94.8% [92.1%, 96.7%]` of starting-code KL (~67% of the entire queue’s KL)**—4× larger than all state bit-cuts combined.
   - Contribution 2 (“an effective quantization method for the state under dynamic mixed precision”) currently has **no general, novel win** (`fill` is partly published in PACE/LeapQuant; key-axis Hadamard rotation `rcH` is published in LinQuant/LoReS and hurts Qwen `2.24×`, Tiny-R `1.41×`, and H1R `1.07×`; `(bits, slots)` was retired for content at `+0.05`). Fixing the mechanism behind the `67%` 8-bit state floor at equal bytes is the highest-leverage path to a genuinely general, hardware-friendly Contribution 2.
3. **The user’s 15:43 throughput question aligns with closing D1’s acceptance bar.**
   - `step 346` (prompt cache + batched layer cuts, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L7167)) removes the 361 s/arm single-threaded prefill stall (0% GPU) and 1,640 s/run cut stall. Landing it first makes every subsequent answer run 2–3× faster and clears the deck for **physical memory reuse and equal-measured-peak verification** (`owed #2, #12, #13`), which is still missing on `G` and on every non-Qwen hybrid.

#### Cheapest decisive test (~3–4 GPU-h after Steps 344 and 345 finish at ~16:12)
1. **Read running Steps 345 (`r4433–r4440`) and 344 (`r4428–r4432`):**
   - Step 345 ([mk345.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk345.py)) isolates whether H1R’s `E8` KL comes from **FP8 waiting writes (`Qo`)** or the **8-bit matrix codec (`E8w`)** and tests equal-byte **INT8 waiting writes (`E8i`, `SPi`)**.
   - Step 344 ([mk344.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk344.py)) pools 200 new Qwen counter texts to settle whether starting codes (`EE - C8`) or cuts (`C8 - G`) clear the `1.9`-line bar.
2. **Cross-hybrid codec verification (~2–3 GPU-h, branched directly on Step 345):**
   - **If `Qo / E8 >= 0.5` and `SPi / SP <= 0.90` (FP8 waiting writes carry the floor and INT8 writes fix it):** immediately test INT8 vs FP8 waiting writes at equal bytes in real 8K .50 queues on **Nemotron-3-Nano-4B** and **Qwen3.5-4B** (KL with matched exact-KV reference per `owed #34`, plus 100 Qwen counters at .50 once `step 346` lands).
   - **If `E8w / E8 >= 0.5` (8-bit matrix codec carries the floor):** run a 1-text (~0.1 GPU-h) diagnostic comparing GGA’s heuristic `sqrt(mean |x|)` row scale (`hyb322c.py:18`) against optimal/per-group max scaling and outlier-channel structure, then test the best equal-byte, hardware-friendly codec fix in 8K .50 queues across **H1R, Nemotron, and Qwen**.
   - **If `Qo / E8 >= 0.5` but `SPi / SP > 0.90` (uniform INT8 hurts outliers in `u`/`B`):** test block-scaled or clipped INT8/FP8 waiting writes at equal bytes on H1R before porting.
3. **Side line (bounded, parallel):** Verify `step 346` bit-identity and speedup on Qwen, then measure physical peak memory (`owed #2, #12, #13`) for `G` vs PM-KVQ and add pooled reuse to `eng323` on H1R.

#### What each outcome changes
- **Codec fix cuts real-queue KL `<= 0.90` (CI < 1) on >= 2 of 3 hybrids (H1R, Nemotron, Qwen) and gains `>= +1.5` right lines on Qwen counters (or preserves/improves H1R puzzles):** adopt as **Contribution 2** (after prior-work check), combine with `SP` + `fill`, and move straight to D1 equal-measured-peak closure and `owed #1/#22`.
- **H1R’s `67%` 8-bit floor is H1R-specific (matched `owed #34` share small on Nemotron/Qwen) and Step 344 shows Qwen’s `C8 - G >= 1.9` while `EE - C8 < 1.9`:** pivot to **conditional cut damage from a lowered prefix (`owed #25`)** and run the **coupled-prefix fork (`owed #33`)** on H1R puzzles.
- **Neither starting codes nor cuts recover `>= 1.9` lines on 200 Qwen counters and the H1R codec fix does not move answers:** stop searching for further KL/codec levers, freeze `SP` + `fill` + best codec, and dedicate the remaining window to **D1 acceptance closure** (equal measured peak, `owed #1` rivals under `fill`, and reading QBitDelta `owed #22`).

#### Comparison with continuing and the strongest unmeasured alternative
- **Vs. continuing the current course:** Letting Steps 344 and 345 finish *is* step 1 of this plan. The change is what comes immediately at `16:15`: do not buy more Qwen counter seeds or single-cut score variants, and do not leave H1R’s `E8` as a single-model KL finding—immediately test cross-hybrid generality of the Step 345 root cause under matched references (`owed #34`).
- **Strongest unmeasured alternative — Coupled-prefix fork of `SP` vs `G2` on Falcon-H1R-7B puzzles (`owed #33`):** Contribution 1 still has **zero** answer-level win of `SP` over `G2` on any model. Step 328’s `-5.5 [-13.8, 2.8]` (`r4369`) was uninformative because `SP` and `G2` diverged at median token `1,221` (4,673 tokens *before* their first differing cut at `5,894`) due to batch floating-point arithmetic, and independent sampling needs `22.4` seeds/side (`step 335`, [read335.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read335.txt)).
  - *Cheapest observation that could change this recommendation:* Fork `SP` and `G2` from the exact same prefix just before their first differing cut with coupled RNG draws (plus an identical duplicate control) on the `105` held-out H1R puzzles (~1.5–2 GPU-h). If `SP - G2 >= +3` points (CI > 0), Contribution 1 gets its first cross-architecture answer win and shifts priority to equal-measured-peak closure on H1R. I rank it second behind Step 345’s codec follow-up because `SP` (`71.6%`) is already within `0–3` points of uncompressed `U` (`70.6–74.5%`, `r4377`), leaving limited room to separate `SP` from `G2` there.

---

#### Progress

#### Last six hours (`09:45` → `15:45`) and what the `1231-0945` choice established
The researcher executed every piece of the `1231-0945` choice (`D1 D2 D3`) cleanly and resolved all three blockers (`B1–B3`):

| Step / Line | Runs & Files | Result | What it established / left open |
|---|---|---|---|
| **H1R parity & clean KL (`B1–B3`, `D1/D3`)** | `r4324–r4346`, `r4361–r4364` ([read328q_h1r7_a50.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read328q_h1r7_a50.txt), [read334.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read334.txt)) | Parity `1e-9` on H1R/Tiny-R/Nemotron; clean H1R level PASS (6/8/7 of 8 at 6/4/3 bit); **`SP / G2 = 0.709 [0.645, 0.746]`** (8/8); under one rule, head choice `0.904 / 0.818` and width mix `0.889 / 0.805` both carry. | **Established:** Stored-path price carries to Falcon-H1R-7B in KL (`-29%`), and earlier "3–20× too high" was purely the missing `embedding_multiplier`. |
| **Single-cut KL ceiling (`owed #28`)** | `r4356–r4395` ([read333.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read333.txt), [read337.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read337.txt)) | Measured FP32 single-head KL oracle vs `SP`: **`M2 / SP = 0.980 [0.915, 1.019]`**, **`MJ / SP = 0.999 [0.973, 1.017]`**. Measured KV KL: rank `0.994–0.997`, increment rank `0.991–0.994`, same KV queue (`0.993`). | **Established:** Both state and KV single-cut prices are at their empirical ceiling from exact. **Open:** conditional cuts from lowered prefix (`owed #25`). |
| **Head choice in answers (`D2` + H1R)** | `r4334`, `r4351`, `r4352–r4379` ([readw330.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/readw330.txt), [readan328_all.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/readan328_all.txt), [read335.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read335.txt)) | Qwen counters .50: `W - G = +0.41 [-0.50, 1.32]` (KL `W / G = 1.001`). H1R puzzles 16K .50: `SP 71.6` vs `G2 77.1` (`-5.5 [-13.8, 2.8]`), `U` 4 seeds `74.5` (`U - P4 = +4.6 [-4.1, 13.3]` truncated to P4’s reach); KOR closed (`-2.2`). | **Established:** Head order retired on Qwen counters; H1R independent-batch puzzles need `22.4` seeds/side and diverge at token `1,221` before cuts differ (`5,894`). **Never tested:** coupled-prefix fork (`owed #33`). |
| **Present method `G` vs PM-KVQ (`step 340/342`)** | `r4404–r4407` ([read340.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read340.txt)), `r4423–r4427` (finishing) | Qwen counters .50: `G 48.0` vs `N 39.9`, `A 36.6`, `H 43.2`, `I 42.7` (`G - H = +4.9 [2.2, 7.4]`, common lines `+3.7 [1.1, 6.2]`). | **Established:** `G` beats all four settled PM-KVQ rivals on content. **Open:** write-rule confound (`owed #1`), equal measured peak (`owed #2`). |
| **Attribution (`steps 336–341`, running `344–345`)** | `r4381–r4422` ([read336b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read336b.txt), [read338.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read338.txt), [read339b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read339b.txt), [read341.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/read341.txt)) | Qwen counters (in-engine): `EE - G = +2.06 [0.43, 3.67]`, `EE - C8 = +1.20 [-0.72, 3.18]` (Step 344 running 100 more texts). H1R 8K KL: starting codes `70.8%` of queue KL, and **8-bit state alone (`E8`) is `94.8% [92.1%, 96.7%]` of starting codes** (Step 345 running `Qo`/`E8w`/`E8i`/`SPi`). | **Established:** On H1R, the 8-bit starting state dominates total KL (`~67%`), not bit-cutting. **Open:** Step 345 cause (`Qo` vs `E8w`) and cross-hybrid generality (`owed #34`). |

#### Three-day context (`12-28` → `12-31`) and root cause of the stall
Over `12-28`–`12-30`, the project built the joint greedy queue, proved gradual lowering beats static and fixed-state PM-KVQ by large margins, exhausted 81 order variants on Qwen, and discovered periodic folding (`fill`). On `12-31`, generalizing to Mamba-2 hybrids produced `SP` (`-10%` to `-29%` KL over GGA+PW on three hybrids, matching the single-cut FP32 oracle), and attribution just revealed that the largest remaining KL loss on H1R sits in the 8-bit starting state codec rather than cut ordering.

**Root cause of where progress stalled:**
1. **Unmatched or underpowered answer instruments:** Independent-batch puzzle runs have `±8–10` pt intervals and diverge from batch arithmetic 4,600+ tokens before plans differ (`step 328/335`), while Qwen counter attributions initially compared against an out-of-engine vLLM reference (`U` stood `1.4–1.5` pts above in-engine exact `EE`, `read339b.txt`), obscuring whether content loss came from starting codes or cuts.
2. **Engine CPU bottleneck and deferred physical-peak closure:** Single-threaded prompt prefill and row-by-row cuts slowed every multi-arm answer test (`log.md` 15:45), while physical memory reuse (`owed #2, #12, #13`) remains unbuilt for `G` and `eng323`, blocking D1 acceptance claims.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

1. **Single-threaded prompt prefill and row-by-row cuts in Qwen answer runs (`gpu_use.txt`: 160.0 gs14 card-hours at 65% mean utilization, 25% slow; 8.4 Slurm card-hours at 79%):** Every answer arm re-prefilled the same 100 prompts one text at a time (361 s at 0% GPU) and ran bit cuts row-by-row (1,640 s in `G`, 4.45 vs 14.6 steps/s for PM-KVQ, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L7167)), costing ~10–15 card-hours across Steps 330, 336, 339, 340, 342, and 344.
   - *Why it could happen:* Multi-arm answer runs reused the single-arm engine loop without prompt-state caching or batched layer cuts.
   - *One change that ends it:* Ship `step 346` (prompt cache + batched layer cuts) and make it the default runner for all multi-arm answer experiments.
2. **Host RAM exhaustion on gs14 (`09:57`, `r4326–r4333`, ~0.5–1 GPU-h + ~15 min wall time lost):** Launching 8 H1R price passes simultaneously (~35 GB host RAM each) filled gs14’s 251 GB RAM and swap, killing 5 of 8 runs ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L7004)).
   - *Why it could happen:* `gs14c.sh` gates on GPU VRAM only, not host RAM × concurrency.
   - *One change that ends it:* Enforce a host-RAM budget (or per-model concurrency cap) in `gs14c.sh` before spawning.
3. **Unmatched references and mixed factorial rules (`steps 331, 336, 338, 341`, caught by [p170](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L7046), [p172.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p172.md), [p173.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p173.md); ~3–4 GPU-h of rework in `steps 334, 336b, 339`):** `step 331` mixed greedy hand-out with queue assignment (requiring `step 334`); `step 336` compared against vLLM `U` without an in-engine exact arm `EE`; `step 338/341` used exact KV while Qwen’s `26.4%` used KV4.
   - *Why it could happen:* Attribution and factorial specs did not enforce an in-engine exact reference arm and identical assignment rules across cells.
   - *One change that ends it:* Require every attribution spec (`mk*.py`) to include an in-engine exact arm with identical prompt handling and identical assignment rules across factors.
4. **Minor edge-case relaunches (`r4355` logits OOM, `r4409/r4411` all-exact batch missing prompt counter, < 0.5 GPU-h):** Smoke tests covered coded rows but not an all-exact batch. *One change:* Smoke-test every distinct arm type (including all-exact) on 1 wave before fanning out.

---

#### Material Uncertainties
- **Steps 344 and 345 are still running (ETA `16:12`):** We do not yet know whether H1R’s `94.8%` `E8` KL is caused by FP8 waiting writes (`Qo`) or the 8-bit matrix codec (`E8w`), nor whether 200-text pooled Qwen counters confirm `EE - C8 >= 1.9` or `C8 - G >= 1.9`.
- **Cross-hybrid generality of the `E8` floor is unmeasured (`owed #34`):** Matched exact-KV starting-code shares have not yet been measured on Nemotron-3-Nano-4B or Qwen3.5-4B.
- **Prior work on Contribution 1 (`owed #22`):** The full text of QBitDelta (`rs-12098009`, query- and retention-aware per-head bit allocation for Gated DeltaNet state checkpoints) is still unread and must be checked before claiming novelty for `SP`.
- **Physical peak memory (`owed #2, #12, #13`):** Equal measured peak has not yet been verified for `G` on Qwen or for any non-Qwen hybrid engine (`eng322d`/`eng323`).

## D3 (direction)
- next: Finish steps 344 and 345, then split the two buffered update factors and test whether stored-path replay can choose their representation under the same evolving state and KV budget.
- why: On Falcon-H1R the initial eight-bit state accounts for roughly two thirds of whole-queue KL, while substituting measured isolated-cut damage barely improves the current score. PACE already uses an INT8 buffer and finds sharply asymmetric sensitivity between its factors. The opportunity is to identify and allocate protection where it matters across hybrid architectures.
- evidence: E-0194 r4340 SP/G2 .709 [.645,.746], r4334 W-G +0.41 [-0.50,1.32] counter points, r4386 measured schedule/SP .999 [.973,1.017], r4398 initial codes .708 of KL, r4419 state .948 of initial KL, r4413 matched-engine starting cost +1.20 [-0.72,3.18]. PACE 2610.29545 Appendix D Table 5. code/mk345.py and code/meas317.py.
- test: Read the exact-write and exact-matrix controls in r4433-r4440. If writes matter, compare exact B alone, exact u alone and the four FP8/INT8 combinations under the unchanged gradual schedule. Transfer to Qwen and Nemotron, then compare a calibration-selected representation against the best uniform representation on fresh texts at equal bytes. Use coupled generation and measured peak for the answer comparison.; cost: Step 345 already budgeted at 4.8 GPU-hours. Approximately 3-5 additional GPU-hours for the batched Falcon factor comparison, followed by smaller cross-model checks. Run the engine timing and parity work in parallel.
- decide: If whole-queue KL falls at least 10% with the interval below one, establish which factor earns it and whether allocation beats uniform INT8 on fresh traces. If uniform INT8 accounts for the gain, adopt it as a rival and withhold a new-method claim. If the matrix dominates, test its codec at the initial width. If neither repair gives substantial recovery, prioritize equal-byte exchanges from already compressed prefixes under owed #25.

### D3: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish the current state-storage experiment, then test whether the precision of buffered writes should itself be part of the dynamic allocation.** This is the strongest opportunity for the next six hours.

The project has found a credible score for choosing which recurrent-state heads to compress. On Falcon-H1R, replacing that score with an expensive measurement of individual heads gives almost nothing back. Meanwhile, about two thirds of the prediction error of the entire joint allocation appears to come from storing the state **before any reduction in its nominal eight-bit width**.

That changes where to look for a contribution. The allocation currently decides how many bits the state matrix deserves while leaving the representation of incoming updates largely fixed. If those updates dominate the damage, the allocator is missing an important decision.

There is a relevant published result that makes the next experiment substantially stronger. [PACE, Appendix D, Table 5](https://arxiv.org/pdf/2610.29545) already uses an INT8 update buffer and reports an enormous difference between compressing its two factors. On Qwen3.5-4B, its four-bit key and BF16 value configuration scored 78.2 on IFEval, against 13.9 with the precisions reversed. The authors attribute part of this asymmetry to key normalization. [GGA+PW](https://arxiv.org/pdf/2610.39931) instead stores the recent writes as FP8 vector pairs.

Consequently, switching from FP8 to INT8 is a useful control with published precedent. The more promising contribution is discovering **which parts of an update require protection as the matrix and KV cache lose precision, and whether the stored-path score can make that decision across recurrent architectures.**

#### What changed in the last six hours

The previous review's two chosen tests are complete. They produced different answers to two important questions.

| Test | Result | What it establishes |
|---|---|---|
| Corrected Falcon-H1R, 8K, .50, stored-path score versus GGA head allocation | KL ratio .709 [.645, .746], eight of eight texts | The score transfers to Falcon after repairing the model computation. |
| Qwen3.5-4B counters, .50, GGA head order minus stored-path order | +0.41 percentage points [−0.50, 1.32] | The proposed score cannot deliver the targeted 1.5-point advantage here. |
| Falcon, measured individual state-head damage substituted for estimated damage | KL ratios .980 [.915, 1.019] and .999 [.973, 1.017] | More accurate individual measurements offer little demonstrated improvement on these schedules. |
| Falcon, measured individual KV damage | Rank correlations .994–.997 | The existing KV estimates are already very good for isolated cuts. |

Sources are `E-0194/log.md`, r4334, r4340, r4386 and r4383, and the 09:52 decision in `last.md`.

The Falcon repair was consequential. The missing embedding multiplier was restored, agreement reached approximately \(10^{-9}\) KL, the affected estimates were regenerated, and the original answer arms were withdrawn. The earlier explanation involving large gradient errors at ordinary widths was also withdrawn. At six, four and three bits the corrected estimates satisfy the project's magnitude test. Two-bit estimates still have a serious upper-tail problem, particularly for the most expensive heads (r4324–r4335, r4356).

The stronger control in r4361 also separated two sources of the gain. With the same assignment procedure on both sides, the stored-path score improved both the choice of heads and the distribution of widths. Their combined KL ratio was .728 [.664, .770]. This is genuine progress toward the user's first planned contribution.

What remains missing is an answer improvement attributable to that score.

#### The answer experiments changed the question

On Falcon-H1R's 109 ZebraLogic puzzles, SP achieved 71.6%, GGA's score inside the same allocation achieved 77.1%, and the strongest tested fixed-state PM-KVQ arm achieved 67.0%. SP minus GGA was −5.5 points [−13.8, 2.8]. On KOR logic, the two scores tied at 53%.

There is a particularly useful explanation for the uncertainty. On **all 109 puzzles**, SP and GGA generated different text before their allocation decisions differed. The median first different token was 1,221, whereas the first different cut was at 5,894. Four uncompressed samples subsequently ranged from 70.6% to 78.9% (r4369, r4377).

These results provide observations of end-to-end performance under sampling. They cannot reliably attribute the observed differences to head selection. The proposed shared-prefix experiment in `owed.jsonl` #33 is the right correction.

The researcher also correctly withdrew the initial explanation that Falcon's weaker fixed-state answers were simply due to running out of memory. All 77 correct uncompressed puzzles fitted within P4's reach. Compression changed what the model wrote, and consequently how long it continued (r4352, 12:52 correction following p171).

On Qwen counters, the result is more favorable for the complete method. At .50 it scored 48.0% against 43.2% for the strongest tested PM-KVQ arm, a simultaneous advantage of 4.9 points [2.2, 7.4]. It retained 3.7 points [1.1, 6.2] on lines both methods wrote (r4404). This is worth preserving. The write procedures differ, and the rival broke format on 48 texts against ten for the proposed method. Attribution to allocation alone and equal measured peak memory remain open.

#### Why the storage question is now the strongest one

The new experiments have begun locating the damage that a better score could actually remove.

On Falcon-H1R, r4398 divided the KL of the real 8K gradual schedule into the following contributions.

| Source | Share of total KL |
|---|---:|
| Initial eight-bit state and four-bit KV representation | 70.8% |
| Subsequent state reductions | 16.6% |
| Subsequent KV reductions | 12.1% |
| Interaction in this comparison | 0.5% |

Then r4419 found that the eight-bit state alone accounted for 94.8% [92.1%, 96.7%] of the initial representation's KL. Multiplying the two point estimates gives approximately 67% of total KL.

There are two important qualifications.

First, the eight traces include different kinds of text. On Falcon counters the initial representation accounted for only 7.6% of total KL. Second, Qwen's answer evidence is still inconclusive. The matched-engine comparison in r4413 found an initial storage cost of 1.20 points [−0.72, 3.18]. The additional 100 texts in step 344 are the previously specified final extension.

This is enough evidence to investigate a mechanism. It is insufficient to claim a common answer-level cause across hybrid models.

#### The cheapest decisive experiment

Continue r4433–r4440 as specified in `code/mk345.py`. They already compare exact buffered writes, FP8 buffered writes with an exact matrix, INT8 writes, and the complete gradual queue using INT8.

Use the following sequence once they finish.

1. **Identify the source.** Read the exact-write and exact-matrix controls separately. Include the individual task classes and the absolute KL values alongside the pooled ratios. Follow the existing gate of at least a 10% reduction in whole-queue KL with the interval below one.
2. **Test the two update factors separately.** If buffered writes carry substantial damage, replay Falcon with only \(B\) exact and only \(u=\Delta t\,x\) exact. Cross FP8 and INT8 for the two factors at unchanged payload and scale storage. Compare the resulting four combinations on the original gradual schedule. Use the corresponding Qwen implementation, which already treats the factors differently (`code/hy345.py:69–75`, `code/meas317.py:22–29`). Check Nemotron with the same procedure.
3. **Test a decision the allocator can make.** Estimate the effect of each supported representation by replaying its stored error on calibration traces, using the existing SP calculation. Lock the chosen representation before evaluating fresh traces. Its comparator is the best uniform representation, including INT8. Where changing precision changes storage, require a legal exchange with matrix or KV bytes throughout the schedule.
4. **Buy answers only after the realistic queue improves.** On Qwen, use fresh counter texts if step 344 demonstrates relevant room. On Falcon, compare matched, coupled generations with an identical duplicate control. Report the answer effect, format failures, reach, measured peak and decoding speed separately.

The second step is valuable even if uniform INT8 wins easily. It determines whether there is a general allocation problem beyond adopting a published storage remedy. Falcon's grouped \(B\) vectors and per-head \(u\) vectors also make their storage costs different. A fair comparison must account for sharing.

The existing step 345 array is budgeted at 4.8 GPU-hours. Step 341's eight jobs typically occupied about 0.3–0.4 GPU-hours each. A further batched factor comparison on Falcon should be feasible for roughly another 3–5 GPU-hours, followed by smaller transfer tests. These are estimates. The experiment should fit the window with parallel cards.

#### What the preceding three days explain

The user's warning on December 28 remains the right standard for evaluating the result.

> "우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임"

The project has repeatedly found large advantages over the complete rival system without finding a correspondingly large advantage from its own allocation decisions.

- **December 28.** At N8 .60, one change gained 13.5 points overall while gaining 49.5 on mathematics and losing 16.5 on puzzles. Format failures explained many puzzle losses (r3326).
- **December 29.** The joint method gained 11.1 and 7.7 points over PM-KVQ on the counter task at the two caps (r3594). This established a real problem worth solving, while leaving the source of the gain open.
- **December 30.** The whole-plan predictor and search produced ratios of .998 and 1.004 on fresh calibration data (r3823). Changing how often the matrix was rounded then produced a much larger effect. On 720-line counters, the new write rule gained 3.8 points [2.0, 5.8] over the old method, largely through keeping the output in format (`plan.md`, steps 299–305).
- **December 30–31.** Searching matrix widths and buffer lengths looked excellent on held final plans. Its advantage contracted to a KL ratio of .979 on real gradual 8K trajectories, and the counter gain was only 0.05 points [−0.99, 1.09] (r4042, r4072).
- **December 31.** Accounting for accumulated storage error finally improved head allocation over GGA on Qwen, Nemotron and Falcon. The matched Qwen counter experiment also established a setting where that improvement disappears (r4250, r4252, r4258, r4334, r4351, r4340).

The weakest link has been **choosing the decisions available to the search before establishing which physical source of error matters under actual generation**. Substantial effort went into predicting the best ordering of actions whose collective recoverable effect was uncertain.

The project is now much closer to correcting that. The strongest new idea follows directly from the measured initial-state damage and the published evidence about buffered updates. The project should exploit its ability to measure those effects under a shrinking memory budget, a condition the cited fixed-format comparisons do not resolve.

#### What would make progress faster

#### Carry existing evidence into the experiment before choosing a direction

Three recent corrections illustrate the same problem.

- The initial Falcon answer interpretation overlooked whether the correct uncompressed texts actually fitted the rival's memory limit. Partner p171 supplied the decisive check.
- Step 336 appeared to establish that all subsequent cuts together cost only 0.48 points. Partner p173 recovered an earlier comparable set with a 2.62-point loss. Pooling the existing 200 texts gave 1.63 [0.73, 2.50], reopening the question at 14:59.
- The prior investigation in `prior/k97/answer.md` had already identified PACE's buffer-length experiments. Its recorded comparison concentrated on write periods and matrix widths. Appendix D's strong asymmetry between the buffered factors is directly relevant to today's decision. I found no evidence that this result informed step 345's design.

The researcher acted on the first two corrections. The durable change is to require each proposed experiment to assemble the closest existing matched results and the relevant published ablations **before** fixing what a negative result will close. For the present question, that means carrying the PACE factor comparison and both existing counter cohorts into the decision.

#### Make comparable generation a property of the engine

The SP and GGA answer runs r4369–r4370 used 1.43 GPU-hours together. They exposed the divergence problem, which is useful, but further independent runs would be expensive evidence about the score. The project's estimate is 22 seeds per side to resolve three points in that setting (r4377).

Implement the already agreed shared-prefix fork and identical duplicate control once in the generation engine. Save the first different memory action and the first different generated token automatically. This will serve every later score comparison. For a codec that differs from the first write, couple sampling from the beginning and retain the duplicate control.

#### Address the measured GPU bottleneck

The user's newest question is especially relevant.

> "GPU utilization 이 왜 낮은 거지 근본적인 원인 및 해결책이 없나?"

The 15:45 measurement gives a substantially better answer than the utilization average alone.

- Preparing 100 prompts of 6,655 tokens each took 361 seconds with the card reported at 0% utilization. The same prompts are processed again for each arm.
- The proposed method decoded 10,497 steps in 2,360 seconds, or 4.45 steps/s, against 14.6 for PM-KVQ. The recorded estimate attributes approximately 1,640 seconds of the difference to serialized precision changes. That attribution still needs a timed intervention because the methods differ elsewhere.
- Between precision changes, batches of 34–100 rows achieved 85–95% utilization. One Python thread was consuming approximately one CPU core (`log.md`, 15:45).

The root cause supported by these measurements is repeated host-side work and many small operations at synchronized memory transitions. Step 346's proposed prompt reuse and batched precision changes address it directly.

The best verification is a four-way timing comparison with the original engine, prompt reuse alone, batched cuts alone and both together. Require identical generated tokens and stored codes. Report prompt time, time spent changing precision, ordinary decoding time, peak memory and end-to-end tokens/s. Reuse only the common exact prompt state, with arm-specific encoding applied afterward.

`gpu_use.txt` reports 160 observed gs14 card-hours over 24 hours, averaging 65% utilization, with 25% classified as slow. That is about 40 observed slow card-hours across the day, some of which include legitimate loading and measurement. It does not establish 40 wasted hours in this review window. The listed sustained slow spells end before this window, and `code/gpuwatch.log` shows several cards above 90% at 15:39.

Slurm's recorded expected starts at 06:26 were 20:52 or later. I found no later Slurm placement in the reviewed r4324–r4440 job records. Recheck availability when preparing each independent array and submit overflow where the expected start helps. There is insufficient evidence to assign a specific loss of GPU-hours to Slurm availability this afternoon.

Keep this engineering work parallel and bounded, as the user requested.

#### Why this direction beats the alternatives

**Continuing the current course unchanged** would complete steps 344 and 345, then carry uniform INT8 to the other models if it wins. That is worthwhile. The additional factor comparison makes it substantially more informative because it distinguishes an available published improvement from a new decision the joint allocator could make.

**The strongest unmeasured alternative** is to estimate the damage of a cut from the state and KV cache that have already been compressed, as recorded in `owed.jsonl` #25. An excellent isolated-cut score can still make systematically wrong exchanges later in the sequence. The corrected pooled counter result means this possibility remains live.

Its cheapest useful observation is to save an actual compressed prefix immediately before several decisions where SP and its rival disagree. Fork that prefix into two feasible, equal-byte exchanges, keep the subsequent tokens fixed, and measure which choice causes less downstream error. Include an identical fork. Choose disagreements on calibration data and judge whether their ordering transfers to unseen texts. If the existing score repeatedly chooses the more damaging exchange and the paired corrections yield a meaningful whole-queue improvement, redirect the search toward conditional prices.

I would put that experiment second because Falcon's measured initial state damage is considerably larger, and its directly measured individual-cut schedules already closely match SP. If exact buffered writes and improved matrix storage fail to recover appreciable error, the compressed-prefix experiment becomes the first choice.

The remaining acceptance conditions still matter. Equal physical peak memory, throughput, the strongest fixed and progressive rivals, and the attribution of the write rule remain unsettled (`owed.jsonl` #1, #2, #12, #13). None of the present diagnostic results establishes the final benchmark claim. I found no demonstrated defect that invalidates the running steps 344 or 345 for their stated diagnostic purposes.


## The researcher's choice
{"review": "process/review/1231-1545", "time": "2026-12-31 15:49", "chosen": "D1 D2 D3", "why": "All three name the 8-bit state store as the largest measured lost part (about two thirds of our queue's KL on Falcon-H1R-7B) and step 345 as the right first test. From D3: PACE 2610.29545 already keeps an INT8 update buffer and reports very unequal sensitivity of its two factors, so uniform INT8 is a published rival and no method of ours; the two factors u and B are split next and the stored-path price is asked to choose their format. From D1: every KL table carries the uncut row from now on; no new price forms or head-choice answers until the store is read. From D2: the same arms on Nemotron, Tiny-R and Qwen against KV exact, prompts treated alike (owed 34). Owed 25 (cuts priced from the lowered prefix) second, first if neither part of the store gives anything back.", "test": "Step 345: Qo / E8 and E8w / E8 name the part, SPi / SP <= .90 with the interval below 1 the repair. Writes: exact u alone, exact B alone, four FP8 / INT8 pairs in the real queue on H1R, then the other hybrids; a format chosen by the stored-path price must beat the best UNIFORM format (INT8 included) on fresh texts at equal bytes. Matrix: 12, 16 bit and an unclipped scale, one KL run. Neither: owed 25"}
