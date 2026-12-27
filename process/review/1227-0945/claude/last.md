# Research review 1227-0345 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-27 03:00.
Reviewers: codex, claude, gemini.
Track kv is worked on by a session of its own beside the lead's: KV cache precision under fixed memory as the output grows; E-0572 / E-0573 of qtopics continue here (E-0195, E-0196, E-0197, E-0198)

Choose on the wake that shows it: `python3 scripts/lab.py choose 1227-0345 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>" --blocker B1="<how it is resolved>" --blocker B2="<how it is resolved>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: Step 141 P4 currently compares raw damage for unequal released bytes and therefore cannot directly decide its stated per-byte ranking.
- evidence: E-0194/code/mk141.py:17 releases 2,621,440 state bytes versus 10 x 253,952 = 2,539,520 KV bytes. E-0194/code/read141.py:41 subtracts unnormalized mean KL.
- fix: Divide each action's damage by its actual released bytes inside every paired bootstrap draw, retain the raw comparison as a diagnostic, and use exactly matched releases for the next exchange replay.

## B2 (blocker: the running step may be invalid)
- claim: Step 141's kill test and queue RQ rank state-head against KV-block downgrades by forward KL to the reference, but for the state that unit has the wrong sign on record, so the order it yields cannot answer which memory to lower first
- evidence: plan.md line 1175 (the lead: 'the value of a state bit has no fixed sign, so state and KV cannot be ranked in one queue'); r1501 -9.6, r1659 -7.8 (the state nearer the reference loses); step 114 (lower KL, worse answers); plan.md line 1127 (the arm runs unless P1 and P3 both fail)
- fix: run the kill test and RQ from the law-held 8-bit state (step 142's FL constants) as start and reference, so KL measures noise only; hold RQ until FL's smoke passes

## D1 (direction)
- next: Finish reading the running N4 arms (S, O, P, U, H), Step 139(b) CF, and Step 141 curves; skip Step 142 FL at 60.2 MB and do not build KL-ranked RQ yet. Instead, verify 8-bit+PW retention and new-write matching in a 10-min smoke, then run ONE over-cap ceiling arm S8L (8-bit+PW with HX1017's retention law, on H's exact 4->3->2 KV schedule) on N4 (if H < 95%) or N8 (otherwise). In parallel on track kv, once H and P finish on N4/N8, test online read-weighted 4->3->2 KV block demotion.
- why: Every upward state-precision arm has lost naturally (-2.1 to -9.6) due to slower retention, and even noiseless matched-retention state has only ~2.5 points gross over 4.4-bit HX1017 on 634 items before paying the 7.6 MB KV tax. Testing S8L for free at the binding N4/N8 cap under the user's 4->3->2 KV rule immediately decides whether any state-precision trade above 4.4 bits exists, 3x cheaper than Step 142 at 60.2 MB and without confounding state noise with KV loss.
- evidence: E-0194 r1659 read139u_FH.txt (FH - AL -7.8 [-11.7, -3.9], already -5.9 before lowering); E-0194 r1501 (exact - HX1017 -9.6 [-13.7, -5.5] at 16K); E-0194 r1615/r1618 read138.txt (D - S +16.1 on 8K-16K, P - D +2.8 [0.5, 5.2] at 8K, J - D -2.1); E-0194 plan.md Step 142 & consults/c126 (noiseless matched-law 84.4 vs HX1017 81.9, <2 pts budgeted in N4); E-0198 hist198.txt & tracks_told.jsonl 03:04 (oldest KV blocks 3.3x costlier per block than post-prefix blocks)
- test: Paired natural accuracy of S8L (matched-retention 8-bit+PW state, free bytes) minus H (HX1017 state, same 4->3->2 KV schedule) on N4 (200 items x 2 seeds, L=5,120) if H < 95%, else N8 (200 items x 2 seeds, L=12,288); plus 1-arm online read-weighted 4->3->2 KV demotion vs H and P on the same panel.; cost: About 2 GPU-h for S8L on N4 (or 3-4 GPU-h on N8) after a 0.2 GPU-h retention/write-gain smoke; plus 2-4 GPU-h on track kv for read-weighted 4->3->2 KV.
- decide: If S8L - H >= +3 with 95% CI above 0, run the in-cap joint arm (matched-retention 8-bit+PW -> selective non-protected head lowering + 4->3->2 KV) against H and P, then swap in the accuracy-free A2F retention law; otherwise retire upward state-precision queues above 4.4 bits and present the user the choice between testing sub-floor levers (sub-4.4-bit late state / 1-bit or evicted KV) or focusing the method on dynamic KV allocation.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish reading the in-flight N4 benchmark (`S`, `O`, `P`, `U`, and track kv’s `4→3→2` arm `H`), Step 139(b) (`CF`), and Step 141’s fixed-text curves; then DO NOT run Step 142 (`FL`) at 60.2 MB / 8K or build a KL-ranked queue (`RQ`) from an unmatched 8-bit state. Instead, run a single 2–4 GPU-h matched-retention ceiling test (`S8L`) on the binding length-class panel (`N4` if `H` leaves ≥5 points of headroom, else `N8`) under `H`’s exact `4→3→2` KV schedule, with free (over-cap) state bytes.**

Why this is the decisive next step:
1. **Every joint arm tried over three days has lost on natural accuracy for the same reason, and the remaining upside above 4.4-bit state is almost certainly tiny.** Starting the state at FP16, 8.54 MB, or 8-bit+PW lost in Steps 109, 113c (`-4.4`), 115 (`-6.2`), 123 (`-4.6`), 135 (`-9.6`), 138 (`-2.1`), and 139(c) (`FH`: `-7.8 [-11.7, -3.9]`, already `-5.9` before any lowering; [read139u_FH.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read139u_FH.txt)). Step 142 correctly identifies the confound (8-bit+PW restores the exact state’s slower retention), **but on file, even a noiseless exact state with HX1017’s compensated retention law only reaches 84.4 vs. 81.9 for 4.4-bit HX1017** ([plan.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/plan.md#L1168-L1178)) — at most **+2.5 points gross before paying the 7.6 MB KV memory tax**. Codex [c126](file:///login2-data/leesangjun/SJ/actquant/rloop/process/consults/c126/answer.md) budgets **<2 points** in N4, and the researcher’s own forecast for `FL - AL` is `+1` (20% chance of `PAYS`).
2. **Testing the matched-retention state *for free* on N4/N8 separates the two questions cleanly in one cheap run (~2 GPU-h on N4, ~3–4 GPU-h on N8).** Running `FL` inside the 60.2 MB cap mixes `(+retention match + lower noise)` with `(-earlier KV lowering)` and uses `KV 3→2` instead of the user’s `4→3→2` rule ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md) 03:23). Running `S8L` (8-bit+PW with HX1017’s retention law, verified for both effective retention and new-write gain in a 10-minute smoke as [c126](file:///login2-data/leesangjun/SJ/actquant/rloop/process/consults/c126/answer.md) asked) on `H`’s exact KV schedule immediately tells you whether *any* state-precision trade above 4.4 bits exists at a binding cap:
   - **If `S8L - H < +3` (or upper 95% CI `< +3`):** State precision above 4.4 bits buys nothing meaningful even for free. Immediately retire the 8-bit→4.4-bit state-precision queue (saving Step 142’s full build and Step 141’s `RQ` on N4/N8/N16) and confront the real fork with the user: either **(a)** a joint trade below the current floors (sub-4.4-bit late state or sub-2-bit/evicted KV) or **(b)** focusing the method contribution on dynamic KV allocation where large gains actually exist.
   - **If `S8L - H >= +3` with CI `> 0`:** State precision has real room once retention is decoupled. Immediately run the in-cap joint arm (`J_L`: matched-retention 8-bit+PW with selective non-protected head lowering from Step 141’s `NP` vs. `KC` order + `4→3→2` KV) against `H` and `P` (PM-KVQ), and replace HX1017’s hand-made law with the accuracy-free law (`A2F`, Step 80).

#### Against continuing the current course
- **Step 142 (`FL` at 60.2 MB / 8K on 410 hard items)** costs ~3× more than an N4 arm, violates the user’s 03:23 `4→3→2` KV start, and tests a non-binding/old budget where the in-cap net gain is forecast at `+1`.
- **Step 141’s KL queue (`RQ`)** rests on fixed-text KL from an *unmatched* 8-bit+PW state and `KV 3→2` (`r1674–r1682`). Its analytic `a_h^(2n)` formula already failed retrodiction on Steps 104 and 103c (`pred141.py`: predicted `.99` vs. measured `.67`, ratio `1.4` vs. `8.4`; [plan.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/plan.md#L1140-L1145)), its slow-head reversal was refuted before launch ([p70.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p70.md)), and Step 114 (`r1281`) already showed KL misorders state plans by 12.3 natural points. Reading `r1674–r1682` is free since it is already running, but building `RQ` from it before `S8L` establishes precision room puts compute behind an unvalidated proxy.

#### Strongest unmeasured alternative
The strongest unmeasured alternative sits on the **KV side**: **online read-weighted (attention-mass × error) `4→3→2` block demotion** on N4/N8. Three results on file point to it:
- Dynamic KV beats static 2-bit by **+16.1 [6.5, 25.8]** on 8K–16K ([read138.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read138.txt)).
- Starting above 3-bit (`PM-KVQ` vs. `D`) gains **+2.8 [0.5, 5.2]** by 8,192 tokens (`+4.4 [0.4, 8.4]` on 4K–8K; [read138.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read138.txt)).
- Yet oldest-first lowering (`H`, `O`, `AL`) demotes the **most expensive** blocks first (`0.50` vs. `0.15` nats/512-tok per block — a 3.3× penalty; `E-0198/hist198.txt`, [tracks_told.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/process/tracks_told.jsonl) 03:04).

**Cheapest observation that could change the recommendation:** Once N4/N8 `H` (oldest-first `4→3→2`) and `P` (PM-KVQ) are read, run **one arm (~2 GPU-h on N4 or ~3–4 GPU-h on N8)** that starts KV at 4-bit and demotes the *least-read* block (using online attention mass, no heuristic fixed prefix `m`) at equal cap. Note from `k39` and [E-0198/plan.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0198/plan.md) that read-weighted KV demotion is published in kind (`Geodesia-KV 2608.23599`, `RDKV 2605.08317`), so it establishes the true KV-only bar rather than a standalone novel claim — unless paired with a surviving state-side lever.

---

#### Progress

#### Last six hours (12-26 21:45 → 12-27 03:45)
Roughly 270 runs (`E-0194 r1468–r1738`, `E-0198 r7–r32`) closed out every open line from the last review and reset the evaluation protocol to match the user’s constraints:
- **Last chosen direction D2 (Steps 133–134) — settled:** Step 133 (`r1480`) confirmed `E32 > DB7` on 746 fresh items (`+5.0 [2.3, 7.6]`, still `-10.6` below `HX1017`). Step 134 (`r1502`) cleanly separated the two changes: **closed-loop error did not earn generated answers** (`W32 - D32 = +2.2 [-0.9, 5.4]`; it only prevented 12 broken JSONs), while **equal window weighting did** (`E32 - W32 = +3.3 [0.3, 6.3]`, interaction `+12.5` from bad twin `D32e`). The closed-loop claim was rightly dropped. *(Left untested: D2’s calibration-horizon check of `2612.12939`, no longer blocking once `E32` was dropped.)*
- **Last chosen direction D1 (Step 135 + E-0198 Step 1e) — settled:** On the 183 long-class items (8K–16K, 16K cap, 2 seeds, natural), exact FP32 state **lost** to 7 MB `HX1017` by **-9.6 [-13.7, -5.5]** (`r1501`; maths `-28.7`, puzzles `0.0`; +1,192 tokens later; both ended 99.6% vs. 99.2%). On the same items, track kv (`E-0198 r12–r13`) found KV `4-bit vs. 3-bit` open (`+1.4 [-2.7, 5.5]`, 3-bit +455 tokens later) and oldest-first lowering `3→2.31` vs. keeping 3-bit **small** (`+0.5 [-1.4, 2.5]`, 26% exposed). `E-0198` closed; Step 1d’s exploratory `+10.0` did not repeat on another card/batch (`38.3 → 33.3`, 51/180 changed).
- **Two mechanism probes retired:** Step 136 (`r1504`) ruled out selective superseded-content retention (`+0.008 [-0.013, 0.028]`). Step 137 (`r1505`, corrected by `p68`) showed state alone carries only `3.4–3.9%` of recalled fact margins vs. `~93%` for KV, killing shared-content joint scoring.
- **Head-to-head dynamic benchmark (Step 138, `r1615`, `r1618`):** At 98.5 MB / 16K (634 items), `D` (`92.7`) and `PM-KVQ` (`92.0`) both beat static 2-bit (`89.3`, `+3.5` / `+2.7`; `+16.1` on 8K–16K), while `PM-KVQ` led `D` by **+2.8 [0.5, 5.2]** at 8,192 tokens by holding higher bits early. Joint `J` (FP16 state first) lost (`-2.1 [-3.9, -0.3]`, maths `-19.3`).
- **8-bit+PW state start (Step 139c, `r1659`, `r1671`):** `FH` (`8-bit+PW → HX1017`) lost to `AL` (`HX1017`) by **-7.8 [-11.7, -3.9]** on 410 hard items (`FA` beat `E32` by `+5.4`, still `-5.6` below `HX1017`).
- **In flight now:** Step 140 binding-cap panel `N4` (`S, O, P, U` in `r1699–r1738`, track kv `H` `4→3→2` smoke `r32` passed at 03:45) + `N8/N16` reference lengths (`r1683–r1698`); Step 141 fixed-text KL curves (`r1674–r1682`); Step 139(b) `CF` end-rule/grading (`r1652–r1654`, `r1672–r1673`).

#### Three-day arc & root cause
- **12-24/25:** Established that `HX1017`’s natural accuracy lead over `DB7` and exact state comes ~91% from head-specific retention (forgetting) speeding completion, not lower noise.
- **12-26/27:** Tested 10+ variants of "more state precision (early or throughout) traded against KV" and got negative or null natural results in every single one, while KV-only progressive lowering (`PM-KVQ`, `D`) delivered real gains (`+3.5` to `+16.1`) whenever memory bound.
- **Goal status:** **NOT MET** (no method of ours beats KV-only dynamic lowering or `PM-KVQ` at equal memory).
- **Root cause:** Two intertwined weaknesses:
  1. **Scientific:** The project keeps trying to trade **upward state precision** (`4.4 → 8+ bits`, costing 7.6 MB) against KV, even though its own 12-25/12-26 records show that (a) unmatched higher precision *hurts* natural accuracy via slower retention, and (b) even *noiseless* matched-retention state has only `~2.5` points gross upside over 4.4-bit `HX1017`.
  2. **Methodological:** Full benchmark arms are launched before checking the **ideal/free ceiling** on existing records or gating on user constraints and cross-track updates.

---

#### Records Missed, Duplicate Work, and GPU Time Lost

Several preventable losses in this window share **one root cause**: multi-part launches and builds proceeded without a pre-launch gate checking (i) active user constraints and unread `tracks_told.jsonl` messages, (ii) the existing-record ceiling/retrodiction, and (iii) a 1-step VRAM/kernel check on the target card.
- **FP16-start state kept running after user correction (`E-0194 r1616–r1636`, 02:22–02:41):** ~2–3 GPU-h lost (8 finished parts left ungraded, 8 cancelled) after Steps 135/138 already showed FP16-start loses and the user questioned FP16 at 02:2x ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md) 02:41).
- **Unmatched 8-bit+PW launched in `FH` (`r1657–r1663`, ~2.5 GPU-h) and `U` (`r1723–r1738`) before reading `FH`:** `E-0187 step 5` already showed 8-bit+PW matches exact state’s length (within 195 tokens), so its `-7.8` loss before lowering was predictable from Steps 92/95.
- **Crossed `8→4→2` KV launch (`E-0198 r14–r31`, 03:27–03:41):** Smoke `r15` (~0.1–0.2 GPU-h) + 16 Slurm parts cancelled within 1 min (`0.024 GPU-h` + ~15 min wall) because the lead’s 03:23/03:27 `4→3→2` messages crossed track kv’s launch ([E-0198/log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0198/log.md) 03:41).
- **Operational misses:** Step 137(a) wrong margin in builder brief (`r1505` false `GO ON` → wasted agent build + failed smoke `r1506`, ~0.3 GPU-h + 45 min wall, caught by `p68`); Step 138 OOMs on 44 GB L40S (`r1507–r1514`, `r1517–r1520`) requiring half-splits; `E-0198 r8` B200 kernel failures (now guarded in `jobp.sh`).

**The one change that ends these together:** Add a mandatory 3-item pre-launch gate to `mk*.py` / launch checklists before fanning out >4 parts: (1) check unread `tracks_told.jsonl` and hard user constraints (`state <= 8-bit+PW`, `KV in {2,3,4}` starting at `4`, natural-only), (2) write the existing-record **free-bytes ceiling** for the lever being tested, and (3) pass a 1-step VRAM/kernel check on the smallest target card (44 GB L40S).

---

#### Material Uncertainties
- **N4 headroom is not yet known:** If `H` (`4→3→2` KV + `HX1017`) already scores ≥95% on N4 despite the tight 5,120-token cap, N4 cannot measure a ≥3-point state-precision ceiling and `S8L` must run on `N8` instead.
- **Retention-matching transfer to 8-bit+PW:** Whether constant compensation in the 8-bit+PW codec cleanly reproduces `HX1017`’s retention *without* altering new-write gain is unverified until the smoke runs ([c126](file:///login2-data/leesangjun/SJ/actquant/rloop/process/consults/c126/answer.md)).
- **Sub-4.4-bit state floor:** Lowering non-critical heads below 7 MB late in generation has not been tested; arithmetic suggests only ~2 MB (~430 tokens of 2-bit KV) sits between `HX1017` (4.45 bits) and the 2-bit floor.
- **What I read:** `PROMPT.md`, `event.md`, `last.md`, `prompts/gap.md`, `process/goal_sources.md`, `RESEARCH.md` (Now), `E-0194/log.md` (10:40–03:44), `E-0194/plan.md` (steps 108–142), `E-0194/results.jsonl` (tail), `read138.txt`, `read139u_FH.txt`, `read139u_FA.txt`, `E-0194/partner/p70.md`, `E-0194/prior/k39/answer.md`, `k40/answer.md`, `process/consults/c126/answer.md`, `E-0198/log.md`, `E-0198/plan.md`, `process/tracks_told.jsonl`, and recent job tails. I ran no code and opened no other review folders.

## D2 (direction)
- next: Turn step 142 downward: static state plans at about 3.5 and 3.0 mean bits with the forgetting law held by the compensation constants (A2F's accuracy-free law, HX1017's beside it), against HX1017 4.4 bit; then the joint arm in N4 at a cap of 0.9 x the floor plan. Stop N4 arm U as built (8-bit stage without the law) and hold step 141's queue until the law is held. Add exact / exact + law / 8 bit + PW rows with tokens-to-answer to the standing table.
- why: Width moves noise and forgetting together, so a state bit has no fixed sign; upward the noise-only room is known and small (+2.5 to +3.5 for 7.6 MB or more), and at caps equal to the floor plan simple KV lowering is already within about 1.5 points of the original. The only unmeasured place a state/KV trade can exist is a law-held state below 7 MB under a cap the floor plan does not fit.
- evidence: E-0194 r1093 (exact 77.0, exact + HX1017 law 84.4, real codec 80.9); r1111 (retention share .91); r1501 step 135 (-9.6 [-13.7, -5.5], 1,192 tokens later); r1615 / r1618 step 138 (D 92.7, P 92.0, S 89.3, J - D -2.1); r1659 FH (-7.8 [-11.7, -3.9], before any lowering); r1671 FA; log 01:00 (KV 4 bit - 3 bit +1.4 [-2.7, 5.5]); r1367 (48 MB drops -4.4 natural); plan.md lines 1142, 1175-1178
- test: 634 items, right by 8,192, natural, one seed, same KV rule: law-held 5.5 MB and 4.8 MB states minus HX1017 7 MB (81.9), read beside 84.4 and 77.0; smoke first that retention and write gain are held at 3 bit; cost: about 5 to 7 GPU-h, 1 h wall in parallel; the N4 below-floor joint arm about 4 GPU-h more
- decide: if the 5.5 MB law-held state is within 2 points of HX1017 then the collapse below 7 MB was the law: build the method as law by constants plus a noise price and run the joint arm in N4 at 0.9 x floor against KV-only with drops; otherwise (loss of 5 or more with the law verified held) the state is a step: tell the user the joint precision trade has no state side here and that the state's lever is the law acting through text length

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1227-0345

#### Recommendation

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

#### Cheapest decisive test

- **Arms.** Static, law held at A2F's accuracy-free law (HX1017's law beside it), state plans at about 3.5 and 3.0 mean bits (5.5 and 4.8 MB).
- **Setting.** The 634 items, right by 8,192, natural, same KV rule, one seed. This reads directly against the standing table (84.4 / 81.9 / 77.0).
- **Cost.** About 5 to 7 GPU-h for three or four arms at 1.7 GPU-h each. The smoke must show retention and new-write gain are actually held at 3 bit (c126's condition).

#### What each outcome changes

- **The 5.5 MB law-held state is within 2 points of HX1017.** The collapse was the law. The method becomes "law by constants, bits by a noise price", for which a GGA-type price is valid again because damage is now monotone. The joint arm then runs in N4 at a cap below the floor (see root cause).
- **It loses 5 or more with the law verified held.** The state is a step, not a slope. Tell the user with these numbers that the joint precision trade has no state side on this model. The state's only lever is then the law, which works through text length.

#### Against continuing as planned

- **N4 arm U** (r1723–r1738) starts the state at 8 bit + PW. FH showed that stage loses before anything is lowered, so U buys that answer again.
- **Step 141's queue** ranks state against KV in a unit whose sign is wrong for the state (see blockers).
- **FL - FH** mostly re-measures r1093; the lead forecasts +7.

The lead's own forecasts for the three running lines are 12 %, 15 % and 20 %.

#### Strongest alternative nobody measured

The state law is a length control, and length is memory. I worked this out from the lead's figure of 1 MB = 214 tokens of 2-bit KV:

| Comparison | Later answer | Equivalent 2-bit KV |
|---|---|---|
| Exact state against HX1017 (r1501) | 1,192 tokens | about 5.6 MB |
| 8-bit start against HX1017, texts both ended (r1659) | 587 tokens | about 2.7 MB |

Both are as large as the state's own bytes. Outside work treats this as the central problem:

- [ThinKV](https://arxiv.org/html/2510.01290v1) §5.3: KV quantization inflates generation up to 5.1× and "absolves the compression gains".
- [Not All Bits Are Equal](https://arxiv.org/html/2510.10964v1) §5: eviction beats KV quantization for small models at equal memory.

The rival a referee will name is plain early exit. The project noted budget forcing on 12-24 (log line 58), and [DEER](https://arxiv.org/pdf/2504.15895) is a training-free version. The cheapest observation is the exact state with a constant bias on the end-of-thinking token, sized without answers to match HX1017's ending rate on calibration text, on the 634 (about 2 GPU-h). If it reaches about 84, the law is a decoding trick and the state claim shrinks to "do not undo it". I rank it second because the user set aside rules built on ending (log 21:35, 01:58).

#### Progress

**Six hours.** About 270 runs across steps 133–142.

- Step 133 confirmed E32 - DB7 at +5.0 [2.3, 7.6].
- Step 134: the closed-loop error is not shown to earn answers (+2.2 [-0.9, 5.4]).
- Steps 136 and 137 closed two score ideas quickly (about 1.5 GPU-h requested).
- Step 135, the last review's D1: NONE. The exact state loses 9.6 on the long class; KV lowering to 2.31 bits costs +0.5 [-1.4, 2.5].
- Step 138, the first head-to-head table: lowered-when-full 92.7, PM-KVQ 92.0, static 2 bit 89.3, joint 90.7.

**What the last direction established.** D1 predicted the state's worth grows with length; it does not. Its "otherwise" branch fired: simple lowering with the 7 MB state is near lossless at every allowed length (4 bit against 3 bit +1.4 [-2.7, 5.5]; the original about 94 against 92.7).

**Three days.** 12-24 found that the ranking is who stops. 12-25 found the law reproduces HX1017. 12-26 and 12-27 gave nine nulls for any state/KV exchange. Goal: NOT MET.

#### Root cause

The problem as posed has no room.

- **The cap is the floor.** Step 140 sets each cap to the bytes of the lowest plan at the limit (plan.md line 1142). Every method ends at the same plan, and that plan loses about 1.5 points.
- **A joint method can only show where the floor does not fit.** There a smaller state means tokens kept instead of dropped. Step 123 gives the scale: 48 MB with drops -4.4 natural, stopping -17.
- **The last review's "step the cap down until it binds" is still untested.** The user's 03:0x words ("메모리 제한을 더 낮춰서") allow it. One N4 cap at 0.9 × floor is the cell for the joint arm.

#### Work bought twice

"A near-exact state ends later and loses" was on file on 12-25 (r1093) and 12-26 (split133.py, r1218). It was bought again in:

- step 138 J (22 pieces × 0.35 h requested),
- step 139 (a) (8 parts finished, ungraded),
- step 139 (c) FH,
- N4 arm U, now running.

Step 135 was a fair test of a different prediction.

It could happen because the standing table (RESEARCH.md line 21) has no row for the exact state, exact + law, or 8 bit + PW. The user's "did you measure this" at 02:1x was therefore answered with runs instead of the record. **The one change:** add those three rows, with tokens-to-answer, to the table.

#### Uncertainties

- Whether constants can hold a law at 2 to 3 bits is unknown; step 92 says 2-bit heads lose old content.
- r1093's 84.4 is a mean law without residual, not a coded 8-bit state.
- I read the E-0194 log and plan from 21:35, RESEARCH.md "Now", and goal_sources for 12-27. I did not open E-0195–0198 or any raw outputs.
- Results after 03:45 (N4, step 141) are not in this review.



Sources:
- [ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models](https://arxiv.org/html/2510.01290v1)
- [Not All Bits Are Equal](https://arxiv.org/html/2510.10964v1)
- [Dynamic Early Exit in Reasoning Models](https://arxiv.org/pdf/2504.15895) (search result only; not opened)

## D3 (direction)
- next: Combine steps 141 and 142. Hold state retention and new-write gain fixed across widths, then choose which equal-byte downgrade to postpone by measuring the loss difference between two orders that reach the same allocation. Generate the surviving rule on N4 and N8.
- why: The 8-bit state already loses before memory fills. State behavior must be separated from precision before a joint price is meaningful. Earlier replay shows that the interval between downgrades can determine the winning order.
- evidence: E-0194 r1035 targeted forgetting +12.8 points over moved dose, r1159 damage share .17 to .67, r1175 KV-first .0277 versus state-first .0348, r1501 exact state -9.6 points, r1618 progressive KV versus PM-KVQ +0.8 [-0.9,2.5], r1659 8-bit start -7.8 with -5.9 before lowering, plan.md steps 141-142.
- test: From matched-law 8-bit + PW and 4-bit KV, compare releasing 1,048,576 bytes by lowering 256 unprotected state heads 8 to 6 or four KV blocks 4 to 3. Make the opposite release at the next pressure point. Repeat with protected heads, check the predicted order on separate calibration texts, then compare natural accuracy with fixed KV-first, HX1017 plus progressive KV and PM-KVQ at the same cap.; cost: Normalize existing replay without GPU work. Estimate 2-4 additional GPU-hours for paired replay, about 6 GPU-hours for an initial generated arm using existing controls. Full two-seed N8 may take longer.
- decide: If the preferred order changes by head group or horizon and predicts held-out replay, deploy the measured ordering. Expand if natural accuracy gains at least two points with a paired interval above zero over the strongest simple policy and the ordering adds value beyond law matching. If KV-first dominates, retain independent dynamic KV and the fixed state. If only matching helps, credit the state law separately. Wide intervals remain open.

### D3: the reviewer's whole analysis (read it all before choosing)

#### Research review · 12-27 03:45

#### Recommendation

**Build the first joint allocator around a measured choice between two ways of freeing the same memory, with the state’s forgetting behavior held fixed.** Combine steps 141 and 142 into one experiment. Give that priority over another full generation run that changes only the starting state.

The finding worth pursuing is that state precision changes two things at once. It changes numerical error and how long information survives. KV precision has a different consequence. The project now has evidence that increasing state precision can actually reduce accuracy, even before the memory limit is reached. A joint allocator that treats both kinds of precision as interchangeable protection against noise can therefore make the wrong decision from its first token.

The proposed contribution is a way to separate those effects and then choose between the two memories.

1. **Preserve a useful state behavior across widths.** Use the compensation constants to reproduce HX1017’s retention and new-write gain at 8 bits + PW and at lower widths. Verify both in the running codec. HX1017 is the experimental reference. A2F supplies the subsequent benchmark-free alternative.
2. **Measure the cost of delaying a downgrade.** From the same carried state and KV cache, compare lowering a group of state heads now with lowering an equal number of bytes of KV now. Make the opposite downgrade later, so that both paths finish with identical widths. Measure the difference in accumulated prediction loss on independent calibration texts.
3. **Use that difference to choose the order.** At each memory pressure point, defer the downgrade whose postponement saves more prediction loss per byte. Protect the state heads whose damage grows strongly after conversion. Use a fixed ordering if the calibration evidence shows no reliable benefit from adapting it.

The second step is the important addition to the current proposal. The decision is which downgrade can wait until the **next** memory pressure point. Pricing each downgrade independently over the entire remaining output assumes that its alternative never happens. In a binding budget, both often happen.

This is a concrete prediction the project can test within six hours. A state group that looks expensive over a long horizon may be cheap to lower for the short interval until the alternative would also have to be lowered. Conversely, a group whose early degradation persists after the two schedules meet deserves protection. The measured difference between the two orders settles which case applies.

#### What changed in six hours

The previous review’s two selected directions have substantially answered their questions.

| Test | Result | Consequence |
|---|---|---|
| Step 133, r1480, 22:39 | On 746 other items, E32 beat DB7 by 5.0 points [2.3, 7.6] and trailed HX1017 by 10.6. | The improvement over the published cost transferred. The large gap to the strongest existing plan remains. |
| Step 134, r1502, 22:56 | Changing the error model alone earned +2.2 [−0.9, 5.4]. Equal weighting of calibration windows earned +3.3 [0.3, 6.3] with the new error. | There is insufficient evidence to credit the closed-loop error itself. The interaction was large, but the equal-weight plain-error plan was exceptionally weak. |
| Step 135, r1501, 01:32 | On 183 items originally answered in 8K–16K tokens, two seeds at 16K, exact state scored 73.0 against HX1017’s 82.5. It finished 1,192 tokens later. | The longer deadline did not restore the expected benefit of greater state precision. The effect was concentrated in mathematics. |
| E-0198, 01:33 | On the same long class, lowering KV from 3 to 2.31 mean bits cost an estimated 0.5 points [−1.4, 2.5]. Only 26% reached the lowering. | This budget offered little demonstrated room for recovering KV accuracy. The cost among exposed items remains uncertain. |
| Step 138, r1615/r1618, 02:25–02:30 | At 98.5 MB, static 2-bit KV scored 89.3, progressive KV 92.7, PM-KVQ 92.0 and joint exact-state-first 90.7. Progressive KV minus PM-KVQ was +0.8 [−0.9, 2.5]. | Dynamic KV helps against uniform static KV. No advantage over the published dynamic rival was demonstrated. |
| Step 139(c), r1659/r1671, 03:37–03:39 | Starting at 8 bits + PW lost 7.8 [−11.7, −3.9] against HX1017 from the beginning on 410 hard items. It gained 5.4 [2.5, 8.2] against E32 on 634 development items. | The sign depends on the state plan being replaced. The 8-bit ceiling does not by itself solve the problem. |

Sources are `experiments/E-0194/results.jsonl`, `read138.txt`, `read139u_FH.txt`, `read139u_FA.txt`, and `experiments/E-0198/log.md` at 01:33 and 02:31.

The most consequential result is r1659. At 5,760 cached tokens, before either arm had lowered anything, the 8-bit arm was already behind by 5.9 points. Among the 121 items both arms finished, both got every answer right. That makes the initial state behavior the immediate problem. The comparison does not establish the value of one allocation order over another.

The previous review’s proposed 8.54 MB arm at 16K was left unmeasured. That was a reasonable decision given the earlier natural loss of 4.4 points at 8K and the user’s objection to further allocation sweeps. It remains possible that an intermediate state budget wins. The better way to investigate that possibility now is to preserve the state behavior while varying precision (`E-0194/plan.md:1043`, partner p66).

Two promising explanations were also narrowed. Step 136 found no convincing preference for discarding superseded content rather than equally old valid content. Step 137’s corrected measurement attributed only 3.4–3.9% of the listed-fact signal to the state alone. The partner’s correction was applied and the next experiment stopped. These results weaken the case for allocating KV according to shared factual content, although they do not settle every kind of reasoning information (`r1504`, `r1505`, correction at 00:43).

#### Why this direction is stronger now

The preceding three days supply the missing causal chain.

**December 24 established that particular heads matter.** Interventions in the real codec found that a small group of wider late-layer heads protected the transition into a valid answer. Transferring 17 heads changed the relevant log odds by +1.33, and removing them changed it by −1.39. An independently constructed A2 plan recovered much of the behavior (`E-0194`, r714 and r719).

**December 25 established that the behavior can be controlled separately from the widths.** A2F reached 82.6 natural accuracy by 8K against A2u’s 72.6. Moving the same forgetting dose to other heads reduced accuracy to 69.8. Even within the same layer and retention class, the destination mattered. Removing all residual noise from A2F yielded another 3.9 points [1.9, 6.2], which is evidence that precision can still matter once the behavior is chosen (`r1031`, `r1033`, `r1035`, step 80).

**December 26 established that timing changes the price.** Step 104 measured only 17% of the static state damage immediately after narrowing, rising to 67% after 1K–2K further tokens. Step 105 compared two actual orders. KV first cost 0.0277 nats against 0.0348 for state first, with essentially no difference after the widths met. There was no useful evidence for choosing a different order per text in that experiment (`r1159`, `r1175`).

That last observation is especially valuable. It suggests that much of the gain may come from **which memory is protected during the interval between successive downgrades**. It also supplies a strong simple rival. A fixed KV-first order already won the earlier replay. The new method must identify a case where a particular state group should go first and demonstrate why.

The original step 141 theory has already failed a useful test. Its retention formula predicted damage shares of .27/.67/.93/.99 against .17/.37/.49/.67 measured. Partner p70 also showed that damage to the protected group grows much more than the formula predicts. The researcher correctly dropped that prediction before using it to allocate anything (`plan.md:1132–1153`, `log.md` 02:48 and 03:11). The empirical order comparison should take its place.

#### What the literature leaves open

The closest published work makes the proposed distinction important.

- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs](https://arxiv.org/abs/2611.38968) finds weakly super-additive errors and strong task dependence. This is a serious argument for the simpler alternative of independently choosing state and KV precision. A joint method needs to demonstrate the value of the timing decision even when simultaneous errors are nearly additive.
- [PM-KVQ](https://arxiv.org/abs/2505.18610) already supplies progressive KV quantization under a memory budget. Step 138 confirms that it is a credible competitor here.
- [DAMP](https://arxiv.org/abs/2608.27513) already uses decay-aware mixed precision for recurrent state. The project’s own prior searches k39 and k40 also identify prior work on retention bias, stronger protection for slow heads and error feedback.

I found no direct demonstration in these sources of choosing a useful retention behavior, preserving it across operating widths and using measured exchange costs to order state and KV downgrades together. That is a plausible contribution. Its value still depends on finding an exchange that improves on the simple policies.

#### The cheapest decisive experiment

#### First, use the replay already in flight

Read step 141’s individual windows and both switch locations separately. Its present comparison uses 32 non-benchmark texts, 8-bit state and 3-bit KV. It compares slow, fast and unprotected state groups with two KV choices. The control that leaves the first 14 blocks alone is important because the KV track found that old blocks can be unusually valuable.

There is one correction needed before interpreting the result as a price. The state action frees 2,621,440 bytes. The ten KV blocks free 2,539,520 bytes. `code/read141.py:41` compares raw KL, giving the KV action approximately a 3.2% advantage in bytes retained. Normalize each arm by its actual released bytes inside every paired bootstrap draw. No new generation is required.

The current replay can still establish which actions are promising under its own conditions. It cannot establish the ordering at the newly chosen operating point. Its state constants come from separate uniform-width maps, its KV action is 3→2, and it does not bring the two paths back to a common allocation. The user subsequently specified a 4-bit KV start (`code/mk141.py:1–20`, `process/goal_sources.md`, 03:23).

#### Then test one real exchange

After the step 142 smoke verifies the retention and new-write gains, use the existing replay machinery for this comparison.

- Begin at 8-bit state + PW with the matched law and 4-bit KV.
- At the first binding point, lower either a group of unprotected state heads or an equal-byte set of KV blocks.
- At the next binding point, make the other downgrade. Keep the final allocation, starting state, text and subsequent schedule identical.
- Include the corresponding protected-head exchange as a mechanism control.
- Report paired integrated KL before the paths meet and the residual difference afterward. Use a common law-matched reference. Derive the schedule from calibration texts only and check the predicted order on separate texts.

The driver’s byte formulas make an exact exchange particularly convenient. Lowering 256 heads from 8 to 6 bits releases 1,048,576 bytes. Four 128-token KV blocks from 4 to 3 bits release the same amount, assuming the existing metadata and unchanged PW queue (`E-0194/code/mk141.py:8–17`, `E-0198/code/joint140h.py:28–34`). Verify the equality in the actual ledger before launching.

The most informative outcome would be cheaper state-first release outside the protected heads and cheaper KV-first release against those heads. That would give the allocator a reason to interleave the two memories. If KV first wins both comparisons across relevant horizons, keep the simple order. A complicated ranking would have little demonstrated value.

#### Finally, spend generation on the surviving policy

Use the N4 panel as the fast implementation check and N8 as the primary next test of practical benefit. N4 has 175 puzzles and only 25 mathematics items. The largest recent state effects were in mathematics, and the estimated room for fixed-law precision in N4 is under two points (`plan.md`, steps 140 and 142). N4 alone could therefore give a misleading impression of how much is available.

Compare the resulting policy with:

- HX1017 throughout and KV 4→3→2 when full.
- PM-KVQ with the same state and charged budget.
- The matched-law state with a fixed KV-first order.

The third control tells the researcher whether the joint search itself earns anything beyond changing the state law. Retain the static row as a reference under the user’s 00:5x instruction. Use natural answers, paired items, the same seeds and the same per-item memory limits. Report how often each policy actually makes its first exchange. Establish peak packed memory separately before claiming a deployable fixed-memory result.

I would require at least a two-point natural accuracy gain with a paired interval above zero over the strongest simple policy before expanding to N16, plus evidence that the chosen order contributes beyond the matched-law control. A wide interval remains unresolved. If only the law helps, pursue the state contribution separately and retain the simpler dynamic KV policy.

The existing step 141 budget is 3 GPU-hours for replay and 6 for generation. I would reserve another roughly 2–4 GPU-hours for the matched-law exchange replay, then prioritize one generated comparison against reusable controls. This is an estimate from the current job sizes, contingent on the driver and available cards. A complete two-seed N8 comparison may extend beyond this review window.

#### Where progress slowed

The main constraint is **carrying a known causal distinction into the next experiment**. The project has generated several good ideas. It repeatedly measured comparisons in which a change to the state’s behavior could outweigh the precision decision the experiment was intended to assess.

The December 25 intervention already demonstrated a roughly ten-point effect from changing forgetting at the same widths. Step 135, partner p66 and the 01:33 consultation all acknowledged that exact state was an unsuitable upper bound for natural accuracy. Nevertheless, the next joint comparison began with exact state, followed by an 8-bit start with its own behavior. The latter was a useful test of the user’s requested policy. Its loss has now made the need for matching explicit. The change that ends this cycle is to make the state law, verified write gains, actual first exchange, and counterfactual equal-byte action part of every allocation experiment’s specification.

The same issue affected execution in two concrete ways.

- **Superseded arms consumed resources.** The FP16-start step 139(a) continued after the user requested an 8-bit ceiling. Eight completed parts remained ungraded and eight running parts were stopped. The job ledger totals **2.78 GPU-hours** across r1616–r1636 excluding r1618, including work before the correction (`E-0194/jobs.jsonl`, `log.md` 02:25–02:41). The KV track also launched r16–r31 under the superseded 8-bit KV specification at 03:39 and cancelled them within a minute (`E-0198/log.md` 03:41). Both arose because an approved arm could still launch from an old specification. Put the current state ceiling, KV widths and experiment revision in a shared launch-time check.
- **The useful methodological test became ready late.** Four gs14 cards were reported free at 23:47 and again at 00:46 while the lead awaited the long-class comparison or a builder. Those snapshots do not establish continuous idle hours. The long comparison was legitimately useful, but the calibration replay did not depend on its outcome. Step 105 already supplied the order comparison and the user had requested a joint score in parallel on December 26. Prepare the paired exchange replay alongside generation whenever the next method depends on a memory trade. The move of eight pending N4 shards from Slurm to gs14 at 03:44 was appropriate (`E-0194/log.md:2848–2857`).

I found no other consequential missed evidence that changes the next decision. The corrections from p68 and p70, the KV track’s old-block evidence and the negative retrodiction were all applied promptly.

The strongest alternative remains **a fixed, behavior-preserving state with the best independent dynamic KV policy**. It has considerable support from both the literature and the current results. The equal-byte order experiment is the cheapest observation that could overturn it. It should be the next source of a method decision.


## The researcher's choice
{"review": "process/review/1227-0345", "time": "2026-12-27 03:50", "chosen": "D1 D2", "why": "All three reviewers and Codex c126 agree the state's law must be held before bits are priced. D1's free-bytes ceiling decides in one cheap arm whether precision above 4.4 bit has any room; run on the 410 hard items instead of N4 because controls AL and FH are on file there and right answers are at 42, so the ceiling cannot be hidden. D2's downward arm is the one unmeasured side and the only place a trade below the floor plan can come from. D3's equal-byte exchange follows only if one of the two shows room. Track kv's read-weighted lowering is asked after H and P are read. Not taken: a bias on the end-of-thinking token (user: no rule built on ending).", "test": "410 hard items, natural, right by 8,192, KV schedule of AL: 8 bit + PW with HX1017's law held, extra bytes free, minus AL (room if >= +3, interval above 0); 3.5-bit state with the law held minus AL (slope if loss under 2)", "blockers": {"B1": "read141.py P4 now per released byte inside every bootstrap draw, raw kept as a diagnostic; done before any output was read", "B2": "Step 141 no longer orders the queue: read only as growth curves; queue RQ held until a law-held state is verified in the running codec and shows room"}}
