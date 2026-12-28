# Research review 1228-2145 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-28 21:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1228-2145 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Do not pursue a label-free positive-value (beat-the-original) score in c167. Finish running Steps 224 (XW) and 225 (hP/hQ), compute 2612.12939's horizon correction on CPU, and run a 1.5 GPU-h closed-loop long-horizon replay on original texts for groups B (2b), C (3b), D (3b), V (3b), hP (3b), hQ (4b) to test whether closed-loop long-horizon error explains X's mispricing of 3-bit slow-dear heads vs 2-bit fast heads
- why: Beating the exact original model (W's +52 maths) cannot be scored by any fidelity metric and every outcome/forgetting/closing signal is barred by the user (05:15, 08:19, 21:44, G-89). Meanwhile, X's 2,048-token first-order price misprices 3-bit slow-dear heads (C/V: -39/-41.5 puzzles, priced .0159/.0146) against harmless 2-bit fast heads (B: 0.0, priced .010, 2.2 MB delayed to .87-.93 of length), while state-cut loss grows 1.45x over 10K tokens (Step 213) and X loses 8.3 puzzle points inside the .50 wall at N8
- evidence: E-0194/log.md r3168 (W1/W9 1.45 [1.27,1.74], KV 1.04), r3252 (B 2b 0.0), r3274 (C 3b -39.0, D 3b +5.5), r3280 (V 3b -41.5, W 2b +52.0/+3.5), r3191 (X ties GGA+PW@5 at .60 N4 75.2 vs 75.2), log.md 18:49 (N8 puzzles .80-.50 inside wall +8.3 [3.7,12.8]); c166/facts.md, c167/facts.md; goal_sources.md 21:44 and G-89
- test: 32 maths + 32 puzzle whole original texts (Step 216 harness): closed-loop KL/token and state readout error at 0-2K vs 6-10K for B(2b), C(3b), D(3b), V(3b), hP(3b), hQ(4b) compared against p164h and 2612.12939; plus 0.7 GPU-h 3-bit retention-restored fork on hP if Step 225 confirms hP <= -25 and hQ >= -5; cost: 0 GPU-h CPU + ~1.5 GPU-h closed-loop replay (+ optional 0.7 GPU-h codec diagnostic); conditional ~2 GPU-h N8 .50 paired accuracy run if replay passes
- decide: if closed-loop long-horizon KL/readout error separates harmful 3-bit cuts (C, V, hP) from harmless cuts (B 2b, D 3b, hQ 4b) by >= 3x where p164h fails and beats 2612.12939 then derive the closed-loop horizon-aware state price, rebuild the joint queue, and test at N8 .50 (and .60 N4 vs @5); otherwise stop fixed-text score work, check if the 0.7 GPU-h 3-bit codec fix repairs hP, and escalate to the user to choose between locking X + shared-slab VRAM/fresh/9B or lifting the pause on Step 203b shared batch pooling

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Do not chase a label-free "positive-value / beat-the-original" score in Round 6 (`c167`). Let the running Step 224 (`XW`) and Step 225 (`hP`/`hQ`) finish, and pivot the method contribution to the genuine, label-free quantization failure that Steps 213 and 219–223 just exposed: `X`'s short-window first-order price (`p164h`) catastrophically misprices closed-loop, long-horizon state error — underpricing 3-bit cuts on slow-dear heads (`C`/`V`, −39 to −41.5 puzzle points) by an order of magnitude while delaying completely harmless 2-bit cuts on fast heads (`B`, 2.2 MB free).**

#### Why this is the best next step (and why `c167` is a trap)

1. **Round 6 (`c167`) is chasing a mathematical contradiction under the user's rules.**
   - Step 223 (`r3280`) found a dramatic gain from cutting the 162 slow-cheap heads (`W`) to 2-bit: **maths +52.0 [44.5, 60.0], puzzles +3.5 [-3.5, 10.5]** on calibration items.
   - As [c167/facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/consults/c167/facts.md) itself notes, **this gain goes beyond the uncompressed original model** (exact 16-bit state gets 22.0% maths vs `hW`'s 74.0%). Therefore, **no fidelity/closeness score to the original model** (KL, NLL, Fisher, state error) can ever assign a positive value to cutting `W` — confirmed on file at 21:05 (`W` at 2-bit has first-order log-prob change `-.0002 [-.0007, .0003]`, expectation 0 on model-drawn text).
   - Every signal that *can* see a gain beyond the original is explicitly barred by the user: **accuracy/right-rate** (`12-28 21:44` and `G-89` in [goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L438)), **closing-token (`</think>`) alone** (`12-28 05:15`, [goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L352)), and **added forgetting** (`12-28 08:19`, [goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L384)). Moreover, `W`'s gain is driven by 2-bit quad dither's accidental **4.5–5.0% old-content leak per write** (Step 209 `r3086`; without dither, 2-bit loses only 0.07% old content) — i.e., disguised forgetting on math over-thinking (already published in `2611.40077` / `2612.29580`), and on calibration items `hW` already drops right-among-ended puzzles from 100% to 78% ([c166/facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/consults/c166/facts.md#L15)).

2. **By contrast, the harm side uncovered in the same experiments is a textbook, label-free, dynamic mixed-precision problem.**
   - **Time-held asymmetry (Step 213, `r3168`, 16:42):** State-cut loss per token grows **1.45× [1.27, 1.74]** from 2–4K to 10–12K tokens after a cut (`0.075 → 0.152`), whereas KV-cut loss is flat (`0.011`, ratio `1.04 [.93, 1.17]`).
   - **Severe mispricing of 3-bit slow-dear heads vs 2-bit fast heads (Steps 219, 221–223):**
     - `X`'s 2,048-token first-order price (`p164h`, [sched179.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/sched179.py#L29-L31)) scores third-quarter `C` (half-life 15–79 tokens) at 3-bit as **`.0159`** — **12× lower** than `C` at 2-bit (`.188`) and barely above fast quarter `B` (5–15 tokens) at 2-bit (`.010`).
     - Yet in actual calibration forks, `C` at 3-bit loses **−39.0 [−47, −31]** puzzle points (86% of 2-bit's −45.5, `r3274`), and `V` (175 slow-dear heads X stops at 3-bit) loses **−41.5 [−49.5, −33.5]** (`r3280`, dropping right-among-ended puzzles from 100% to 39%), while `B` at 2-bit loses **0.0 [−6, 6]** (`r3252`, 2.2 MB of free bytes that `X` leaves untouched until `.87–.93` of the length limit) and `D` at 3-bit gains **+5.5** (`r3274`).
   - **Real headroom in the deployed schedule:** Inside `.50`'s token wall at N8, `X` loses **8.3 puzzle points** to `.70`/`.80` (`X(.70) - X(.50) = +8.3 [1.8, 15.1]`, `X(.80) - X(.50) = +8.3 [3.7, 12.8]`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5140)). Protecting the 98 third-quarter dear heads (`hP`) at 4-bit instead of 3-bit costs only **~0.14 MB (~30 tokens of 2-bit KV)** — easily funded by cutting harmless fast `B` (2.2 MB) earlier.
   - **Unifying root cause of `X`'s failures:** `V` (−8.2 at N16), `T` (−7.0 at N4), and `C`/`V` at 3-bit (−39 to −41.5) all fail because `X` prices state cuts with a **short-window (2,048-token), open-loop, first-order approximation** that ignores closed-loop recurrent error accumulation and long-horizon growth.

#### Cheapest decisive test (~1.5–2 GPU-h, after reading Step 225 `hP`/`hQ`)

1. **CPU check first (0 GPU-h):** Read Step 225 (`hP` 98 third-quarter dear heads at 3-bit vs `hQ` at 4-bit) and Step 224 (`XW`). Compute the published **Beyond the Calibration Window** (`arXiv:2612.12939`) horizon correction on the existing head traces to serve as the static-horizon rival.
2. **Closed-loop long-horizon replay (~1.5 GPU-h):** Using Step 216's harness (original model's own whole long texts, 32 maths + 32 puzzles, so `source == original`), measure **actual closed-loop KL per token** (and state readout error `||Δy_t||^2` / norm ratio `||ΔS_t||/||S_t||`) at early (0–2K) vs late (6–10K) exposure for the six groups whose calibration accuracy is already known: `B` (2-bit: 0.0), `C` (3-bit: −39.0), `D` (3-bit: +5.5), `V` (3-bit: −41.5), `hP` (98 C-dear at 3-bit), and `hQ` (98 C-dear at 4-bit).
3. **Decide (freeze before running):**
   - **If closed-loop long-horizon KL (or state readout error) separates harmful 3-bit cuts (`C`, `V`, `hP`) from harmless cuts (`B` at 2-bit, `D` at 3-bit, `hQ` at 4-bit) by ≥ 3× where `p164h` fails** (and beats `2612.12939`'s static correction): derive the closed-loop, horizon-aware state price (against flat KV), rebuild the joint queue (which should naturally cut `B` early and hold dear `C` heads at 4-bit+), and run **one paired accuracy test at N8 `.50`** (plus `.60` N4 against GGA+PW @5 if N8 `.50` passes).
   - **If closed-loop long-horizon KL on original texts also fails to separate `C`/`V` at 3-bit from `B` at 2-bit and `D` at 3-bit:** fixed-text likelihood cannot predict state-cut accuracy; stop fixed-text score work, run the 0.7 GPU-h 3-bit codec diagnostic below, and then escalate to the user with the ceiling/baseline table to choose between (a) locking `X` + physical shared-slab VRAM + fresh-set + 9B verdicts or (b) lifting the 10:46 pause on the shared batch memory pool (`Step 203b`).

#### Comparison with alternatives

- **vs. Continuing `c167` (Round 6: label-free positive-value score):** Likely to burn another consult + prior + build cycle trying to extract a "beat-the-original" sign without accuracy, closing tokens, or forgetting. Even if Step 224 (`XW`) gains at N8 `.50`, its mechanism is dither-induced forgetting on math over-thinking, not a general dynamic precision rule.
- **vs. Strongest unmeasured alternative (inside single-text) — 3-bit codec defect on `hP` ([p110.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p110.md)):** If Step 225 confirms `hP <= -25` and `hQ >= -5`, the 3-bit failure could be a **codec defect** (accumulated 0.14–1.3%/write retention loss or coherent nearest-rounding + write-correction drift at 3-bit) rather than an intrinsic 3-bit precision limit. **Cheapest observation (~0.7 GPU-h):** one calibration fork of `hP` at 3-bit with retention restored (or write correction off) separates "fix the 3-bit codec" from "price 3-bit higher so the queue holds `hP` at 4-bit".
- **vs. Strongest unmeasured alternative (outside single-text) — Shared batch memory pool (`Step 203b`):** Still the largest structural prize (9–33% lower forecast damage, breaks the per-sequence `T_max` wall), but explicitly paused by the user at 10:46 ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L423)). Not worth running until the single-text harm-pricing test settles.

---

#### Progress

#### Last six hours (12-28 15:45 → 21:45) and three-day context (12-25 → 12-28)
- **Last chosen direction (`1228-1545`: D1's close-hazard reading on D3's arms + D2's free `.80` ceiling check):**
  - *Established:* (1) Step 213 (`r3168`, 16:42) proved **time-held growth** for state cuts (`1.45× [1.27, 1.74]` over 10K tokens) vs flat KV (`1.04`). (2) Step 216 (`r3220–r3225`, 17:10) showed close-hazard on the original's whole texts separated `V/X` (`.91 [.84, .96]`) and `X/R` on puzzles (`.90`) vs maths (`1.01`) where whole-text likelihood was flat (`1e-5` nats/tok). (3) Step 212 (`.70`/`.80` complete at 20:05) **refuted D2's single-text saturation premise**: pooled `.70`/`.80` − `.50` inside the wall looked flat only because maths (`−7.1`) and puzzles (`+8.3`) moved in opposite directions at N8 ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L5096)).
  - *Left open / never tested:* Close-hazard in Step 213b failed its frozen rule due to zero power (`0.03` closes/text); `2612.12939`'s static horizon correction (D3's rival) was never computed against the replay.
- **Baselines sharpened the contribution gap (Steps 211, 212, 214):**
  - Step 211 (arm `B`, 2-bit nearest): `−2.5 [−9.0, 4.0]` at N4 `.50` (`r3146`, open; `X` keeps 2-bit dither).
  - Step 212 (`.70`/`.80`): complete; at `.70` N16 `X` leads `N` by `+6.2 [1.0, 11.5]` (maths `+11.0`, no text hits full memory); other `.70`/`.80` cells tie `N`.
  - Step 214 (user baseline: PM-KVQ on fixed GGA+PW @4/@5/@6): at `.50` `X` leads by `+12.8` to `+18.5` (N4/N8), **but at `.60` N4 `X` TIES @5 (75.2 vs 75.2)** and is open at `.60` N8 (`+4.5 [-1.2, 10.2]`, `r3185–r3213`, 20:59). N16 is running.
- **Causal breakthrough via controlled forks (Steps 215–223):** Moved from an aggregate task split (Step 215: state cut maths `+37.0`, puzzles `−49.0`) to clean calibration-item isolation (Steps 219, 221, 223): **fast half `A+B` (384 heads, 4.4 MB) is free at 2-bit**; **slow-cheap `W` (162 heads) at 2-bit gives maths `+52.0`, puzzles `+3.5`**; **slow-dear `V` (175 heads) at 3-bit gives puzzles `−41.5`, maths `0.0`** (driven by third-quarter `C` at 3-bit, `−39.0`).
- **Three-day arc & root cause of current stall:** Over 12-25 → 12-28 the project went from static forgetting (`r1095`), to the unified queue `X` (`Step 179`), to ruling out 9 single-text tweaks, to isolating the two opposing state-cut mechanisms (`W` vs `V`). The chain is now weakest at **problem-to-constraint alignment**: after finding `W`'s +52 math gain, the search pivoted to finding a score for `W` (requiring an outcome signal barred by `G-89` and 21:44) instead of fixing the label-free pricing failure on `C`/`V` vs `B`.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

1. **Step 213b (`r3161–r3167`, ~2.8 GPU-h) had to be redone as Step 216 (`r3220–r3225`, ~3.6 GPU-h):** Step 213b ran on 64 texts sampled from arm `R` that were selected for *not closing before 13,568 tokens* (`log.md` 15:48, 16:42). That simultaneously measured `KL(R || arm)` instead of `KL(original || arm)` (invalidating `V` vs `X`) and left `0.03` expected closes/text (zero power for the frozen close-hazard rule).
2. **G-89 ("no accuracy/labels in the score") missed in `c165`/`c166`/`k66`:** The right-rate covariance score (`prior k66`, 21:08) was proposed and prior-checked before the user rejected it at 21:44 (`"정답률을 직접 사용하는방법이잖아"`). No GPU time was spent on `k66`, but `c165`/`c166` spent two multi-model rounds designing calibration-accuracy-fitted scores.
3. **Minor launch slips (<0.15 GPU-h):** `r3301–r3304` (21:19) launched without specs after `mk224b.py` aborted on its count check; `q179a50A0` (`r3273` vs Slurm `1942146`, 19:44) ran duplicated for 1 min during a gs14 move. (All other cancelled Slurm jobs were cancelled while pending at 0 GPU-h.)
- **Why these could happen and the one change that ends them:** Neither `code/send.sh` nor the consult `facts.md` template enforces pre-flight invariants. Add a 5-line gate: (a) pin the active user hard constraints at the top of every `facts.md` (no accuracy/labels in score, no added forgetting, no closing-token-only heuristic, single-text cap); (b) in `code/send.sh` / replay builders, assert spec file existence and (for replays) `source == original` and `expected_events >= 0.5/text` before submitting.

---

#### Material Uncertainties

- **Step 224 (`XW`) and Step 225 (`hP`/`hQ`) are still running:** If Step 225 shows `hQ` (98 C-dear heads at 4-bit) is *also* harmful (`<= -15`), protecting `C` requires 6-bit/8-bit (more bytes) or a codec fix; if `hP` is not the carrier (`> -10`), the −41.5 harm of `hV` sits in an interaction between `C` and `D` dear heads.
- **Step 214 N16 is still running:** Whether PM-KVQ on fixed GGA+PW @5 also ties `X` at `.60` N16 is not yet measured.
- **Charter deliverables remain outstanding:** Equal measured peak VRAM (shared physical state slab), locked fresh evaluation items, and Qwen3.5-9B transfer have not started.

## D2 (direction)
- next: Give round 6 one concrete label-free candidate: price per EFFECTIVE byte, where effective bytes = bytes freed + KV bytes a token x fall in expected remaining tokens (from unlabeled paired forks by half-life x price band), trigger = projected need at the expected end exceeds the cap; test it first on the fork files on disk; let step 224 finish as a cause test; tell the user r210 already answers most of the W4 reference row
- why: The maths gain is texts ending sooner and goes beyond the original (uncompressed 55.0 % unfinished at 16K, W4 66.9 %), so no fidelity score can sign it; the user rejected right-rate scores at 21:44; length is the one signed quantity that needs no labels and is the cap's own unit; X's price already separates harm (W .012 vs V .366); prior k64 found no published length forecast per cut under a cap
- evidence: log.md 12-24 11:16, 12:55 r210; step 215 r3179 maths +37.0 / puzzles -49.0; step 219 r3252; step 221 r3274; step 222 r3278; step 223 r3280 W +52.0 / +3.5, V 0.0 / -41.5; log 21:05 first-order sign -.0002 [-.0007, .0003]; c167/facts.md lines 25-26; goal_sources.md 21:44; prior k64 17:48; read215.py line 14 (stopped, length in every fork file)
- test: 0 GPU-h, frozen before reading: change in restricted-mean tokens for every fork cut set on file; pass = W shortens (interval off 0) while V and C at 3 bit do not, price per effective byte gives the accuracy sign in >= 8 of 9 calibration sets and beats price alone and half life alone, and D at 2 bit on puzzles is not ranked a gain; cost: 0 GPU-h for the reading; about 1.5 GPU-h for one zero-byte termination control fork pair; about 3 GPU-h for N8 .50 two seeds if it passes
- decide: if the reading passes then build the effective-byte queue with the projected-need trigger and run N8 .50 against X, with XW and a termination-penalty arm beside it; otherwise (D at 2 bit ranked a gain, or no better than price alone) state the method as unsigned, report XW only as a cause, and ask the user whether termination is to be equalised across arms

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1228-2145

#### Recommendation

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

#### Progress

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

#### Work bought on an answer partly on file

- **Rounds 3 to 5 (c164 to c166) agreed on retention and fidelity forms that the 12-24 record argues against.** Steps 220 and 222 (about 5 GPU-h by requested length) refuted them. I count about 34 GPU-h requested for steps 215 to 223, most of it well spent.
- **Why it could happen.** RESEARCH.md keeps the 12-24 findings in one line of "Results that hold". The "beyond the original" fact enters the consult facts only in round 6. I could not see the long lines of the c163 to c165 facts files, so they may mention it.
- **The one change.** Each joint round's facts.md opens with the reference rows: original and W4-only, unfinished and right, r210.
- **The W4 reference row, owed since 12:0x, is largely answered by r210** (one seed, 160 maths). Tell the user so rather than wait.

#### Uncertainties

- I did not open the fork result files, so whether D at 2 bit shortens puzzles is unknown.
- The log ends at 21:44, with step 224 and step 225 not yet read.
- Band-level length estimates may be too coarse for 768 heads (the lead's power note, 17:31).
- GPU-hours are requested run lengths, not measured.
- I ran no code and wrote nothing.

## D3 (direction)
- next: Finish step 224 and add one N8 .50 arm that lowers W immediately while replaying X's original KV and other state transitions, reserving the released bytes. Screen the round-6 unlabelled history-dependence hypothesis on existing calibration forks in parallel.
- why: A beneficial state cut before memory fills would be a distinctive dynamic mixed-precision contribution. XW currently changes both state timing and KV timing, and accuracy cannot be used to construct the score.
- evidence: E-0194/log.md steps 220 and 223, r3264-r3267 and r3280-r3283: W maths +44.5 and +52.0, puzzles -8.5 and +3.5. Step 214 r3191: X ties fixed GGA+PW @5 plus PM-KVQ at 75.2 at N4 .60. Step 224 at 21:08 releases 1.87 MB and delays KV cuts 190-300 tokens. goal_sources.md G-89 and 21:44.
- test: Compare X, early W with X's unchanged remaining schedule, and running XW on identical N8 .50 items, seeds and deadline. Read paired total and task accuracy, unfinished and ended-wrong answers. Require a label-free score to predict the W, expensive slow-head and retention-quarter contrasts without fitting before building it.; cost: About 1.6 additional GPU-hours for the two-seed timing control. Existing calibration continuations support the initial unlabelled screen, with additional replay cost dependent on available logits.
- decide: If isolated early W gains at least 3 points with a positive paired lower bound and puzzle loss at most 5, pursue a prospective label-free early-cut rule and confirm at .60; if only reallocation gains, pursue allocation timing; if puzzle damage dominates or neither gains, use step 225 to distinguish retention loss from accumulated fresh error and retire the early-W method claim.

### D3: the reviewer's whole analysis (read it all before choosing)

#### Make the timing of state compression the next contribution test

**Finish step 224, then isolate the benefit of lowering selected state heads early from the benefit of spending the released memory on KV.** This is the most promising route to a method of the project's own in the next six hours.

The important discovery today is that a state compression decision can improve generation even when memory is still available. X cannot represent that possibility. Its price is nonnegative, and its search waits until memory fills. Changing that decision could be a substantive contribution to dynamic mixed precision.

The evidence is unusually strong for an opportunity, but still insufficient for a method. The user specifically rejected using accuracy to construct the score at 21:44. Keep that distinction throughout the next investigation.

#### What changed in six hours

The biggest advance came from letting the model generate freely after a controlled intervention. This changed the understanding of the problem considerably.

| Intervention | Maths change | Puzzle change | Evidence |
|---|---:|---:|---|
| All state heads lowered to X's final widths | +37.0 | −49.0 | Step 215, 17:19 |
| Fastest half of heads to 2 bits | −1.5 | +3.5 | Step 219, r3252 onward |
| Third quarter by retention time to 3 bits | −3.0 | −39.0 | Step 221, r3274 |
| Slowest quarter to 2 bits | +47.0 | −32.0 | Step 219 |
| 162 slow heads X considers cheap, to 2 bits (W) | **+52.0** | **+3.5** | Step 223, r3280–r3283 |
| 175 slow heads X considers expensive, to 3 bits | 0.0 | **−41.5** | Step 223 |

Changes are percentage points against the corresponding unlowered reference. Step 215 used benchmark prefixes at 6,144 tokens. The remaining rows used calibration prefixes at 2,048 tokens. These are unconstrained forks, so their magnitudes cannot be projected directly onto the main benchmark.

Three findings matter.

1. **The existing price contains useful information.** It separates two groups of slow heads with dramatically different consequences. Retention time alone failed that distinction.
2. **The existing search uses that information incompletely.** W typically reaches 2 bits at 92–100% of the length limit. Much of its potential effect consequently arrives after generation has already ended or nearly exhausted the budget.
3. **Finishing earlier is insufficient as an objective.** In step 215, only 15.8% of ended puzzle answers were correct after the full state cut. In step 223, W's ended puzzle answers were 78% correct against 100% for the reference. A method can improve completion while damaging reasoning.

The independent benchmark intervention supports the W finding, though with a warning. W alone gained 44.5 maths points [36.0, 53.0] and lost 8.5 puzzle points [−17.0, 0.0] in step 220, r3264–r3267. The direction of the maths effect replicated across items and fork positions. Puzzle safety remains open.

#### The main benchmark established where a better method is needed

The new fixed-state GGA+PW with progressive KV comparisons are particularly valuable.

| Setting | X | Best measured fixed GGA+PW with PM-KVQ | Difference |
|---|---:|---:|---:|
| N4 .50 | 64.2 | 47.8 | +16.5 |
| N8 .50 | 58.2 | 45.5 | +12.8 |
| N4 .60 | 75.2 | 75.2 | 0.0 |
| N8 .60 | 66.5 | 62.0 | +4.5 [−1.2, 10.2] |

Source: `experiments/E-0194/log.md`, 20:59, steps 214, r3185, r3191, r3202, r3208. Differences use unrounded measurements.

At .70, X showed a lead over PM-KVQ on 8-bit state at N16, +6.2 [1.0, 11.5]. At .80 it showed no lead at any length. The stronger .60 fixed-state rival is especially important because it removes much of the advantage available from simply utilizing memory better.

**N8 .50 is the right discovery cell. N4 and N8 .60 are the consequential confirmation cells.** A method that improves those comparisons would answer the user's 15:50 concern much more convincingly than extending the .50 baseline table.

These remain development results under a memory ledger. The charter's equal measured peak-memory requirement, fresh evaluation and model transfer remain outstanding.

#### What the previous review's direction established

The researcher followed the combined recommendation from the 15:45 review and moved beyond it appropriately.

- **The initial closing-probability test failed.** Step 213b, r3161–r3167, obtained V/X .91, T/X 1.18 and O/X .97. T had the wrong sign. The selected traces contained only .03 expected closes per text. Selecting traces known to remain open through the measurement interval removed much of the information needed for this question.
- **The corrected replay recovered a real signal.** Step 216, r3220–r3225, used whole original traces. V/X closing probability was .91 [.84, .96] while the average likelihood difference was effectively zero. O still had the wrong sign and T was indistinguishable. B's forecast was +1, measured −2.5 [−9.0, 4.0] at N4 .50, r3146–r3147.
- **Exposure time matters.** Step 213, r3168, found 1.45 times [1.27, 1.74] as much late state loss after a long exposure as after a short exposure. KV's corresponding ratio was 1.04 [.93, 1.17]. This is evidence that the duration of a state cut belongs in the model.
- **The larger-cap check localized the opportunity.** At N8, inside the .50 deadline, moving to .80 improved puzzles by 8.3 [3.7, 12.8] and changed maths by −2.7 [−9.3, 3.8]. N16 did not reproduce the split (`log.md`, 18:49–19:36).

The last review's closing hypothesis therefore survives as a diagnosis of some failures. The new free-generation evidence rules out its use as the sole criterion. The researcher made the right move by progressing from replay to interventions.

#### Why the project has been slower than the ideas warrant

The weakest link is converting a discovered mechanism into a decision that can be made before seeing accuracy.

The preceding three days show a recurring pattern.

- On December 25–26, steps 91 and 97 established that changes in the state write law affect both solving and finishing. Step 97 showed that the heads implicated in finishing also affected broken answers.
- On December 26, step 121 and consultation c117 raised the problem of full-size codec perturbations behaving differently from infinitesimal sensitivities.
- On December 27, step 148 established that postponing state compression gained 4.0 [1.0, 7.0] at N8 under the earlier codec and write law. Changing KV history alone gave +0.5 [−2.8, 3.8].
- Today, steps 215–223 showed why a universal preference for postponing state compression is inadequate. Some heads benefit from early exposure to their compressed dynamics, while others suffer severe damage.

These records suggest a stronger research question than estimating a more accurate average damage per bit.

**When should a recurrent state change precision voluntarily, before memory pressure requires it?**

There is also an important mathematical limit. For an unlabelled continuation distribution, changing the unknown definition of correctness can reverse the sign of every accuracy difference while leaving the observed distributions unchanged. A label-free score needs an explicit assumption linking a measurable property of generation to useful reasoning. Round 6 correctly recognizes this (`process/consults/c167/`, especially the Codex and Fable answers).

The round-5 replacement using covariance with correctness violated an existing user requirement. G-89 already states that accuracy cannot define, calibrate or train the cost (`process/goal_sources.md:124`). The new objection at 21:44 reaffirmed it. The proposal was abandoned before implementation, so there was no GPU loss. The procedural fix is to put the allowed inputs of the score in every blind idea prompt before authors derive their proposals. Round 6 has already done this.

#### The decisive experiment

Step 224 is a useful opportunity test. Its implementation also reveals exactly what additional comparison is needed.

`experiments/E-0194/code/mk224.py` lowers W from the first generated token and returns 1.87 MB to the allocator. The 21:08 record says this postpones KV cuts by 190–300 tokens. Consequently, XW changes both recurrent dynamics and KV precision history.

Add **one control**, keeping the original X schedule except for W.

| Arm | W timing | Other state and KV decisions |
|---|---|---|
| X, existing | When selected by X | X |
| Early W, reserved bytes | First generated token | Replay X's original schedule exactly |
| XW, running | First generated token | Reallocate released bytes through X |

For the middle arm, remove W's subsequent state transitions from the original schedule, retain every other transition and preserve X's original deadline. Verify the resulting memory trace before launch. Unused bytes are intentional in this diagnostic.

The two paired differences then have clear interpretations.

- Early W minus X measures the effect of early state compression with everything else held fixed.
- XW minus early W measures what is gained by reallocating those bytes, conditional on early compression.

Run N8 .50, the same 200 items and two seeds, natural answers. Retain step 224's frozen primary decision and report paired task differences, unfinished answers and ended-wrong answers separately. Approximately **1.6 GPU-hours** for the additional arm, using the resource estimates of r3285–r3286.

My forecast is that early W alone accounts for most of any maths improvement, with a meaningful risk of puzzle damage. The prior KV-history result and the modest 190–300-token postponement motivate that forecast, though the earlier codec differs.

**What each result changes**

- If early W alone gains at least three points overall with a positive paired lower bound and puzzle loss within five points, pursue a label-free criterion for beneficial early state transitions. Confirm at .60.
- If only XW gains, concentrate on the allocation opportunity created by releasing cheap state bytes. There is little reason to pursue a signed theory of improved reasoning from that result.
- If early W helps maths and materially harms puzzles, investigate selective protection of vulnerable state heads. Do not optimize for shorter texts.
- If neither gains, abandon the early-W method claim. The large unconstrained fork effects have failed to transfer to the deployment decision.

The first comparison is particularly important because the user's stated concern is that existing gains arise from poor memory utilization by rivals. It directly tests whether there is a separate contribution.

#### How to search for the label-free rule in parallel

Of the round-6 proposals, I would give the first cheap test to **excess dependence on a continuation's own history**, proposed independently in `process/consults/c167/codex/answer.md`.

The assumption is that useful deductions tend to persist across independent continuations of the same problem, while some unnecessary repetition is specific to the particular continuation. A compression intervention that reduces the latter while preserving shared predictive information could be beneficial.

This is speculative, but it has an important advantage over the current signed-gradient proposal. Its reference differs from the model's own sampled next-token distribution, so its expected first-order effect need not vanish.

Use the existing paired, ungraded calibration continuations. Freeze the statistic and its normalization before inspecting its relation to the group results. Test the group interventions first, using the actual codec at full perturbation size. Require the following predictions without fitting:

- W at 2 bits has positive value on maths.
- The expensive slow heads and third quarter at 3 bits have negative value on puzzles.
- The slowest quarter at 2 bits changes sign across tasks.
- The two fastest quarters have comparatively little effect.

The existing groups provide a retrospective rejection test only. A successful score still owes a prospective prediction on previously unmeasured head subsets, followed by a per-head allocation test. Do not tune a threshold or choose a head count from the observed accuracy differences.

The external evidence supports investigating this mechanism, with limited confidence. [Quantization Inflates Reasoning](https://arxiv.org/abs/2606.25519) reports longer reasoning accompanied by more intermediate steps and semantic repetition across several domains. It also finds inconsistent accuracy-length trade-offs from prompting and sampling. Its interventions concern low-bit model quantization, so it does not establish the proposed mechanism for recurrent-state precision.

The most likely failure is that legitimate deductions also depend on their particular reasoning history. If the cheap group test fails, end this line before building a per-head implementation.

#### Strongest alternative

The strongest alternative is protecting the expensive third-quarter heads against the damage of repeated 3-bit writes.

Step 225 is already buying the first observation. It compares the 98 implicated heads at 3 and 4 bits, with the remainder at 8 bits (`code/mk225.py`, r3297–r3300 and replacements r3309–r3310). If 3 bits reproduce the puzzle collapse and 4 bits remove it, the next discriminating observation is the same 3-bit intervention with the measured retention error compensated, keeping the quantization width fixed.

This matters because partner p110 corrected the earlier retention estimate. The third quarter's median lost old content is .14% per write, its 90th percentile .49%, and its maximum 1.3%. The earlier .07% figure belonged to a different group. A few damaging heads could still explain the result (`log.md`, 21:10).

If restoring retention repairs puzzles, derive the correction from the deployed write law. If it does not, investigate accumulated fresh error and its readout. A hand-selected 4-bit floor alone would remain an empirical workaround.

I rank this second because the severe puzzle collapse occurs under simultaneous unconstrained cuts. The main X schedules have much less exposure, and the observed N8 puzzle opportunity inside the common deadline is about eight points. Early W addresses the considerably larger unresolved maths deficit.

#### Making the next six hours faster

The project is generating good ideas. The blind rounds and partner readings produced several decisive corrections this window. The most useful process change is to prepare the distinguishing control when the opportunity experiment is specified.

- The 15:50 decision already recognized that V's initial queue required a separate arm. Apply the same reasoning to XW's released bytes now. The intervention and its control can run concurrently.
- Retain the calibration design from step 219. The earlier close replay selected against observing the event it needed, and step 213b used R-generated traces for a likelihood comparison that could not establish distance to the original. Record generating model, selection condition and expected event count before launching future replay studies.
- Make successful specification generation a dependency of job submission. Steps r3301–r3304 were submitted after `mk224b.py` stopped at a count check. `jobs.jsonl` records only **0.014 GPU-hours** lost, and r3305–r3308 replaced them promptly. The fix is a single checked build-and-submit sequence.

The apparent duplicate hP1 and hQ1 launches were accounted for. `jobs.jsonl` marks r3297 and r3299 cancelled before GPU execution. The six moved N16 baseline jobs were also cancelled while pending. I found no consequential duplicate completed accuracy purchase or evidence sufficient to charge material idle GPU-hours in this window.

The newest resource instruction permits all eight gs14 cards and continued full Slurm use (`process/goal_sources.md`, 21:18). Keep the N16 baseline work at its requested lower priority. The remaining time is sufficient to run the timing control, screen an unlabelled hypothesis and condition the next diagnosis on step 225.

At the latest record available to this review, 21:44, steps 224 and 225 had no recorded verdict. Neither running step is invalid for its stated diagnostic purpose. The unresolved issue is what can legitimately be inferred from a successful result.


## The researcher's choice
{"review": "process/review/1228-2145", "time": "2026-12-28 21:59", "chosen": "own: D1's core first (step 227, running: same given texts, which tokens lose under harmful and harmless cuts), then D3's control if needed", "why": "All three reviewers and p111 agree the maths gain is ending sooner and lies beyond the original, so no label-free closeness score can sign it, and the user refused both right-rate scores and ending as a criterion. The harm side is label-free and mispriced: C and V at 3 bit cost 39 to 41 puzzle points at the price of harmless cuts. D3's split of early cut from freed bytes is had for free from texts that end before X's first cut; the 1.6 GPU-h arm only if that leaves it open. D2 pays for shorter texts, refused as a criterion.", "test": "Step 227: smallest loss of (V3, C2, C3, D2) at least 2 x the largest of (A2, W2, D3) at digits + values, against the same for all tokens and X's price; then a frozen forecast for hP, hQ (step 225) before any per-head build"}
