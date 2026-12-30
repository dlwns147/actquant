# Research review 1230-2145 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-30 21:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1230-2145 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>" [--for <the investigation that owes it>] --blocker B1="<done: how it was resolved | what will be done: it is owed until then>" --blocker B2="<done: how it was resolved | what will be done: it is owed until then>" --blocker B3="<done: how it was resolved | what will be done: it is owed until then>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: The mixed-period implementation has failed its numerical correctness test, so its generation results cannot yet support the method.
- evidence: E-0194/runs/r4013/log.txt:18-27 reports stored matrices moving without a fold from write zero, output relative error 3.1 at the 99th percentile and mixed unit FAIL.
- fix: Trace the first differing head at write zero against the reference, correct the discrepancy and require the mixed-period unit test to pass.

## B2 (blocker: the running step may be invalid)
- claim: The generation smoke test cannot construct the new fill schedule because capacity estimation uses the old write-rule validator.
- evidence: E-0194/code/pkv179k.py:120 omits the write rule, code/joint317.py:17-23 defaults to each, runs/r4013/log.txt:83-105 fails at token 750 before any kernel launch.
- fix: Pass the row's write rule into the capacity-estimation table constructor and rerun the generation smoke test.

## B3 (blocker: the running step may be invalid)
- claim: The current implementation cannot demonstrate an equal measured peak memory saving from reducing the write buffer.
- evidence: E-0194/code/fill317.py:1-6 retains eight physical slots and can temporarily retain more pending entries than charged. log.md 19:47 records the additional old queue allocation.
- fix: Keep numerical replays explicitly provisional. Reclaim the released storage physically, account for pending writes during transitions, remove unused queue storage and measure peak memory before claiming an equal-memory gain.

## D1 (direction)
- next: Finish r4007-r4012 (Step 317b), run sched317.py valid/forecast plus a 0-GPU-h per-head decay check of the P^-0.5 law, and gate the (bits, slots) line on Step 317d (mk317h.py: G vs pair vs plain swap S vs P1+ on 16 unseen texts) plus a 2-bit nearest-vs-dither fill check BEFORE debugging kern317.py (r4013). Once Step 317d picks the winner (pair, S, or G), close owed #1 (fill-matched rivals on 720 counters) and owed #2 (free duplicate write queue for equal measured peak) alongside real-queue answers.
- why: 3b+3s beats 2b+8s by 8.3x whole-state KL at equal bytes and frees idle slots for +256-400 tokens of reach, directly addressing both Contribution 1+2 (user 20:29) and the cap-ending bottleneck that made G lose -3.5 on N8 maths/puzzles despite -37% KL. Gating on Step 317d avoids debugging a 4-period ring kernel if the zero-search swap S gets the same gain, while owed #1/#2 prevent crediting published fill gains to our allocator.
- evidence: read317.txt (3b+3s 19.12 vs 2b+8s 158.88 m nats; 4K/8K last plans .897/.862; 8b P1 .40; ls/norm dead 11-54x), fc317b.txt (KL x.81-.90, +256-400 reach at .50), r3905-r3912 (G/X KL .723/.634), r3913-r3926 (N8 G-X -3.5/-4.5; counters +3.8 [2.0, 5.8]), grade308.txt (state/KV rate flat over 16x), r4013/log.txt (kern317 u317 & pkv179k wr smoke fail), owed.jsonl #1-#2, #8-#9.
- test: Step 317d (mk317h.py, 16 unseen texts 16-32, G vs pair vs S vs P1+) + 2-bit nearest-vs-dither under fill on Step 317a's 8 texts + CPU check of D_h(b,P) vs 1/(1-a_h^(2P)) on p317_*.npz.; cost: ~1.0 GPU-h (0.8 GPU-h for Step 317d + 0.2 GPU-h for 2-bit dither check; 0 GPU-h for sched317 valid/forecast and per-head decay check).
- decide: if pair/G <= .92 (upper < 1 at N4 & N8 .50, N4 .60 <= 1.02) and pair/S < 1 (upper < 1 at N4 or N8) then fix kern317.py/pkv179k.py, run real-queue KL vs G and S, then test counters/N8/KOR answers with owed #1 and #2; if pair/G <= .92 but pair/S >= 1 then adopt the plain 3b+3s swap S without a 4-period engine and close owed #1 and #2; otherwise if 2-bit nearest cuts all-2 P9 KL >= 15% switch 2-bit fill to nearest and re-check G, else close owed #1/#2 on G and escalate the ceiling to the user.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish the running Step 317b pricing and 6-bit controls (`r4007–r4012`), gate the `(bits, slots)` line on Step 317d (`mk317h.py`) *before* spending time fixing the failed `kern317.py` engine (`r4013`), and use the already-computed `p317` price files to separate the `period^-0.5` scaling by head decay (0 GPU-h) while testing 2-bit dither off under `fill` (~0.2 GPU-h).** If Step 317d passes its `pair / G <= 0.92` and `pair / S < 1` bars, fix `kern317.py` / `joint317.py`, run real-queue KL + answers (720 counters `.50`, N8 `.50` maths/puzzles, KOR-Bench Logic `.50`), and **close the two owed `fill` reality checks (`owed #1` matched-codec `fill` rivals on counters; `owed #2` freeing the duplicate write queue for equal measured peak)** before crediting either `fill` or `(bits, slots)`.

#### Why this is the best way forward
1. **Step 317a (`r3995–r3998`, [read317.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read317.txt)) found the first genuine lever that unites Contribution 1 (joint dynamic score + search) and Contribution 2 (dynamic mixed-precision state quantization) from the user's 20:29 goal ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L466)).**
   - Under `fill`, uniform `3-bit + 3 slots` (7,448 B/head) costs **19.12 m nats/tok** versus **158.88 m nats/tok** for `2-bit + 8 slots` (7,488 B/head)—an **8.3×** reduction at equal bytes. Even `3-bit + 0 slots` (6,656 B/head) costs **37.59 m nats/tok** (4.2× lower while saving 832 B/head).
   - Meanwhile, 8-bit slots are idle (`0.40` vs `0.14` m nats), spending 1.62 MB uniformly on heads that do not need buffering.
   - Unlike uniform `fill` (`G`), which is published (PACE `2610.29545` Fig. 4, LeapQuant `2609.38166`), dynamically trading `(bits, slots)` per key-head pair alongside KV in one queue is open ([k97/answer.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/prior/k97/answer.md)).
   - Crucially, it directly attacks the **two weaknesses that held `G` back**: on N8 `.50` maths/puzzles, `G` lost `-3.5 [-9.8, 2.8]` solely from hitting the cap earlier (right-among-both-ended was identical at 97.1% vs 97.1%; [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6421)). Freeing idle slots buys **+256 to +400 tokens of reach** at `.50` alongside **10–19% lower forecast KL** ([fc317b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/fc317b.txt)).

2. **Do not debug `kern317.py` (`r4013`) before Step 317d (`mk317h.py`) separates search from the plain swap (`arm S`).**
   - `r4013` just failed at 21:45 ([r4013/log.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/runs/r4013/log.txt)) with two distinct bugs: `u317` failed mixed-period invariants (`'the stored matrix of a head moved without a fold'`, 99% fold diff 1.2) and `s317e` crashed in `pkv179k.py:120` because `TAB(...)` did not pass `wr` to `Unit317.__init__` ([joint317.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/joint317.py#L22)).
   - Step 317d ([mk317h.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk317h.py)) already compares `G`, `pair` (full 4-period hull), `P1+` (≥ 1 slot, preserving PW), and `S` (the zero-search rule: swap 2-bit pairs to `3b+3s`) on 16 unseen texts (`16–32`) using the existing held-plan runner (`run317.sh`) in **~0.8 GPU-h**.
   - If `pair` does not beat `S` (`pair / S >= 1`), a 4-period dynamic ring engine is unnecessary—a far simpler 2-mode (`8s` / `3s`) codec captures the gain. And comparing `P1+` vs `pair` tells the user exactly how much `K = 0` is worth before they decide whether PW may drop to 0 slots ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L402)).

3. **Zero-cost theory win for G-32 (`deliverable: math`): explain why `read317.txt` saw `period^-0.5` instead of `period^-1`.**
   - `read317.txt` rejected the `1/period` law because whole-state KL fell by only ~3× from `P = 1` to `P = 9` (`2.91×` at 3b, `3.42×` at 4b).
   - That sum pools **fast heads** (half-life 1–15 tokens, where steady-state variance $1/(1 - a_h^{2P}) \approx 1$ is independent of $P$) with **slow heads** (where $1/(1 - a_h^{2P}) \propto 1/P$). Checking $D_h(b, P)$ against $1/(1 - a_h^{2P})$ per head on the already-saved `p317_{1,2,4}` and `p300` files costs **0 GPU-h**: if it holds per head, we gain a derived, parameter-free cost model for `(b, P)` (CHARTER G-32); if slow heads *themselves* scale as `P^-0.5`, that proves correlated/systematic fold error and directly motivates fixing the 2-bit fold rounding.

#### Cheapest decisive test (~1.0 GPU-h after `r4007–r4012`)
1. **0 GPU-h (CPU, immediately when `r4007–r4012` finish):** Run `sched317.py valid` and `sched317.py forecast`, plus a 10-line check of `D_h(b, P) / D_h(b, 9)` stratified by head half-life $a_h$.
2. **~0.8 GPU-h:** Run Step 317d ([mk317h.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk317h.py), 16 unseen texts `16–32`, arms `G`, `pair`, `S`, `P1+`).
3. **~0.2 GPU-h (parallel, strongest unmeasured codec alternative):** Add two held-plan rows on the 8 texts of Step 317a (`meas299b.py`) testing **2-bit nearest rounding vs quad dither under `fill`** (`all 2 P9` and `4K/8K plain`). Under `each`, dither was kept for single-step dead zones (`B - X = -2.5 [-9.0, 4.0]`, step 211); under `fill`, 9 writes accumulate in FP32 before folding, so quad dither may be adding avoidable variance to the 158.9 m-nat 2-bit cliff).

**Decision rule:**
- If `pair / G <= 0.92` (95% upper < 1 at N4 & N8 `.50`, N4 `.60 <= 1.02`) **and** `pair / S < 1` (upper < 1 at N4 or N8): fix `kern317.py` and `pkv179k.py` (`wr` pass-through), run real-queue KL vs `G` and `S` (`owed #9`), then test answers (720 counters `.50`, N8 `.50` maths/puzzles, KOR Logic `.50` with fidelity/ends/right split) alongside `owed #1` (`fill` rivals) and `owed #2` (freeing the duplicate queue).
- If `pair / G <= 0.92` **but** `pair / S >= 1`: drop the 4-period search engine and adopt the simple `2b+8s → 3b+3s` swap (`S`) as the codec upgrade on top of `G`, then close `owed #1` and `owed #2`.
- If `pair / G > 0.92` and 2-bit nearest beats dither by ≥ 15% on `all 2 P9`: switch 2-bit `fill` to nearest and re-check `G` vs `X`; if both fail, stop local `(b, P)` tuning, close `owed #1` + `#2` on `G`, and escalate the evaluation/goal ceiling to the user.

#### Comparison with continuing as-is and alternatives
- **Vs. continuing as-is (debugging `kern317.py` in parallel right now):** Fixing `u317`'s kernel bug before Step 317d answers `pair / S` risks investing engineering time in a 4-period ring kernel that `S` could render unnecessary in 20 minutes. Gate the engine fix on Step 317d.
- **Vs. pausing Step 317 to run `owed #1` (`fill` rivals) and `owed #2` (measured peak) first:** Running `owed #1` (~2 GPU-h, already coded in `fillr300.py`, pending user question 4) right now is defensible, but Step 317d is cheaper (~0.8 GPU-h) and determines *which* `fill` candidate (`pair`, `S`, or `G`) should be compared against those `fill` rivals and packed into the final engine. Run `owed #1` + `#2` immediately once Step 317d selects the candidate.
- **Strongest unmeasured alternative:** **2-bit nearest vs quad dither under `fill`** (folded into step 3 above, ~0.2 GPU-h). Outside that, Claude's **row-gain rescaling at fold** (`ls`/`norm`) was already killed in Step 317a (`11×` to `54×` worse, [read317.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read317.txt#L17-L20)), and **global state/KV reweighting** was flat over 16× in Step 308 ([grade308.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/grade308.txt)).

---

#### Progress

#### Last six hours (15:45 → 21:45, Dec 30) and the last chosen direction
The researcher's 15:56 choice (`room first on longer counters (step 304), with fill in it; exact-state replay for F and G; the write period a head as the next candidate`) was executed and produced clear, decisive answers:

| Line / Step | Run IDs & Files | Result | What it settled / left open |
|---|---|---|---|
| **Exact-state real-queue replay (300e)** | `r3905–r3912` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6360)) | `F/X`: **0.783** (N4), **0.654** (N8); `G/F`: **0.923** (N4), **0.969** (N8); `G/X`: **0.723 / 0.634** | **Settled:** `fill` + re-priced `G` cleanly cut real-queue KL by 28–37% against exact state. Resolved `1230-1545` B1/B2 via `pairsx.py`. |
| **720-line counters `.50` (304 → 305b)** | `r3901–r3903`, `r3915–r3917`, `r3926` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6412)) | `UL` 54.1%, `ZL` 53.1%, `X` 44.9%, `G` **48.7%** (`G - X` **+3.8 [2.0, 5.8]**) | **Settled:** `G` gains on long counters, mainly by preventing format collapse (`8` vs `77` breaks); recall on mutually readable lines `+1.3 [-0.3, 2.9]` open. **Left open:** `fill` rivals (`owed #1`). |
| **N8 maths + puzzles (305a)** | `r3913–r3914`, `r3918–r3921` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6421)) | `.50`: `G` 54.8, `F` 55.5, `X` 58.2 (`-3.5 [-9.8, 2.8]`); `.60`: `G` 62.0 vs `X` 66.5 (`-4.5 [-9.5, 0.5]`, puzzles `-10.1`) | **Settled:** `fill` does not raise main-task accuracy; right-among-both-ended is identical (`97.1 / 97.1`), gap is ending later at the cap. |
| **Published non-maths task search (306, 307, 309, 310)** | `r3927–r3994` ([read310.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read310.txt)) | Only **KOR-Bench Logic** (210 fresh items, thinking on: 96.7% end, 56.7% right) passed. `.50`: `U` 57.7, `X` 51.9, `G` 54.8, rivals 47.1–50.0 (no lead shown). `.60`: `X` 59.1 vs rivals 48.6–55.8 (beats 4b only). | **Left open:** KOR forced-answer content check (`owed #3/#6`); no published content task yet separates `X`/`G` cleanly from best rivals without cap-ending confounds. |
| **State/KV rate under `fill` (308)** | `r3973–r3975` ([grade308.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/grade308.txt)) | `K×4` +0.62, `KV×4` -0.72, `KV×0.25` +0.60 (98.3% CIs cross 0) | **Settled (flat):** global state/KV multipliers move ≤ 0.6 pts of the 5.4-pt gap. |
| **Joint `(bits, slots)` under `fill` (317a/b/e)** | `r3995–r4013` ([read317.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read317.txt)) | `3b+3s` beats `2b+8s` by **8.3×** whole-state KL (19.1 vs 158.9) and **0.897 / 0.862** in 4K/8K last plans; `1/P` law fails (`~P^-0.5`); row rescale dead (`11–54×`). `317b` finishing; `317e` (`r4013`) failed smoke. | **Left open:** Step 317d (`pair` vs `S` vs `G` vs `P1+`), real-queue KL, answers, measured peak. |

#### Three-day context and root cause of what holds the work back
- **Dec 27–28:** Built `X` (one greedy queue over state heads and KV heads), beating static/KV-only baselines at `.50` mostly via reach.
- **Dec 29:** Exposed `right ≈ ended` and the forgetting confound; built interleaved counters (`X` +11.1 / +7.7 pp over rivals); hit a wall on head-level order search.
- **Dec 30:** Closed 81 alternative orders, identified **every-write state rounding** as the codec bottleneck (`fill` cuts real-queue KL 28–37% and fixes 6/4/3-bit price calibration), and opened the **joint `(bits, slots)`** axis (`3b+3s` 8.3× cleaner than `2b+8s`).
- **Root cause of the stall:** **Two coupled bottlenecks—evaluation–objective mismatch and deferred baseline/peak closure.** First, every time KL drops sharply (`fill`: -37%), natural-answer tasks (MATH/ZebraLogic, KOR Logic) do not reward fidelity because they are dominated by **whether the text finishes inside the memory cap** (`right among ended` is already ~97% on MATH/ZebraLogic and ~61% on KOR Logic). Second, `fill` rivals (`owed #1`) and duplicate-queue removal (`owed #2`) keep getting pushed behind the next codec/score idea, leaving the project unable to tell how much of `G`'s +3.8 counter gain belongs to joint allocation versus the published `fill` rule. Step 317 (`(bits, slots)`) is the first idea that improves **both** fidelity (avoiding 2-bit) and reach (+256–400 tokens), directly bridging that mismatch—provided it is gated on `pair / S` and followed immediately by `owed #1` and `#2`.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

1. **Wrong reference / ceiling design bought two full reruns (~9 GPU-h total):**
   - **Step 300b (`r3893–r3900`, ~3.5 GPU-h)** used the deployed `each` 8-bit row as its KL reference, voiding `F/X` and requiring a full rerun against exact FP32 state (`r3905–r3912`, Step 300e; [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6317)).
   - **Step 304 (`r3901–r3903`, ~5.4 GPU-h)** used `each` 8-bit (`XZ`) as its "uncut" ceiling on 720 counters; `XZ` itself broke format on 81/100 texts (51.1% < 55% gate), voiding the run and forcing a rerun with a true uncompressed ceiling (`r3915–r3917`, `r3926`, Step 305b; [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6361)).
   - *Why it happened:* Experiment specs copied older `each`-only scripts that conflated "nothing lowered" (8-bit quantized) with "exact/uncompressed reference".
   - *One change that ends it:* Require every spec generator (`mk*.py`) that compares codecs or sets a task gate to assert an exact-state / uncompressed reference arm before launch.
2. **Task-gate churn and Slurm infrastructure retries (~3–4 GPU-h + 17 min copy-back):**
   - Three Slurm jobs (`r3922`, `r3924`, `r3954`) died immediately on broken RTX6000ADA nodes (`n88`, `n91`, `n84`: no CUDA); `r3923` failed on an unresolvable symlink; `r3925` ran 14 min before being killed and sharded into 6 parts; LongGenBench (`r3944–r3947`, ~1.6 GPU-h) was generated and then dropped on completion + user dislike of slow judge-model tasks (19:2x); `gr305.sh` lost 17 min re-copying all prior arms ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L6422)).
   - *Why it happened:* No node-exclusion list / pre-flight CUDA+path check in Slurm wrappers, and no check of task grading cost before launching LongGenBench.
   - *One change that ends it:* Add a shared Slurm wrapper with a maintained bad-node exclude list (`n84,n88,n91`) and a 5-second path/CUDA pre-flight check, and restrict task gates to rule-graded tasks (per user 19:2x).
3. **Engine smoke failure (`r4013`, 0.12 GPU-h) and shared-key byte oversight in Step 317a:**
   - `r4013` failed `s317e` because `pkv179k.py:120` was not patched to pass `wr` to `Unit317.__init__` ([r4013/log.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/runs/r4013/log.txt#L93)), and Step 317a initially charged 264 B/head instead of pair-shared keys (`136(a+b) + 256 max(a,b)`, +28.1 / +23.4 KB; caught by both the lead at 21:05 and `p156`).
   - *One change that ends it:* Have CPU self-tests exercise `pkv179k.needs` and `ledger()` on a real `fill` spec before GPU launch.
4. **GPU utilization ([gpu_use.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/process/review/1230-2145/gemini/gpu_use.txt)):** `gs14` logged 65.8 card-hours at 61% mean utilization (2% idle, 27% slow), with 15–25 min slow spells during `refill` generation (`r3913`, `r3915`, `r3973–r3975`) and `price317` (`r4004`, `r4006`), plus brief idle gaps waiting for `i14` (16:49), after LongGenBench was dropped (19:26–19:30), and before `317a` finished (20:47). Keep the next step's scripts pre-built before a gate finishes (already adopted by the lead at 19:35).

---

#### Material Uncertainties

- **Step 317b (`r4007–r4012`) is still in flight:** Whether the gradient prices at `P ∈ {1, 2, 4}` pass the frozen `1.6×` validity bar against measured whole-state KL (including the 6-bit controls `r4011–r4012`) is not yet on file.
- **Held-plan KL vs. real-queue answers:** `G` cut real-queue KL to `0.634×` yet scored `−3.5` on N8 `.50` maths/puzzles. Whether `(bits, slots)`'s extra reach (+256–400 tokens) actually recovers N8 `.50` answers—and beats `G` on 720 counters—is unmeasured.
- **Matched-codec `fill` rivals (`owed #1`) and equal measured peak (`owed #2`) are still unmeasured:** `fill` rivals could narrow `G`'s `+3.8` counter lead, and `joint300` still allocates the old write queue alongside the packed ring.
- **User's stance on `K = 0` (`PW` removal):** Dropping slots to 0 at 8-bit or fast heads touches the user's 12-28 rule that PW sits in every state codec ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L402)); `P1+` in Step 317d cleanly bounds what is achievable without `K = 0`.
- **Single model:** All active results remain on Qwen3.5-4B (9B paused by the user at 13:44).

## D2 (direction)
- next: Finish step 317 with a legal positive-slot search, the simple three-bit swap and a common-ratio period-price control. Repair the mixed-period engine in parallel, then compare actual trajectories and fresh long-output answers.
- why: Trading buffer storage for state precision has a measured opportunity larger than recent changes of allocation order. The common-ratio control establishes whether expensive per-head period calibration improves the decision.
- evidence: E-0194 r3995-r3998, read317.txt: three bits and three slots 19.1 versus two bits and eight slots 158.9 millinats per token, held-plan total KL ratios .897 and .862 before exact pair accounting. r3905-r3912 and r3913-r3921 show that large KL gains can still lose answers. grade308.txt leaves 3.18 points of shared-line loss.
- test: Use the corrected pair ledger and legal moves for G, S, common-ratio search and full search on the same held texts. Apply the frozen 317d thresholds, then require a real-queue improvement over the stronger simple control and test fresh 720-line counters at .50 with recall, form and reach separated.; cost: Estimated 2-3 GPU-hours for held plans including the added control, 3-6 for paired real-queue replay, and 2-4 for initial fresh generation, plus engine repair and a physical allocation check. These are estimates from r3995-r3998, r3905-r3912 and r3973-r3975.
- decide: If full pricing beats both simple controls on real trajectories and gains at least two points on fresh counters with the paired interval above zero, advance to published tasks and equal measured peak comparisons. If a simple control captures the gain, adopt it and save calibration cost. If the held gain disappears in trajectories, investigate transition error and refit a whole-trajectory predictor before further order searches.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Continue step 317, but make the decisive comparison whether the search can beat a simple rule for trading state bits against write-buffer space.** This is the best opportunity in the next six hours to improve both the allocation method and the state quantizer.

The strongest new finding is that three-bit state with three buffered writes can preserve much more information than two-bit state with eight buffered writes at almost the same storage cost. The important question now is how much of that opportunity requires a new score, and how much a simple change to the available formats captures.

There is an immediate obstacle. The new engine failed both its mixed-period unit test and its generation smoke test at 21:45, after the last research log entry. The independent held-plan comparison can proceed while these are repaired.

#### What changed in six hours

The user's latest direction at 20:29 establishes three priorities.

> "일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행"

The first two now have a common experimental opportunity. The third could be the ability to adapt the representation of recurrent state as memory pressure increases, provided that adaptation demonstrably beats simpler alternatives.

The underlying target remains better long-output answers at equal measured peak memory, with fixed W4 weights. Accuracy is the verdict. The score must follow from how compression changes the model's computation. The restrictions on token-level allocation, changing published baselines and using a write queue in every state codec still matter.

Sources are `CHARTER.md` §1.1, `RESEARCH.md` Queue and `process/goal_sources.md`, particularly December 28 08:18–08:28, December 29 15:1x–23:41 and December 30 20:29.

#### The previous review's chosen experiment

The researcher chose longer counters, an exact-state reference and subsequently the write period of each head. That was a productive choice.

| Experiment | Result | What it establishes |
|---|---|---|
| Step 300e, r3905–r3912 | With periodic writes, KL fell to .783 of X at 4K and .654 at 8K. Repricing reduced it further to .723 and .634 of X. | Periodic writes and repricing improve fidelity on actual gradual schedules. |
| Step 304, r3901–r3903 | 720-line uncut reference scored 51.1%, below the required 55%. Fill gained 3.1 points over X. | The original test failed its reference requirement. Its apparent gain warranted an independent check. |
| Step 305b, r3915–r3917 and r3926 | On 100 new texts, uncompressed 54.1%, X 44.9%, G 48.7%. G gained 3.8 [2.0, 5.8] points. | A real improvement on long structured output. Most of it came from maintaining the requested format and writing more usable lines. |
| Step 305a, r3913–r3921 | At N8 .50, X 58.2%, fill alone 55.5%, repriced fill 54.8%. At .60, repriced fill lost 4.5 points. | The fidelity improvement did not improve the main benchmark. The .60 puzzle loss was 10.1 points. |
| Step 308, r3973–r3975 | Multiplying K prices by four, all KV prices by four, or all KV prices by .25 changed the score by +.62, −.72 and +.60 points. | No demonstrated gain from these changes. Two upper confidence bounds still exceed two points. |

Sources are `experiments/E-0194/log.md` at 15:50–18:36 and 20:35–21:06, `read300e.txt`, `grade304.txt`, `grade305.txt` and `grade308.txt`. All subsequent experiment paths refer to E-0194 unless specified.

The previous review's reference-window correction was applied through `code/pairsx.py`. Partner p151 also identified the more consequential issue of measuring fill against X's own rounded reference. The exact-state rerun resolved that issue.

The new result deserves a precise interpretation. Step 305b shows that periodic writes help maintain structured output. Partner p153 found that 81% of the extra correct lines came from lines only one arm wrote readably. On mutually readable lines the advantage was 529 of 54,799, about one point. The evidence for better recall remains weaker.

Step 308 now gives a useful scale for subsequent experiments. The remaining 5.4-point loss against the uncompressed model divides into 3.18 [0.41, 6.13] points on shared lines and 2.21 [1.43, 2.98] in reach and form. Assigning the entire remaining loss to state compression would be premature.

#### The most important result arrived at 20:58

Step 317a, r3995–r3998, measured a much more consequential difference than the recent searches over allocation order.

| State format | Whole-state KL, millinats per token |
|---|---:|
| Two bits, eight slots | 158.9 |
| Three bits, zero slots | 37.6 |
| Three bits, three slots | 19.1 |
| Three bits, eight slots | 12.9 |

Inside X's final plans, replacing two bits and eight slots with three bits and three slots reduced total KL to .897 [.871, .928] at 4K and .862 [.826, .901] at 8K. Merely reducing the slots while retaining two bits increased KL to 1.128 and 1.140.

That last control matters. The benefit comes from spending the recovered bytes on a better representation. Shortening the buffer alone is harmful.

There are three qualifications.

* These are eight calibration texts, fixed plans and a common replay window. The result has yet to survive actual transitions.
* The original exchange exceeded the old plan by 28,120 bytes at 4K and 23,400 bytes at 8K because two value heads share a key. The 21:05 correction and `code/sched317.py` address this for subsequent searches. The original result is approximate evidence, with no exact equal-memory verdict.
* The proposed inverse-period error law failed. Three-bit damage at period one was 2.9 times that at period nine. The claimed mechanism would predict nine. The measured relationship is promising, but its explanation is open.

Sources are `read317.txt`, `code/mk317.py`, `log.md` 20:58–21:06 and partner p156.

[PACE](https://arxiv.org/abs/2610.29545) already describes periodic rounding, buffering intervening updates and retaining selected heads at higher precision. [PM-KVQ](https://arxiv.org/abs/2505.18610) establishes progressive KV compression. The project's `prior/k97` correctly narrows the opportunity to deciding how the state format changes together with KV under a growing memory demand. That distinction now has to earn its value experimentally.

#### Why progress has been slow

**The main problem has been choosing what the score is allowed to change, followed by testing a convenient measure of damage before establishing whether it predicts an important decision.**

The last three days give a consistent account.

1. **December 28 established that gradual compression can help, but also that extra reach can conceal damage.** X beat PM-KVQ on fixed eight-bit state by 23.5 points at N8 .50. Against the stronger mean-six-bit GGA+PW combination the lead was 12.8 points. At .60 the advantage over the stronger combinations was unresolved. More directly, step 207's variable queue V gained 384 tokens but lost seven points by X's own length limit at N8 and 9.2 at N16. The pooled loss was 3.3 points. This was an early warning against equating freed bytes with improved answers. See r3018–r3021, r3100–r3108 and r3185–r3219.

2. **December 29 identified what the benchmark was rewarding.** Altering slow heads and forgetting produced large gains on some tasks but damaged puzzles and depended on when thinking ended. The user correctly questioned generality. The counter experiments supplied an independent content test. Step 269 showed X beating the strongest measured progressive rival by 11.1 and 7.7 points at .50 and .60. Step 295 subsequently showed that holding X's own final widths from the start costs 56.2 and 22.5 points. Timing demonstrably matters, although this comparison leaves the optimal timing unresolved. See r3285–r3325, r3463–r3470, r3570–r3593 and r3829–r3830.

3. **December 30 showed limited returns from rearranging familiar choices.** Steps 294 and 298b tried 81 alternative schedules without finding a three-percent improvement in whole-path KL. The whole-plan predictor had previously beaten the gradient score at the final state by 23% in step 236b and 15.9% in step 240b. Its actual trajectories in step 243 were worse, including in the late quarters examined again after p149. These results explain why the current ordering is hard to beat. They do not establish that every possible predictor or search is exhausted.

The overlooked opportunity was already present in the December 28 queue experiment. The value of a buffer slot depends on what it does. Under the old write rule it primarily changed how much recent information was pending. Under fill it also determines how often the state is rounded. That changes the marginal value of a bit. The new evidence justifies reopening the queue question despite step 207's negative result.

The research process has improved during this window. Rounds i13–i17 and partners p151–p156 supplied genuinely different explanations, several of which were tested or corrected immediately. The remaining weakness is converting them into comparisons that distinguish the proposed mechanism from an inexpensive remedy.

#### The next six hours

#### 1. Repair the engine while the held-plan experiment runs

At 21:45, `jobs.jsonl` records r4013 as failed after 0.1178 GPU-hours. Its output shows two distinct failures.

* **Mixed-period correctness.** The old path and uniform period nine passed. In the mixed test, stored matrices changed without a fold. The 99th percentile relative output error was 3.1, and the comparable post-fold matrix error was 1.2. The first failures occur at write zero, before the later width changes. Trace the first differing head immediately before and after the first write, including its period, pending counter, code, scale, phase and fold decision. Check the reference and kernel separately. The evidence does not yet identify which is wrong. See `runs/r4013/log.txt:9–27` and `code/test317.py:95–155`.
* **Generation cannot start.** `code/pkv179k.py:120` constructs the capacity-estimation table without the write-rule argument. `code/joint317.py` defaults to `each`, so this path enters the older `joint207` validator, which rejects the new slot counts. Pass the row's write rule through the capacity estimator using the same constructor as the execution path. The failure occurs before any new kernel launches. See `runs/r4013/log.txt:83–105`.

The held-plan experiment uses a different implementation and can continue. A failing mixed-period engine cannot establish the real-queue result.

#### 2. Turn the current experiment into a comparison of methods

Keep the frozen step 317d comparison and its thresholds. Add one inexpensive control before reading its results.

| Arm | Decision it tests |
|---|---|
| G | Current gradient prices with eight slots everywhere |
| S | Simple replacement of eligible two-bit pairs by three bits and three slots |
| Shared period ratios | Use the existing per-head width prices and one measured period multiplier per width, with the exact pair byte ledger |
| Full search | Separately measured damage for each head, width and period, competing with KV |

The third arm is the missing comparison. `code/fc317b.py` already forecasts most of the apparent opportunity using common ratios. At .50 it predicts .81 and .88 of G's cumulative KL at N4 and N8. That forecast uses approximate head accounting and assumptions about the two-bit price. Feed its common-ratio model into the corrected pair solver and evaluate it alongside the full search. The question is whether the substantial extra calibration buys anything.

Use the same legal moves and prices for KV in the two searches. Report calibration GPU-hours, CPU planning time, changes in selected formats, measured KL, and the resulting reach. A relatively inexpensive score that captures the same gain would directly satisfy the user's efficiency objective.

There are two necessary details.

* `code/mk317h.py` already includes P1+, which retains at least one slot. `code/read317h.py` makes its decisions using the unrestricted arm, and `code/mk317e.py:96` permits zero slots. Until the outstanding user decision changes the requirement, use the positive-slot arm for the operational recommendation. Report the unrestricted result separately.
* S is presently constructed independently at each held time. For actual generation, test that the same head never returns from two bits to three because its partner became eligible later. A simple legal control can reserve the three-bit format when a pair first approaches the two-bit boundary, with its extra bytes paid immediately. Verify its entire path before calling the comparison matched.

The frozen held-plan thresholds remain useful. At .50 require the full search to reach at most .92 of G's KL at both lengths, with upper bounds below one, and avoid more than a two-percent regression at N4 .60. Report separately whether it beats S and the common-ratio control. Failure to distinguish two arms statistically leaves their difference unresolved.

#### 3. Make the next positive result answer the user's question

A held-plan success should buy a real-queue replay against the exact-state reference at N4 and N8 .50. Use the common predeclared span and report the early, middle and late results. Before scaling up, require a meaningful advantage over the stronger simple control across actual transitions. I suggest three percent whole-path KL with a paired upper bound below one at N8, alongside no clear N4 regression.

Then run fresh 720-line counters at .50 with G, the strongest simple control and the selected search. Use matched seeds and report separately:

* Correct lines out of all 720.
* Correctness and new recall errors on mutually readable lines.
* Format loss, termination and the contribution of additional reach.

A two-point advantage over the strongest simple control with a paired interval above zero is a reasonable proposed decision threshold. State explicitly which component generated the gain. The 3.18-point estimate of remaining shared-line loss makes a two-point content gain ambitious.

For the benchmark proposal, I would retain **MATH and ZebraLogic for natural long answers, KOR-Bench Logic for independent published reasoning, and the counters as the diagnostic for sustained structured output**. The user retains the final choice.

KOR Logic passed on fresh reference items with median length 6,186 tokens. At .50 X scored 51.9%, G 54.8% and the uncompressed model 57.7%. At .60 X scored 59.1%. Neither cap established a lead over all strong progressive rivals. The subset both methods finish is selected by their own behavior, as i16 correctly pointed out. Use the planned common-length forced-answer check only after validating its prompt on the uncompressed model.

The broader screening was productive. LiveCodeBench, GPQA, BBEH and Reasoning Gym had poor completion under the tested conditions. Hanoi had virtually no usable reference performance. LongGenBench required an additional judge the user questioned. Further broad task screening is a lower priority during this window. See r3927–r3935, r3943–r3979, r3972 and r3980–r3994.

#### 4. Establish whether the apparent memory saving is usable

This is particularly important because the same issue occurred in step 207.

`code/fill317.py:1–6` explicitly retains the eight-slot physical ring while charging a shorter logical queue. It can also retain more pending writes than the newly charged slot count until the next write. The earlier engine still allocated the deployed queue beside the fill ring, recorded at 15:07 and again as owed at 19:47.

That implementation is useful for testing the numerical policy. It cannot demonstrate the claimed measured peak saving. Build a small allocation test that physically reuses the released space for KV, charges transitional storage and metadata, and records peak allocated memory and tokens per second alongside G. Do this before a large equal-memory benchmark campaign. A policy that needs its old storage while spending the freed bytes elsewhere has a different feasible frontier.

#### Why this direction wins over the alternatives

**Continuing the current step unchanged** is close to the right choice. Its weakness is that beating G and a single fixed swap could still leave the expensive per-head period estimates unnecessary. The common-ratio comparison is cheap enough to settle this before another round of price calibration.

**The strongest competing research direction is a learned whole-trajectory predictor with repeated refitting**, as the user suggested on December 30 at 05:47. It remains owed in `RESEARCH.md`. The previous predictor learned primarily from random cuts and improved final plans while hurting intermediate ones. The missing observation is whether a predictor trained on reachable trajectories can rank decisions near the actual allocation boundary.

The cheapest useful test is to reuse the real replay records from steps 243, 294 and 298b. Hold out entire schedule families and texts, train on earlier schedules, and assess whether the predictor chooses a better measured trajectory than the gradient score. If it repeatedly ranks a materially better held-out schedule first, particularly after the format menu changes, advance to prospective refitting. If the existing data contain no materially better schedule, offline ranking cannot establish an improvement. Sample new legal bit-period exchanges instead.

I would give that direction priority if the simple format control captures the full search's benefit and the new menu exposes substantial unexplained trajectory errors. At present, step 317 has the larger directly measured opportunity.

The paired state-versus-KV exchange proposed in i15 is another useful diagnostic, especially if simpler controls fail. Step 308 did not resolve whether individual exchanges are mispriced. Compare equal-byte exchanges on the same prefixes using the change in log probability of recalled values, with correctness reserved for evaluation. This is more informative than another global price multiplier.

#### What would make progress faster

The clearest avoidable costs came from a common cause. The tests were being assembled after the decision that released them, and the runtime checks did not cover all paths that would execute.

* The original eight step 300b replays consumed about **2.43 GPU-hours** using a reference unsuitable for the central comparison. The exact-state replacement took about **2.61 GPU-hours**. `pairsx.py` fixes the window. Add a common reference specification that also checks whether the compared arms share the reference's rounding rule and requires an exact reference for codec comparisons.
* Step 306 initially put 653 items on one card. It was stopped after 14 minutes with only 36 completed and replaced by shards. Earlier attempts hit missing data and CUDA failures. At 18:36 the general copy-back script cost another 17 minutes and damaged two local copies before restoration. The selective copy-back fix is already in place. Make sharding and a one-item data/device check part of preparing a benchmark run.
* The log records all cards waiting at 16:49, no prepared replacement when LongGenBench ended at 19:26, and five free gs14 cards at 20:47. The researcher subsequently improved this by starting period pricing ahead of the final step 317a reading. Maintain two prepared branches for consequential decisions, with the blind review and launch conditions agreed before the current run finishes. Stage the independent held-plan, packed-memory and benchmark preparation work alongside the engine repair.

`gpu_use.txt` reports 65.8 observed gs14 card-hours over 24 hours, 61% average utilization, 2% idle and 27% slow. Slurm contributed another 5.1 observed card-hours. The sample misses 185 E-0194 runs and does not establish how much of the slow work was avoidable. In particular, the slow periods in r3973–r3975 occurred during long generation, where utilization alone is a poor estimate of waste.

The priority is reducing time to a decisive comparison. The pending period-price jobs already represent several GPU-hours. The common-ratio control could show whether much of that expense can be eliminated from the eventual method.

The recent partner findings were generally applied. The remaining consequential gap is that the known distinction between logical and physical storage still has no completed implementation test, despite the earlier step 207 experience.

## D3 (direction)
- next: Keep step 317 d running; on the free cards run the forced answer at the cap (owed 3, 6) for uncompressed, X, G and the settled rivals on KOR logic .50 and N8 .50 maths and puzzles from saved texts, and the rivals under fill on the 720 counters (owed 1) as a diagnostic; freeze the three-part reading (reach, KL within common reach, forced-answer right) before any 317 answer run
- why: Natural answers at a cap are signed by ending: fill cut real-queue KL to .634 of X and lost 3.5 points on the main tasks, gained 3.8 on counters by form and reach, and X's edge on KOR logic is reach only; step 317 forecasts a smaller KL gain, so without a content reading it ends in another mixed result and neither contribution can be credited
- evidence: r3905-r3912 F/X .783, .654; r3913 G-X -3.5 [-9.8, 2.8]; r3918 -4.5 [-9.5, 0.5]; r3926 G-X +3.8 [2.0, 5.8], shared lines +1.3 [-0.3, 2.9]; r3948, r3976 KOR both-ended U-X -1.1 [-7.0, 4.3], X - rivals +1.9 to +4.8 open; read317.txt 4K .897, 8K .862; fc317b.txt x.81-.97; score_history.md 3a R197, R194; owed.jsonl 1, 3, 6; log 20:47 cards 3-7 free
- test: Forced answer after replay to each arm's reach or own close of thinking, equal answer reserve, paired over 208 KOR items and 400 N8 answers: uncompressed - X and G - X; cost: about 1-2 GPU-h for the forced answers after a short-prompt check on the uncompressed model, about 2 GPU-h for four rivals under fill on the counters; my estimates
- decide: if uncompressed - X >= 4 points with the interval above 0 on any task then that task judges G, the (bits, slots) queue and the rivals; otherwise (under 2 everywhere) content is not lost within reach at .50 / .60, the claim rests on reach, KL to the exact state and the counters, and that is put to the user as the evaluation proposal

### D3: the reviewer's whole analysis (read it all before choosing)

#### Research review 1230-2145 (blind reviewer: claude)

#### Recommendation

**Keep step 317 going, but before any of its answer runs, spend the idle cards on a reading that can credit the method: a forced answer at the cap.** Step 317 (a state head's format as bits plus queue slots, falling in one queue with the KV) is the right line for the user's contribution 2 (20:29). The weak link is no longer the method. It is that natural answers at a memory cap cannot tell a better allocation from a worse one.

Do three things, in this order.

1. **Forced answer at the cap, on saved texts (owed 3 and 6, never run).**
   - Arms: uncompressed, X, G and the settled rivals, on KOR logic at .50 and the N8 .50 maths and puzzles.
   - Replay each saved text through the arm's own schedule to its reach or its own close of thinking, whichever comes first. Then close the thinking and let the arm write the answer, with the same token reserve for every arm.
   - This is a published protocol: budget forcing in [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393) ends the thinking by force. I opened the abstract only.
   - Run p155's check first: the short answer prompt on the uncompressed model.

2. **Rivals under the same write rule on the 720 counters (owed 1), as a diagnostic.**
   - They were built at 15:07 (`fillr300.py`) and have waited on a question to the user since 17:56.
   - Running them leaves the user's settled baseline table untouched; only whether they enter the table is the user's call.
   - Without them G's +3.8 cannot be credited to anything of ours, because the fill write rule is published (PACE, LeapQuant).

3. **Step 317 d and the real queues as planned, with the reading frozen now.**
   - Report reach in tokens, KL within common reach, and forced-answer right rate apart.
   - Freeze a forecast for the real queue, not only for held plans.

**Why this and not just continuing.** Every answers test in the last six hours ended with the same sentence:

| Test | Result | What the gap was |
|---|---|---|
| Step 305 a, N8 .50 (r3913) | G − X −3.5 [−9.8, 2.8], with real-queue KL at .634 of X | Texts not ended; right among both-ended 97.1 / 97.1 |
| Step 305 b, 720 counters (r3926) | G − X +3.8 [2.0, 5.8] | Form kept and lines reached; shared lines +1.3 [−0.3, 2.9] |
| Step 306 stage 2, KOR logic .50 (r3948, r3976) | X ahead of the rivals by +1.9 to +4.8, all open | Reach only; among both-ended no rival is below X |

Step 317's forecast is KL × .81 to .97 (`fc317b.txt`), smaller than fill's × .63 to .78, which bought no answers on the main tasks. If 317 passes and goes to natural answers, the likeliest outcome is a fourth mixed reading. The forced answer removes the ending confound on published tasks for about 1 to 2 GPU-h.

**What each outcome changes.**
- **Uncompressed − X is 4 points or more with the interval above 0 on any task.** That task is the published content test the user asked for at 17:08 and 19:43. G, the (bits, slots) queue and the rivals are judged there.
- **The gap is under 2 points everywhere.** At .50 and .60 the method loses no content within reach on published tasks. The claim then stands on reach, KL to the exact state, and the counters, and the user is told this as the evaluation proposal rather than after another gate.

**Strongest alternative nobody has measured.** A two-bit matrix with no slots is the lowest floor in bytes (5,376 B a head against 7,488 B now), and reach is the only thing that has moved answers at .50. `read317.txt` has no "all 2 P1" row, and `mk317h.py` reads only total KL at held plans. The forecast gives 400 more tokens at N4 .50 and 384 at N8, but with the unmeasured 1/period law replaced by one ratio for all heads. The cheapest observation is one held-plan row (all 2 bit, period 1 and 2) added to the next 317 shard, a few minutes. It matters only if the user allows 0 slots (question 5), so I rank it behind the forced answer.

#### Progress

**Six hours (15:45 to 21:45).** The last chosen direction ("room first on longer counters, exact-state replay, period a head as next candidate") was run in full.

- **Fill is the write rule on KL grounds.** Against an exact-state reference, F / X is .783 [.764, .802] at N4 and .654 [.621, .678] at N8. Prices retaken under fill give G / F .923 and .969 (r3905–r3912, step 300 e).
- **Counters, 720 lines, new texts (r3915–r3917, r3926).** Uncompressed 54.1, 8-bit fill 53.1, X 44.9, G 48.7.
- **Main tasks (r3913, r3918).** No answers from the codec; G − X is −4.5 [−9.5, 0.5] at .60.
- **Published tasks beyond maths.** Five thinking tasks, LongGenBench and Tower of Hanoi all fail their gates on the uncompressed 4B (steps 306, 307, 309). Only KOR logic passes, on 210 fresh items.
- **State / KV exchange rate (step 308, r3973–r3975).** Flat over a factor of 16, open by the frozen rule.
- **Step 317 a (r3995–r3998).** Three bit + 3 slots for two bit + 8 slots at equal bytes gives total KL × .897 [.871, .928] at 4K and .862 [.826, .901] at 8K. The 1/period law fails (about period^−.5). The row rescale is dead.

**Three days.** 12-27 and 12-28 built X and the baseline table. 12-29 showed right = ended and built the counters. 12-30 closed the order search (81 orders), found the write rule, and showed twice that a third less KL does not give more right answers at a cap.

**What the last direction left open.**
- G's lead over rivals at the same write rule.
- Equal measured peak under fill (owed 2).
- Any content measure on a published task.
- Whether (bits, slots) survives real queues. Fill's held-plan gain of 40 to 47 % became 22 to 35 % on real queues, so expect roughly half of 317 a's 10 to 14 %.

**Root cause of the stall: the tests are uninformative, not the ideas.** At a hard cap with thinking on, a closer state thinks longer and is cut by full memory, so natural right answers reward damage. The project has known this since 12-29 and holds the remedy on file. `score_history.md` §3a records forced-end readings that reversed a natural one (R197: +2.0 forced, −4.4 natural) and answer-token slips that separate plans (R194: 39.4 against 7.8). Claude's round i16 answer proposed exactly this; it was "kept, not first" and has sat in `owed.jsonl` since 19:47. Seven task gates were bought instead.

#### Records missed, work bought twice, GPU time

- **Forced-end reading: opened, not applied.** It could happen because `owed.jsonl` holds claims to settle "before X is credited", not runs. One change: each owed item carries a ready spec, and a free card takes the top one.
- **Idle cards with owed work ready.**
  - `gpu_use.txt` shows 65.8 card-hours on gs14 in 24 h, about a third of eight cards.
  - Logged idle spells: 16:49 (all cards wait for round i14), 19:26 (nothing behind LongGenBench), 20:47 (cards 3 to 7 free, "no seeds or settings are run to fill cards").
  - At 20:47, owed items 1, 3 and 6 were runnable. The user asked about idle cards at 19:29 and 19:31.
  - Same cause and same change as the bullet above.
- **Two steps run against a reference that was itself damaged.** Step 300 b (r3893–r3900, void for F / X) and step 304 (r3901–r3903, gate failed) were both rerun; about 9 GPU-h by the logged allotments. The cause was that the "uncut" row used the deployed write rule. `pairsx.py` and the uncompressed row in step 305 b have since ended this.
- **LongGenBench.** It was chosen at 18:53 and dropped at 19:29 on the user's word and its own gate; small cost. The user's preference for quick tasks graded by rule is now in `goal_sources.md`.

#### Uncertainties

- I did not read the chat replies or find questions 4 and 5 in `asked.jsonl`; the user may already have answered on rivals under fill or on 0 slots.
- A forced answer may sit at ceiling, because the thinking often states the answer just before it closes. That is why the uncompressed check comes first and counts as a result if it shows no room.
- Steps 317 b and 317 e (r3999–r4013) had no results on file at 21:22.
- The reach figures are the lead's CPU forecast, not measurements.
- I ran no code and wrote nothing.


## The researcher's choice
{"review": "process/review/1230-2145", "time": "2026-12-30 21:59", "chosen": "D2 D3", "why": "D2: step 317 goes on with a common-ratio control (arm C, no period price a head) beside the plain swap, positive slots only; D1's gate is the same (317 d decides before any answers), D1's 2-bit nearest check is cheap and follows. D3: natural answers at a cap reward ending, so a forced answer at equal length on saved texts is built beside it; rivals under fill wait for the user (question 4), who fixed the baselines in settled form", "test": "317 d with arms G, S, C, P1+ on 16 texts; then real queues; beside it the forced answer on KOR logic .50, first its short answer prompt on the uncompressed model", "blockers": {"B1": "cause open: the mixed-period unit test passes alone and repeated (4 of 5), fails only right after the all-9 test in one process; smoke PASS with 0 codes moved in layers 0 and 7; a run with the fold probe in all 24 layers (r4021) must be clean before any engine result counts", "B2": "done: the rule is inferred in the pool's size count (joint317.py), smoke r4016 PASS", "B3": "replays are told as provisional; physical reuse of freed slots, pending writes in transitions and measured peak are owed before any equal-memory claim"}}
