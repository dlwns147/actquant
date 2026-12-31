# Research review 0101-0345 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 01-01 03:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 0101-0345 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>" [--for <the investigation that owes it>]` (one answer per review, the root decisions.jsonl; it puts the test and each open blocker into `lab.py owe` itself: add there only what else you take). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Read completed 16K .50 Op (r5031-r5032), step 383 Op vs Og (r5083-r5086), and the Falcon-H1R coupled-fork pilot (r4985, r4987); then run an equal-reach, score-free dynamic baseline (UnifQ: KV 4->3->2 then uniform-tier state 8->6->4->3->2, plain nearest+PW code) on Qwen3.5-4B 8K and 16K .50 (plus owed 67 only if Op beats Og by >= 3 pp), alongside physical peak measurement (owed 2) and full reading of QBitDelta/FisherQuant (owed 22).
- why: Contribution 2 is now empty (step 376 retired dither/RSR/correction; i28 retired fold-once-in-9; i29 closed the rounding predictor), while Contribution 1's .50 lead over 5-bit PM-KVQ is 100% reach (-0.2 at 4K, +0.8 at 8K inside H's limit). Comparing Op only against scored Og (step 383) still cannot separate scoring from simply having a 2-bit dynamic state floor; UnifQ isolates whether scoring earns answers at equal reach and codec.
- evidence: E-0194/log.md: r4969-r4976 (Op 63.2/55.8 at .50, 72.5/66.5 at .60; X-Op +0.44 [-2.31, 3.12]), reach376.py (-0.2/+0.8 inside H's limit), room50.txt (+20% memory adds -3.2 to +5.2 inside H's limit), r5073/read380.txt (9/11 vs always-nearest 11/11), r4925 (H1R DS/CS .835, SS/GS .653), p185.md, jobs.jsonl (r4985, r5031-r5032, r5083-r5084 done).
- test: Grade r5031-r5032 (owed 66), r5083-r5086 (owed 68), and r4985/r4987; then run UnifQ vs Op and Og on Qwen3.5-4B 8K and 16K .50 (200 items x 2 seeds each, plain nearest+PW every-write code, identical 2-bit floor and cap, k371c.sh), pooled over 8K+16K with M = 3.0 pp (95% CI) and split inside/beyond H's limit; measure physical peak memory (owed 2) and read QBitDelta/FisherQuant (owed 22) in parallel.; cost: 0 GPU-h to read completed runs + ~3.5 GPU-h for UnifQ at 8K/16K .50 on k371c.sh + ~0.5 GPU-h for owed 2 (~4 GPU-h total; +~3.5 GPU-h for owed 67 only if Op - Og >= 3 pp).
- decide: if Op - UnifQ >= 3.0 pp (CI > 0) and Op - Og >= 3.0 pp (surviving owed 67) then validate on Falcon-H1R coupled answers (if r4985/r4987 flip rate allows <= 6 GPU-h) and finish owed 43 to lock D1; else if Op - UnifQ >= 3.0 pp but Op ties Og then isolate the KV-vs-state exchange rate (KV price x4/div4 at 16K) and test H1R coupled answers where SP beats GGA in KL; otherwise (Op - UnifQ upper CI < 3.0 pp) stop Qwen score tuning, test dither-free RSR on Nemotron/H1R (~0.8 GPU-h) to see if Contribution 2 can be revived, and ask the user whether to add an uncompressed row and a harder content-sensitive long-output benchmark.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Read the three completed/finishing results first (`16K .50 Op`, `step 383` `Op` vs. `Og`, and the Falcon-H1R coupled-fork pilot `r4985`/`r4987`), then run the missing equal-reach, score-free dynamic baseline (`UnifQ`) on Qwen3.5-4B `8K` and `16K .50` (plus `owed 67` only if `Op` beats `Og` by `>= 3` pp), while measuring physical peak memory (`owed 2`) and reading `QBitDelta`/`FisherQuant` (`owed 22`) in parallel.**

#### Why this is the strongest direction for the next six hours

1. **Both target contributions are at a decision boundary, and the project still has not separated "our criterion" from "having a 2-bit state floor."**
   - Over the last six hours, `step 376` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L8025), `r4969–r4976`) retired our custom state codec (`X - Op = +0.44 [-2.31, 3.12]` pooled; `X` hurt maths at `8K .60` by `-9.3 [-15.8, -2.9]`), `i28` retired fold-once-in-9 (`r4075, r3913, r3918`), and `i29` closed the rounding predictor (`step 380`, `r5073`). **Contribution 2 currently has no active candidate.**
   - That puts the full weight of the project on **Contribution 1** (the score and search for dynamically shrinking state and KV together, [CHARTER.md](file:///login2-data/leesangjun/SJ/actquant/rloop/CHARTER.md#L15-L18)). Yet on Qwen3.5-4B main tasks, `Op`'s `.50` lead over 5-bit PM-KVQ (`+13.2` at 4K, `+7.5` at 8K) is **entirely longer reach** (`-0.2 [-7.5, 7.0]` at 4K, `+0.8 [-6.0, 7.2]` at 8K inside `H`'s limit, `reach376.py`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L8044)), and at `.60` `Op` ties the 5-bit form (`72.5` vs `74.5` at 4K; `66.5` vs `65.8` at 8K).
   - `step 383` (`Op` vs. `Og` using GGA Eq. 8, [mk383.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk383.py)) is already finishing (`r5083–r5084` done at `03:43`, `r5085–r5086` running, [jobs.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/jobs.jsonl)). Even after `step 383` lands, comparing two *scored* queues (`Op` vs `Og`) cannot answer the user's core objection (12-28 06:13 & 15:50, [goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L371-L372)): *"단계적으로 낮추는게 의미가 있는게 아니라 어떤 기준을 가지고 state 와 kv를 낮출지를 결정할 수 있는게 우리 기여점이라니까?"* No **score-free dynamic queue** with the same 2-bit floor, plain codec, and reach has ever been run in the main table (`r3541` shuffled heads `-12.0` used the old buggy prompt/codec and random head drops rather than a clean uniform-tier dynamic baseline).

2. **Three high-value results are already on disk or minutes away and cost 0 additional GPU-h to read:**
   - `r5031–r5032` (`Op` at `16K .50`, done) -> immediately yields `owed 66` (whether `Op` keeps `X`'s `+6.8 [0.5, 13.0]` lead inside `H`'s limit at 16K).
   - `r5083–r5086` (`step 383`, `Og` at `8K`/`16K .50`) -> tells whether our stored-path queue beats GGA Eq. 8 in answers.
   - `r4985`, `r4987` (Falcon-H1R-7B coupled-fork pilot `step 375`, both done) -> tells the within-trunk flip rate and whether cross-architecture answer confirmation on H1R is affordable (`<= 5–6` GPU-h for 3 pp).

3. **Zero-cost novelty and equal-memory debt can be cleared in parallel before any further big table runs:**
   - Reading `QBitDelta` (`rs-12098009`) and `FisherQuant` (`2612.33476`) in full (`owed 22`, [owed.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/owed.jsonl#L30)) is overdue and required before claiming novelty for the stored-path price.
   - Physical peak memory (`owed 2`) has never been verified for the current plain-code engine (`k371c.sh`) against `PM-KVQ` (`H`/`E`); measuring it now (~0.5 GPU-h) ensures equal-memory acceptance holds before investing more in Qwen tables.

#### Cheapest decisive test (~4–5 GPU-h after reading the completed runs)

1. **Read what is already done (0 GPU-h):** Grade `r5031–r5032` (`16K .50 Op` + `reach376.py` split, `owed 66`), `r5083–r5086` (`step 383` `Op` vs. `Og` on both sides of `H`'s limit, `owed 68`), `r5033–r5034` (`16K .60 Op`), `r5087–r5089` (`4K .70`), and `r4985`/`r4987` (H1R coupled-fork flip rate).
2. **Run `UnifQ` (score-free equal-reach dynamic control) on Qwen3.5-4B `8K` and `16K .50` (~3.5 GPU-h on `k371c.sh`):** Same exact prompt, plain nearest+PW every-write state code, KIVI+rotation g128 KV, ledger cap, and 2-bit floor as `Op`. Whenever memory fills, lower KV `4->3->2` first (by layer/head order, no score), then state heads uniformly tier-by-tier (`8->6->4->3->2`, fixed tie-break, no score). Compare `Op - UnifQ` pooled over `8K` and `16K` (800 paired rows, `M = 3.0` pp, 95% CI), split inside and beyond `H`'s length limit.
   - *Only if `Op - Og >= 3.0` pp (CI > 0):* run `owed 67` (exact width-held GGA head order from `mk363q.py:27-40`) before crediting head order vs. width counts.
3. **In parallel (~0.5 GPU-h + CPU):** Measure true physical peak GPU memory (`owed 2`) of `Op` vs. `H`/`E` on `k371c.sh`, and finish `owed 22` (read `QBitDelta` and `FisherQuant` in full).

#### What each outcome changes

- **If `Op - UnifQ >= 3.0` pp (CI > 0) AND `Op - Og >= 3.0` pp (CI > 0) (and survives `owed 67`):** Contribution 1's stored-path score and joint queue are validated in generated answers at equal reach and equal codec. Proceed immediately to Falcon-H1R coupled answers (if `r4985`/`r4987` flip rate allows `<= 6` GPU-h) and remaining original-code parity checks (`owed 43`) to lock D1.
- **If `Op - UnifQ >= 3.0` pp (CI > 0) BUT `Op` ties `Og` (upper CI `< 3.0`):** Dynamic *scored* allocation works, but GGA Eq. 8 suffices for head order on Qwen; the project's distinct algorithmic value is then either (a) the **unified KV↔state exchange rate** (testable by `KV price x4 / ÷4` on `16K .50`) or (b) **cross-architecture transfer** to Mamba-2 (where `SP/G2 = .709` nearest and `.835` under SR on Falcon-H1R—trigger coupled H1R answers if `r4985`/`r4987` permits).
- **If `Op - UnifQ` upper CI `< 3.0` pp:** Cut ordering does not move answers on Qwen's MATH/ZebraLogic tasks at `.50`—the entire `.50` win is dynamic reach to the 2-bit floor. Stop spending GPU-h on Qwen score tuning; ask the user to confirm (i) running an uncompressed reference row and (ii) either adopting a harder, content-sensitive published long-output benchmark (user 12-30 17:08) or pivoting Contribution 2 to a codec that lowers the 2-bit floor / improves Mamba-2 state fidelity.

#### Comparison with continuing and the strongest unmeasured alternative

- **Vs. continuing the current course (`i29` choice, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L8056)):** Continuing `step 383` alone leaves a blind spot: if `Op` ties `Og`, we still do not know whether *any* score beats score-free dynamic lowering (`UnifQ`), and we still lack physical peak verification (`owed 2`) and `QBitDelta`/`FisherQuant` novelty checks (`owed 22`). Adding `UnifQ` (~3.5 GPU-h) right behind `step 383` closes that blind spot cleanly.
- **Strongest unmeasured alternative — Re-opening Contribution 2 via Read-Shaped Rounding (`RSR`) on Mamba-2 hybrids (Nemotron-3-Nano-4B & Falcon-H1R-7B) or subspace/low-rank state compression:**
  - `RSR` (without dither) is the *only* non-published state-codec change that lowered KL under real gradual cuts on Qwen (`rivals/ours = 1.28–1.38×`, `r4988`, `r4999`; `0.51–0.58×` once in 9, `r4978`), yet it has **never been measured on Nemotron or Falcon-H1R**. On Nemotron 4-bit/3-bit, stochastic rounding loses badly (`2.24×`/`1.23×`, `r4629`), so a deterministic read-weighted rounding rule that avoids SR's variance blow-up could be a genuine cross-hybrid Contribution 2. (Outside the project's current methods, system-theoretic **Balanced State Subspaces / HARP** for Mamba-2 state compression is a strong recent axis, though the user previously questioned pruning-like state reduction on 12-30 05:43.)
  - *Cheapest observation that could change this recommendation:* One `hy372.py` held-width KL run (~0.8 GPU-h) testing dither-free `RSR` against nearest and SR on Nemotron-3-Nano-4B (`4/3` bit) and Falcon-H1R-7B (`8/4` bit). It is worth buying *immediately after* `UnifQ` if `Op` fails to beat `UnifQ` or `Og` (or in parallel on Slurm if cards are free), because if `RSR` cuts Nemotron 4-bit KL by `>= 20%` without hurting H1R, it revives Contribution 2 with a clean, hardware-friendly, cross-hybrid mechanism.

---

#### Progress

#### What changed in the last six hours (21:45 → 03:45) and what the `1231-2145` choice established

The `1231-2145` choice (`D1 D3 D2`, `B1`) was executed thoroughly and produced the cleanest attribution of the entire week—at the cost of retiring every custom codec component:

| Line | Runs / Files | What it established | What stays open |
|---|---|---|---|
| **Matched-codec Qwen attribution (`steps 369, 370, 372, 376`)** | `r4843`, `r4866–r4869`, `r4928`, `r4969–r4976`, [facts29.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/facts29.md) | `B1` resolved and tightened (`p180`): `Op` (our schedule on rivals' plain nearest+PW every-write code) beats all 4 PM-KVQ rivals at `.50` on counters (`+3.3` to `+7.8` lines; slips not robust, `p182`) and main table (`4K +13.2`, `8K +7.5` over 5-bit `H`), but `reach376.py` proves the `.50` main-table lead over `H` is **100% reach** (`-0.2` at 4K, `+0.8` at 8K inside `H`'s limit). At `.60`, `Op` ties `H` (`72.5/74.5`, `66.5/65.8`). `X - Op = +0.44 [-2.31, 3.12]` pooled -> **dither, RSR, and write correction left the method**. | `16K .50 Op` (`r5031–r5032`, done, unread, `owed 66`); `step 383` `Op` vs. `Og` (`r5083–r5086`, finishing); score-free `UnifQ`; physical peak (`owed 2`). |
| **Falcon-H1R head order under uniform SR (`step 374`, `owed 51`)** | `r4925–r4927`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L7839) | Under uniform SR on H1R (`8K .50` real queues, KL), our head order beats GGA at equal width counts (`DS/CS = .835 [.772, .963]`, resting on 3/8 texts, `p182`) and with counts (`SS/GS = .653 [.577, .739]`, 8/8). | Coupled-fork answers pilot (`step 375`, `r4985`/`r4987`, just finished, unread). |
| **Qwen rounding grid, real-cut codec & rounding predictor (`steps 373, 377, 380`)** | `r4947–r4950`, `r4978–r4981`, `r4988–r4999`, `r5003–r5006`, `r5070–r5073`, [read380.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read380.txt) | **Qwen reverses H1R:** nearest beats SR at every width (`1.58–25.9×` every write; `1.14–3.68×` once in 9). Under real gradual cuts, `RSR` alone lowers KL (`rivals/ours = 1.28–1.38×`), dither hurts at 7.5K (`.880`), write correction is neutral (`.98–.99`). Step 380 predictor passed `9/11` unseen cells (failing Qwen every-write 3b/2b on single-head RTN runaway), beaten by `always-nearest` (`11/11`) -> **rounding predictor closed (`i29`)**. | Whether `RSR` transfers to Mamba-2 hybrids (Nemotron/H1R); Contribution 2 has no active candidate. |
| **Faithful baseline rebuilds (`steps 367, 368`)** | `r4936–r4943`, `r4964–r4968`, `r5000` | `2611.38968` own asymmetric code + PW (no error feedback) scores `0.0–0.2%` across `.50/.60` (`r5000` proved all `.50` faults were NaN runaways in dead texts: FINAL). PM-KVQ IP (`step 368`) changes no `.60` verdict (`-3.0` to `+3.0`, all CIs hold 0) and is infeasible at `.50`. | `4K .70` (`r5087–r5089`, finishing); `owed 43` (original-code checks for GGA+PW/PM-KVQ/2611.38968). |
| **Engine speedup (`steps 378, 381`)** | `r5001`, `r5069` | Non-blocking uploads (`step 378`) gave only `1.6%`. Single-pass state cuts (`step 381`) cut state-cut time `155 -> 31.9 ms/event`, raising decode GPU busy `72.5 -> 82.6%` at bit-identical output (`k371c.sh`). | `hy375b.py` syncs only if H1R coupled answers continue. |

#### Three-day context (12-28 → 01-01) and root cause of where progress stalled

Over 12-28 to 12-30, the project built the joint greedy queue, exhausted order/surrogate search on Qwen, and explored forgetting, write correction, dither, and fold-once-in-9. On 12-31 to 01-01, extending to Mamba-2 hybrids and auditing baseline/codec parity systematically stripped away every confound—revealing that the custom codec elements do not help answers on Qwen (`+0.44` pooled), that `2611.38968` collapses without error feedback, and that `Op`'s `.50` lead over 5-bit PM-KVQ is pure reach.

**Root cause of the stall:** **Evaluation blindness at the answer endpoint.** On MATH and ZebraLogic, ended texts are `95–100%` right in every non-collapsed arm (`facts29.md`), and even `+20%` more memory (`.60` vs. `.50`) moves accuracy by only `-3.2` to `+5.2` pp inside `H`'s reach ([room50.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/room50.txt)). Meanwhile, the project repeatedly evaluated new scores and codecs against static-state rivals (mixing score quality with the 2-bit floor's reach) instead of testing against an equal-reach, score-free dynamic baseline (`UnifQ`), and still lacks a published long-output benchmark where compression causes measurable content errors before the memory wall.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

1. **Slow state cuts in `k371.sh` (`2.3` of `9.2` card-hours lost in 24 h, [gpu_use.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/process/review/0101-0345/gemini/gpu_use.txt), [gpu_loss.json](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/gpu_loss.json)):**
   - `gpu_loss.json` blamed `Store.t` (`pkv179k.py:33`, 54% of Python samples), leading `step 378` (`r5001`) to spend a test cycle on non-blocking uploads (`1.6%` gain) before phase profiling revealed `342/1,110 s` (`125–155 ms/event`) was spent in `cut365.py`'s `10,200` torch calls per state cut (`step 381`, `r5069`, repaired to `31.9 ms`). Overall 24 h gs14 utilization improved from `68%` to `76%` (`42.4` of `175.3` card-hours lost; Slurm `91%`, `2.1` of `22.9` lost).
   - *Why it could happen:* Stack sampling attributes GPU wait time to the nearest host sync call rather than separating phase wall-times.
   - *One change that ends it:* Print a 5-line phase breakdown (`load`, `prompt`, `decode`, `state_cut`, `kv_cut`) automatically on every smoke/first run of any driver before queueing a multi-seed batch.

2. **Premature `step 380` rounding predictor (~2.5–3 GPU-h, `r5003–r5006`, `r5030`, `r5051`, `r5070–r5073`) closed 50 minutes after completion:**
   - `mk380.py` froze an absolute pass criterion (`<= 2` wrong of 11 unseen cells) without checking that `always-nearest` already scored `11/11` on those exact cells ([read380.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read380.txt)) and without including `RSR` (`p184`, `owed 63/65`).
   - *Why it could happen:* Predictor preregs did not enforce a pre-submission check against the best constant rule and direct calibration search.
   - *One change that ends it:* Require every predictor `mk*.py` to compute and assert headroom above the best constant rule and direct calibration search on the target cells before GPU submission.

3. **Prior negative results omitted from `facts*.md` in both `i28` and `i29`:**
   - [facts376.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/facts376.md) omitted step 305's answer losses of once-in-9 (`r4075, r3913, r3918`), and [facts29.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/facts29.md) omitted `r3541`/`r3581` (shuffled-head losses), causing wasted proposal bandwidth in both idea rounds.
   - *Why it could happen:* `facts*.md` is compiled manually rather than querying `results.jsonl` for the arms under discussion.
   - *One change that ends it:* Auto-append a `results.jsonl` grep summary for every arm/control mentioned in `own*.md` before launching an idea round.

4. **Preventable operational churn (`gs14 /SSD` disk full at `02:30` rejecting `r5017–r5029` with `rc 9`; `r4982` H1R pilot crash at 19 min):**
   - `gs14 /SSD` hit `19 GB`, bouncing 13 queued runs (plus 7 mistyped requeues `r5037–r5043` withdrawn), and `hy375.py` crashed on multi-couple noise-slot recycling not exercised by the 1-item smoke `r4962`.
   - *Why it could happen:* No automatic cleanup of md5-verified `/data-store1` copies in `gs14d.sh`, and 1-item smokes do not test slot recycling.
   - *One change that ends it:* Add an automatic md5-verified `/SSD` free-space guard to `gs14d.sh` and require `batch >= 2` / `couples >= 2` in smokes for any slot-recycling driver.

---

#### Material Uncertainties

- **Three key runs just finished or are finishing unread:** `16K .50 Op` (`r5031–r5032`), `step 383` `Og` (`r5083–r5086`), and the H1R coupled-fork pilot (`r4985`/`r4987`). Their numbers immediately determine whether `Op` has any within-reach lead at 16K, whether `Op` beats `Og`, and whether H1R coupled answers are affordable.
- **True answer ceiling (`U`) on Qwen main tasks is still unknown:** No uncompressed W4 reference row exists on these items (asked of the user, unanswered); `room50.txt` uses `.60` arms rather than uncompressed.
- **Physical peak memory (`owed 2`)** is unmeasured on the current plain-code engine (`k371c.sh`), and `QBitDelta`/`FisherQuant` (`owed 22`) remain unread in full.
- **Budget:** E-0194's budget was raised from 1,600 to 1,700 GPU-h at `01:13` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L7986)); spending should stay tightly gated on decisive controls (`UnifQ`, `owed 2`, and H1R only if the pilot passes) rather than more Qwen `.70/.80` sweeps.

## D2 (direction)
- next: Run four reference rows on the 8K main items with nothing cut (W4, 200 items x 2 seeds): R0 exact state and KV; R1 state 8 bit nearest + PW at every write, KV exact; R2 state exact, KV 4 bit; R3 as R1 with stochastic rounding. Read not-ended %, tokens and right %, maths and puzzles apart. Let step 383 finish beside it; do not raise the Falcon-H1R draws; keep .70 cells on Slurm at low priority.
- why: At .60 no text is stopped by memory, yet about a third of texts (half of maths) do not end in every arm, ours and rivals alike, and ended texts are 96 to 97 % right. A 12-28 record says the uncompressed model ends far more and names this row; published work reports nearest rounding of the state lengthens Qwen3.5 reasoning. Order and code tests keep returning 'not shown' because the room of their cells was never measured.
- evidence: read376_60u.txt (Op not ended 31.5, maths 50.5; 5-bit form 32.2, 47.8; full memory 0.0); log.md:4845 (BF16 N8 ends 92.2, maths 73.5; W4 unfinished 65 vs 55, r200); facts376.md:13 (no uncompressed row); r4976 X - Op maths -9.3 [-15.8, -2.9], puzzles +6.9 [1.7, 12.1]; maths379.txt (5-bit form ends 95 of 182, others 70 to 76); room50.txt; r4947; r5073; r4985 +0.5 [-5.0, 6.0]; arXiv 2611.12127
- test: R0 against R1, R2, R3 and the .60 arms on file: paired not-ended % in maths at 8K; cost: about 3 to 4 GPU-h, four cards, about two hours (reviewer's estimate)
- decide: if R0 ends at least 10 points more maths than R1 then the state start code is the main loss: reopen contribution 2 against the uncompressed length with R3 as rival; if R0, R1, R2 all end far more than the .60 arms then the cuts make the loss and the score is judged at .60; otherwise (R0 itself about 30 % not ended) stop the .60, .70, .80 cells, judge the score by reach at .50, KOR logic and counters, and ask the user about the regime and the floor

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 0101-0345 (blind reviewer: claude)

#### Recommendation

**Measure where the answers are lost before any further test of the score or the code: run four reference rows on the 8K main items, with nothing cut.** Every arm in the main table, ours and the rivals', shares the same start (W4 weights, 8-bit nearest state stored at every write, 4-bit KV). No row shows what that start costs on these items.

The four rows, each 200 items x 2 seeds at 8K with no cap and no cuts, read as not-ended %, tokens, and right % for maths and puzzles apart:

| Row | State | KV | What it isolates |
|---|---|---|---|
| R0 | exact | exact | the W4 model itself (the row "asked of the user, unanswered", `facts376.md:13`) |
| R1 | 8 bit, nearest, PW, every write | exact | the state start code |
| R2 | exact | 4 bit | the KV start code |
| R3 | 8 bit, stochastic rounding | exact | the published cure for state-rounding length growth |

**Why this is the strongest move now**

- **The largest loss in the table is not the one the project is working on.** At 8K .60 no text is stopped by full memory, yet 31.5 % of Op's texts and 32.2 % of the 5-bit form's do not end. In maths it is 50.5 % and 47.8 % (`read376_60u.txt`). Right-among-ended is 96 to 97 % in every arm.
- **A record on file says the uncompressed model ends far more.** The 12-28 11:44 log entry (`log.md:4845`) gives the BF16 original at N8 ending 92.2 % (maths 73.5, puzzles 95.6), on other items. It also says W4 alone lengthens maths (unfinished 65 against 55 %, r200), and "whether 8-bit state or W4 does it needs the W4 reference row". That row was never run.
- **Published work names the suspect.** I opened "Lost in Rounding" (arXiv 2611.12127). It reports that nearest rounding of a BF16 state makes hybrid reasoning models think longer. On Qwen3.5-9B cap hits rise from 118 to 223 and accuracy falls from 85.6 to 70.8 %. It attributes this mostly to rounding bias, and stochastic rounding at the same width removes it. Our arms round to 8 bit, not 16.
- **The state code moves maths endings by about 10 points, in both directions.** At 8K .60, X minus Op is -9.3 [-15.8, -2.9] on maths and +6.9 [1.7, 12.1] on puzzles (r4976). The 5-bit form ends 95 of 182 maths texts against 70 to 76 for every other arm, cause unknown (`maths379.txt`). No ordering effect on file is that large.
- **KL on given texts cannot see this.** Rounding on Qwen was judged by teacher-forced KL (step 373) and contribution 2 was then closed (i29, 03:04). KL measures fidelity on a fixed text, not whether free generation runs longer.

**What each outcome changes**

- **R0 ends many more maths texts than R1 (10 points or more):** the state start code is the largest loss at .60 and every rival carries it. Contribution 2 reopens with a real target: a state code for falling widths judged by the uncompressed model's own length, with R3 as the published rival. Contribution 1's price would also need a term that KL does not give.
- **R0, R1 and R2 all end far more than the .60 arms:** the loss is made by the cuts. Then order and timing have room at .60, and the score has a cell where it can be judged.
- **R0 itself leaves about 30 % not ended:** the loss is W4 or the items. The .60, .70 and .80 cells cannot separate any two methods; stop them. Answers for the score then come only from reach at .50, KOR logic and the counters, and the user is asked about the regime.

**Cost.** About 3 to 4 GPU-h, one card each, read within about two hours (my estimate from the 0.7 to 0.9 GPU-h cells of step 376).

**Does it need the user?** The wait is recorded as the researcher's own ("the W4 reference row waits for the user's word", `log.md:4848`). I found no user word against it in what I read. Reference rows were run without asking on the counters, KOR logic and Falcon-H1R. I would tell the user and run it as a diagnostic told beside the table.

**Against continuing as queued.** Step 383 (our queue with GGA's head order, 8K and 16K .50) is on cards and should finish. Its likely reading is "not shown":

- Inside the 5-bit form's length limit even arms with a fifth more memory gain only -3.2 to +6.8 (`room50.txt`).
- Our head order and GGA's give KL 1.001 and answers +0.41 on the Qwen counters.
- The i29 decision already names what follows a null: "where is there a hybrid and a long-output task with room". The four rows answer that for the main tasks at once.

Do not raise the Falcon-H1R draws (15 GPU-h for an effect expected under 3 points). Keep the user-ordered .70 cells on Slurm at low priority.

**Strongest alternative nobody has measured.** Lowering the floor, which is the only lever that moved answers by more than 10 points (reach). Our "2-bit" state costs 4.45 bit a value with scale and queue, and the exact window is 256 tokens against KIVI's 128 (`RESEARCH.md` Queue, 12-28). The cheapest observation needs no GPU: the tokens of reach a MB at 8K and 16K .50, times the finishing hazard already computed on 12-28 (352 more tokens gave 2.2 to 5.9 points). It does not change the recommendation, because the four rows bound every cell and the floor needs the user's word on the menu.

#### Progress

**Six hours (21:45 to 03:46)**

The last choice (D1 D3 D2) was carried out in full and most of it came back negative.

| Line | Result | Runs |
|---|---|---|
| Counters, allocation alone | Our cuts on the rivals' plain code lead all four PM-KVQ forms at .50 (+3.3 to +7.8 lines). Not shown at .60 (+0.5, +1.6, +1.1 against three of four). The recall-slip reading at .50 rests on one text. | r4866, r4869, r4928 |
| Main table, allocation alone | Op leads every PM-KVQ form at .50 (4K +13.2 to +38.2, 8K +7.5 to +20.5). Against the 5-bit form the lead is reach only: inside its limit -0.2 at 4K and +0.8 at 8K. No lead over the 5-bit form at .60. | r4970, r4972, r4974, r4976 |
| Our state code | X minus Op holds 0 in all four cells, pooled +0.44 [-2.31, 3.12]. Dither, read-shaped rounding and write correction left the method. | step 376 |
| Rounding on Qwen | Nearest is best in KL at every width; stochastic is 1.1 to 26 times worse. The opposite of Falcon-H1R. | r4947 |
| Rounding predictor | Passed its frozen rule (9 of 11 cells), but always-nearest is right in 11 of 11. Closed. | r5073, i29 |
| Head order on Falcon-H1R | KL .835 [.772, .963] at equal counts, resting on three of eight texts. Coupled answers +0.5 [-5.0, 6.0], not decided. | r4925, r4985 |
| Rivals rebuilt | PM-KVQ with its integer program changes no verdict. 2611.38968 with its own state code collapses to 0.0 to 0.2 right (run without its error feedback, by the user's word). | r4939, r4964, r5000 |
| Engine | State cuts 155 to 32 ms an event, steps 1.185 times faster, byte parity. | r5069 |

**Three days.** 12-28 to 12-30 built the queue, closed the search over orders (step 294: none of 42 queues 3 % below X) and found fold-once-in-9. 12-31 took the price to other hybrids and found the state store's build-up. 01-01 stripped the method to its price and queue on the rivals' code, and found the lead is reach.

**What the last direction left open**

- Whether anything in the method beyond "the state may be lowered too" earns answers.
- Why about a third of texts do not end at .60 in every arm.
- Whether a state code can change answers other than through length.

**Root cause of the stall.** The choice of where to look, not a shortage of ideas. The project has tested "does a better order or code give answers" at least six times in cells whose room was unmeasured or already known to be small:

- step 294 (orders);
- step 298b (.989 of X);
- step 336 (all cuts cost +0.48 lines on counters);
- r4334 (head order +0.41);
- steps 372 and 376;
- now step 383.

Each returned "not shown". Meanwhile the one loss large enough to matter, texts that do not conclude, was set aside as "length" and never traced to its source.

#### Records missed, work bought twice, GPU time

- **The 12-28 note on where points can be won (`log.md:4845`) was written and not applied.** It names the reference row that would split W4 from the 8-bit state. The row then waited four days for a person while the main table was built three times around it.
  - Why it could happen: an answers test can be queued without a measured room for its cell.
  - One change: a cell enters `plan.md` for an answers test only with its room on file (uncompressed minus the best arm, inside reach); a cell with room below the bar is closed.
- **The last review's length readout (D2) was put behind a KL gate.** The choice said it "comes only after a rounding wins on Qwen", and winning was judged by KL. The same cause and the same change as above.
- **GPU use** (`gpu_use.txt`): 42.4 of 175.3 gs14 card-hours counted lost in 24 h. In this window the item is `k371.sh` (2.3 of 9.2), the one-by-one state cuts, repaired by step 381. Nothing else of consequence.

#### Uncertainties

- The 73.5 % maths figure is BF16 weights on other items, and counts "ended" only. The true gap on the present items may be much smaller; that is what R0 measures.
- The published length effect is for a 16-bit state. Stochastic rounding is far worse than nearest in KL on Qwen at low widths, so R3 may fail at 8 bit.
- The user said on 12-29 that gains from making texts end are not allocation. Restoring the uncompressed model's own length is a different thing, but that reading is mine and should be put to the user with the rows.
- The budget was raised from 1,600 to 1,700 GPU-h at 01:13 by the researcher. I found no user word for it; the charter lists budget changes as a blocking checkpoint.
- I read only the abstract page of 2611.12127. I ran no code and wrote nothing.

Sources: [Lost in Rounding, arXiv 2611.12127](https://arxiv.org/abs/2611.12127)

## D3 (direction)
- next: Finish step 383 and add one 8K .50 continuation of PM-KVQ with its 5-bit GGA+PW state, lowering state by GGA marginal cost only when another KV block cannot fit.
- why: Almost the entire natural-answer advantage comes after the strongest rival stops. Step 383 shares the joint timing decision between arms. The continuation tests whether the joint search preserves more usable answers than simply enabling further compression at the boundary.
- evidence: E-0194/log.md r4972 at 02:32: +7.5 points overall, +0.8 inside the rival limit, +6.8 beyond. r3757-r3758 and r3760-r3761 recovered 29 and 18 answers through extensions. r3759 showed rapid damage in the final low-bit state. code/mk383.py holds KV decisions and the state byte schedule fixed.
- test: Check attainable lengths on CPU, reproduce the original rival prefixes, continue its stopped items under the existing width menu and plain every-write code, compare Op, Og and the extension over 200 paired items and two seeds, and measure packed peak and speed.; cost: Estimated 1-3 additional GPU-hours plus CPU feasibility and analysis, alongside the queued step 383 and Falcon pilot.
- decide: If Op gains at least 3 points with the paired interval above zero, isolate the winning schedule component and replicate on Falcon. If the upper bound is below 3, retain the reach result and redirect method development toward repeated low-bit state damage. Otherwise use 16K and the Falcon pilot to choose the next informative setting.

### D3: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish step 383, then test whether the strongest published combination can recover the entire 8K lead simply by continuing to compress its state when its KV cache runs out of room.** This is the cheapest way to establish what the joint search contributes beyond the ability to generate more tokens.

The distinction matters for the user's goal. At 8K and the .50 memory cap, the current method earns 7.5 percentage points over PM-KVQ with a 5-bit GGA+PW state. Of those, 6.8 points come after the rival has stopped generating. Before that boundary, the estimated advantage is just 0.8 points, with an interval from −6.0 to +7.2 (`E-0194/log.md`, r4972, 02:32).

That is a real result for dynamic allocation. It leaves a more interesting research question open. Does deciding **when to sacrifice state precision instead of KV precision** preserve the model's ability to finish correctly, or could the published methods recover those answers by making their state smaller only when necessary?

#### The decisive comparison

Use Qwen3.5-4B W4, 8K, .50, the existing 200 items and two seeds. Keep the corrected prompt handling, precision menu, cache window, plain nearest rounding, PW and every-write rule.

| Arm | Decision being tested |
|---|---|
| Op, already measured | The project's joint price and search |
| Og, step 383 | The same KV decisions and state byte schedule, with GGA's state cost |
| Extended 5-bit PM-KVQ, proposed | Follow the published combination exactly until its next KV block cannot fit. Then lower state heads by GGA's marginal cost per byte as needed to continue |

For the third arm, derive the continuation from the actual 5-bit plan, allowing only downward transitions. Use the existing GGA cost table and byte accounting in `code/mkw322.py`, `code/mk214.py` and `code/mk383.py`. First check on the CPU that this continuation can attain Op's maximum length under every item's cap. If it cannot, compare at the actual common limit and report the difference in attainable length separately.

This is a diagnostic extension of the published combination. Keep the original published comparison intact. The user explicitly objected to making hand-designed alternatives a requirement for a contribution (`process/goal_sources.md`, 12-28 06:13). This test answers a causal question about the proposed method. It also respects the latest instruction, “GGA+PW + KV 고정 배분 는 재지 마셈” (01-01 00:58). KV remains progressive throughout.

The cheapest implementation reuses the 5-bit arm's already completed answers. Only regenerate its memory-stopped items, verifying that their tokens match the original run up to the boundary. Preserve batch and sampling behavior where necessary. If prefix reproduction fails, run the complete arm instead.

Report paired accuracy over all 400 generations, resampling items with both seeds together. Also report the number of newly correct answers after the old stopping point, termination, and accuracy through the common length limit. Verify packed peak memory and generation speed alongside the comparison.

I would use the existing three-point materiality threshold from step 383.

- **If Op beats the extension by at least three points with the paired interval above zero**, early joint allocation is earning answers even when the alternative can continue. Compare Og with the extension to locate the contribution, then replicate the winning decision on Falcon-H1R.
- **If the upper bound is below three points**, the simple continuation explains most of the practical benefit in this setting. Retain the dynamic allocation result and redirect method development toward the cost of repeated low-bit state updates.
- **If the interval remains inconclusive**, report that uncertainty. Use the 16K results and the Falcon pilot to choose the next informative setting before adding seeds.

Estimated additional cost is roughly 1–3 GPU-hours, based on the current 8K generation jobs, plus a CPU feasibility check. This is an estimate, particularly because reproducing the original sampling may require a complete rerun.

#### What changed in six hours

#### 1. The allocation result is considerably more credible

The previous review's correction-free comparison was completed and then strengthened.

At .50 on 100 interleaved-counter texts, removing write correction retained the advantage over all four PM-KVQ forms. The researcher then removed the remaining differences in rounding and dither. The resulting plain-code schedule scored 45.4% against the strongest rival's 42.1%, with a gain of 3.32 points [0.90, 5.81]. On lines both wrote, the gain was 2.90 [0.34, 5.39] (`log.md`, r4866, r4928, 22:33–23:39).

This is evidence that allocation can preserve generated content. Its extent is uncertain. The recall-error interval includes zero after removing one influential text, and at .60 the plain schedule did not establish a lead over the strongest rivals (`log.md`, 00:32).

The more important advance is step 376 on natural answers.

| Setting | Plain joint schedule | PM-KVQ + 5-bit GGA+PW | Difference |
|---|---:|---:|---:|
| 4K .50 | 63.2 | 50.0 | +13.2 |
| 8K .50 | 55.8 | 48.2 | +7.5 |
| 4K .60 | 72.5 | 74.5 | −2.0 |
| 8K .60 | 66.5 | 65.8 | +0.8 |

Source: `RESEARCH.md`, steps 368 and 376, r4969–r4976. Differences use the unrounded results.

The added state code contributed only +0.44 points [−2.3, 3.1] pooled across these four settings. Removing it from the main method was justified. At 8K .60 it even concealed a substantial difference between maths and puzzles.

The baseline repairs also matter. PM-KVQ's sensitivity and integer program are now represented in the relevant .60 comparisons. At .50 the program cannot find a feasible assignment at the target length, so the all-2-bit endpoint remains. The asymmetric state code of 2611.38968 was tested, although its error feedback remains omitted. Its very low scores should be reported with that qualification (`log.md`, r4819, r4940–r4943, r4964–r4968, r5000).

#### 2. The second contribution has a useful finding but no demonstrated new method

The previous review correctly identified the reversal between architectures as worth investigating.

- Falcon-H1R's stored-path head ordering reduced KL to .835 [.772, .963] of GGA's under stochastic rounding at equal width counts. Allowing the width counts to change brought the ratio to .653 [.577, .739] (r4925).
- On Qwen, stochastic rounding at every write made KL **23.9 times worse at 4 bits and 25.9 times worse at 3 bits**. Nearest rounding also won the corresponding once-in-nine comparisons (r4947).
- Under actual gradual cuts on Qwen, read-shaped rounding accounted for essentially the entire improvement in fixed-text KL from the elaborate state code (r4988–r4999). That improvement did not translate into a demonstrated pooled accuracy gain.

The predictor passed its numerical rule narrowly. It picked the correct side in nine of eleven decided Qwen and Nemotron comparisons. Always choosing nearest picked eleven of eleven. Its two large errors came from individual low-bit heads whose linearized predicted damage grew without bound (`log.md`, r5003, r5070–r5073, 02:31–02:58).

Closing that predictor was sensible. The broader per-head selection, exact-scale diagnostic and published-mask comparison from the previous review were not established. Their absence limits the claim about why architectures differ. It does not justify another broad rounding grid now.

#### 3. The current experiment addresses an important part of the score

Step 383 is well chosen. The earlier shuffled-head result already showed that order can matter, with a 12-point loss at 8K .50 (r3541). The stronger question is whether the project's price improves upon an informed published cost.

The researcher also accepted p185's important correction before seeing the output. Og can change both which heads are lowered and how far they are lowered. The width-held control is therefore owed if Op wins (`code/mk383.py`, `log.md`, 03:35, owed 67–68).

The remaining limitation is structural. Og inherits Op's KV cuts and state byte schedule. Even a decisive tie leaves the common joint schedule unevaluated against another way of reaching the same length. A win still leaves the timing decision shared by both arms. That is why the proposed continuation is the next comparison.

#### What the preceding three days tell us

The main obstacle has been **using evidence about local quantization damage to choose a research direction before establishing which generated answers a better decision could recover**.

Several earlier results already point to the distinction.

- **December 29.** A state-price improvement appeared after more than 640 writes at low precision, while many actual 8K generations experienced the relevant compression for at most 128 tokens (`log.md`, p117, 04:46). The exchange between state and KV was already being investigated at the level of actual decisions.
- **December 30.** Step 294 showed that accounting for the age of each cut reconstructed gradual KL closely, with ratios .974 and 1.008. The subsequent search over 19 perturbations found improvements of roughly 1.5% in KL, and the per-text improvement failed to transfer to other blocks (r3799, r3811–r3818). Step 308 varied the exchange rate over a factor of sixteen and moved counter accuracy by at most 0.6 points under the older write rule.
- **December 30–31.** Step 289 had already demonstrated the value of continuing beyond an existing stopping point. It recovered 29 correct answers at 4K and 18 at 8K while preserving every original correct answer (r3757–r3758, r3760–r3761). Step 292 then showed that the final low-bit state could rapidly destroy a continuation even when no further compression occurred (r3759). Step 318 similarly separated the effect of releasing storage late from the effect of searching jointly over storage and precision (r4075).

These results explain why a continuation is especially informative now. A later stopping point creates an opportunity to finish. The quality of the state arriving at that point determines whether the opportunity is usable.

The earlier continuation experiment used row removal, which the user questioned as a contribution. The proposed experiment stays entirely inside the current head-width menu. Its purpose is to measure whether the joint schedule reaches the memory boundary with a better usable state.

The earlier evidence was available and several parts were applied. The missing connection is that the project has repeatedly extended **its own** method to diagnose reach, while the strongest progressive rival's stopping boundary still carries almost the entire current headline difference. I found no recorded matched continuation of that rival.

#### Why this comes before the alternatives

**Continuing the current plan alone** would establish whether the stored-path state score improves on GGA's head cost. It would leave the central state-versus-KV timing decision largely unexplained. Finish the queued jobs, including the 16K plain-code reading, and add the continuation before opening another search for a score.

**The strongest alternative is a coupled Falcon-H1R answer test.** Falcon has the clearest remaining evidence for a genuine improvement in head allocation. Its KL gain survives the appropriate rounding control, and it provides the cross-architecture evidence the user requested. The cheapest deciding observation is already being purchased by step 375. Read the paired answer disagreement rate, within-item variance and duplicate reproducibility from r4985 and r4987. At 02:54 one part still lacked 59 branches. If the pilot shows useful precision at an affordable sample count, prioritize Falcon immediately after the continuation. The pilot itself cannot establish an accuracy advantage.

**Another state-code search ranks lower.** The architecture reversal is large and scientifically interesting. The current evidence says repeated coding frequency and rounding strongly affect KL, while their benefit on the main endpoint is uncertain. A new method would need to improve upon directly selecting a published rounding on calibration texts and demonstrate a gain under real gradual cuts. The current predictor has earned neither claim.

The equal-measured-peak requirement also remains open for the main accuracy comparison. A ledger advantage is valuable evidence, but the acceptance claim requires the actual packed execution, including transient buffers and throughput (`CHARTER.md` §1.1, `RESEARCH.md` Queue). Measure these on the decisive arms before expanding the table.

#### What would make progress faster

**Make the next idea round start from a table of decisions that have actually been isolated.** For every proposed method, record the strongest published rival, which choices are held equal, which choices remain different, the number of recoverable answers, and the cheapest intervention that separates the competing explanations.

There are two concrete reasons to do this now.

First, the i29 briefing omitted the prior shuffled-head result, leading reviewers to propose repeating it. The researcher recovered the record before launching the repetition (`log.md`, 03:04). The earlier step 318 counter threshold had also exceeded the entire gain available from longer reach, as p160 identified. Both problems arise when an idea round starts from a narrative summary that omits the relevant controls or attainable effect. Generate that comparison table from the experiment records before requesting new ideas.

Second, the residual engineering problem is concentrated enough to handle separately. `gpu_use.txt` estimates 42.4 lost GS14 card-hours and 2.1 Slurm card-hours over 24 hours. These are sampled utilization estimates, not a count of recoverable hours, and they cannot be assigned entirely to this six-hour window.

The two largest hybrid replay scripts account for 11.2 estimated hours together. The newer batched replay reached .044 seconds per token against .203 in the original benchmark, with some parity qualifications (r4898). Step 381 reduced state-cut time from 155 to 32 milliseconds and whole-run time from 258 to 224 seconds with identical output files (r5069). Those are useful repairs. The recurring failure in the coupled pilot also cost at least one 19-minute partial attempt because available batch rows and available paired noise sets were treated as interchangeable (r4982). Keep pair-level admission and test asynchronous completion in the shared replay driver.

There is evidence of real queue pressure, including 25 waiting GS14 jobs at 22:24. I see no consequential evidence that the present delay arose from leaving available cards idle. The larger opportunity is to spend fewer generations on comparisons that cannot distinguish the proposed mechanisms.

