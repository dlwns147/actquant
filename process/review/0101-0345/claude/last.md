# Research review 1231-2145 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-31 21:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1231-2145 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>" [--for <the investigation that owes it>] --blocker B1="<done: how it was resolved | what will be done: it is owed until then>"` (one answer per review, the root decisions.jsonl; it puts the test and each open blocker into `lab.py owe` itself: add there only what else you take). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: Step 369's frozen positive decision cannot attribute a sufficiently large X lead to allocation alone because X retains a write correction absent from the rivals.
- evidence: experiments/E-0194/code/mk369.py:4-7 permits attribution without O at a lead of 2.3 points or more. The cited correction estimate is +2.25 [0.0, 4.5] on different tasks. code/read369.py uses all requested lines for that decision.
- fix: Keep r4794 and r4795. Add matched correction-free O at both caps using joint199.py and mk199.py, and require the common-content and first-error results before attributing the gain to allocation.

## D1 (direction)
- next: Finish queued step 369 (matched every-write counters) while user-ordered baseline rebuilds (steps 367, 368) run in parallel, then run the cross-hybrid held-width rounding criterion grid (owed 53, 45, 46, 48 + exact-scale SR diagnostic) on Qwen3.5-4B and Nemotron-3-Nano-4B alongside SC/GC under uniform SR on Falcon-H1R (owed 51).
- why: Contribution 1 is at its single-cut KL ceiling and step 369 + owed 51 cheaply resolve its open attribution questions, whereas Contribution 2 has no non-published method yet and steps 360/363/364 just exposed a large model- and width-dependent reversal (SR/nearest 0.067 on H1R 8b vs 2.24 on Nemotron 4b) driven by recursive error correlation vs per-fold variance—never yet measured on Qwen3.5-4B or tested per-(head, width) where uniform SR fails.
- evidence: E-0194/log.md: r4440 (E8w/E8 0.994, Qo/E8 0.034), r4495 (H1R sr 0.031 above floor), r4622 (H1R SR/nearest 0.067-0.846), r4629 (Nemotron 0.88 at 8b, 2.24 at 4b, 1.23 at 3b), r4679 (step 364 energy buildup vs 2.2-7.4x fold variance), r4721 (SS/SP 0.534, SB/SS 1.054), p179.md (SC/GC used SB), facts27.md (188/1600 GPU-h left), mk369.py.
- test: Profile/batch hy363, then run 8/6/4/3/2-bit held-width fold-once-in-9 KL on Qwen3.5-4B and Nemotron-3-Nano-4B (8 cal + 8 unseen texts): uniform nearest (A), uniform SR (B), error-recursion rule C_rec, stored-path rule C_sp, exact-scale SR diagnostic (D), decay-band mask 2611.12127 (E, owed 45), and batch-composition duplicate (owed 46); plus SC/GC under SS on H1R (owed 51).; cost: ~1 GPU-h for queued step 369 + ~5 GPU-h for the batched Qwen/Nemotron rounding grid + ~0.5 GPU-h for owed 51 (~6.5 GPU-h total, alongside user-ordered steps 367/368).
- decide: if C_rec or C_sp achieves <= 0.90 of min(A, B) (CI < 1) on Nemotron 4b/3b or Qwen and <= 0.90 of decay mask E on >= 1 model (with <= 1.02 on H1R) then adopt as Contribution 2 and run real queues across all 3 hybrids plus Qwen answers with measured tok/s; else if exact-scale SR (D/A <= 0.90 where B/A > 1) isolates scale feedback then derive and test the scale fix; otherwise close rounding choice for Contribution 2 and dedicate remaining budget to Contribution 1 / D1 closure (owed 2, 12, 13, 22, 43, and owed 1 or coupled H1R pilot owed 33 if step 369 fails and owed 51 <= 0.90).

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Let `step 369` finish (~30 min) while the user-ordered baseline rebuilds (`steps 367, 368`) complete in parallel, then immediately run the cross-hybrid per-(head, width) rounding criterion test (`owed 53`, folding in `owed 45, 46, 48`) on Qwen3.5-4B and Nemotron-3-Nano-4B—alongside the cheap `SC/GC` check under uniform stochastic rounding on Falcon-H1R (`owed 51`).**

#### Why this is the strongest direction for the next six hours

1. **Contribution 2 is currently empty of any non-published method, yet the last six hours exposed a sharp, generalizable mechanism reversal right inside it.**
   - `step 345` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L7202), `r4440`) refuted the waiting-writes hypothesis on Falcon-H1R-7B (`E8w / E8 = 0.994 [0.984, 1.003]`; FP8 writes on exact matrix `0.034`; INT8 writes worse at `1.313`) and pinpointed the **8-bit matrix code** as the `~67%` KL bottleneck.
   - `steps 360, 363(a), 364` (`r4495`, `r4515`, `r4622`, `r4629`, `r4679`) then revealed a clean **model- and width-dependent reversal**: under fold-once-in-9, stochastic rounding (SR) slashes KL on Falcon-H1R at **all five widths** (`0.067 / 0.076 / 0.348 / 0.644 / 0.846` at `8/6/4/3/2` bit) and halves real-queue KL (`SS / SP = 0.534 [0.482, 0.591]`, `r4721`), whereas on Nemotron-3-Nano-4B SR helps slightly at 8 bit (`0.88`) and **loses badly at 4 bit (`2.24 [1.98, 2.82]`) and 3 bit (`1.23 [1.09, 1.33]`)**.
   - `step 364` (`r4679`) identified the physical trade-off behind this reversal: under nearest rounding, successive fold errors accumulate through the recursion (`9–18×` stored energy at 8 bit and `3–4×` at 4 bit on H1R; `3.4–34×` and `2.8–7.7×` on Nemotron), whereas SR kills cross-fold correlation (`|c| <= 0.01`) at the cost of `2.2–2.3×` (H1R) to `2.6–7.4×` (Nemotron) larger single-fold error energy.
   - **Critical gap in what has been tested:**
     - **Qwen3.5-4B** (the primary model) has **never been measured** for SR vs. nearest at held widths (`8/6/4/3/2` bit) under fold-once-in-9.
     - Per-head rounding choice (`SB`) was rejected *only* on H1R (`SB / SS = 1.054`, `r4721`), where uniform SR is already at its ceiling (`0.031` above the floor, `r4495`), leaving no headroom to beat uniform SR—whereas Nemotron flips sign between 8 bit and 4/3 bit.
     - Published work contradicts itself without a width-aware criterion (`k103`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L7350)): `2611.12127` uses a static BF16 decay-band mask; `2611.01864` uses uniform SR and reports it hurts GDN at INT8/INT6; `2611.38968` reports SR is worst at 6 and 4 bit on a 0.8B model. A zero-knob, error-recursion rule (`σ_SR^2 / σ_N^2 < (1 + a φ) / (1 - a φ)` or stored-path replay) that switches a head's rounding **as its width drops during generation** directly serves Contribution 2 (12-30) and cross-hybrid generality (12-31).

2. **Contribution 1 is already at its single-cut KL ceiling, and `step 369` + `owed 51` settle its two open attribution questions cheaply.**
   - `step 369` (`r4794–r4795`, [mk369.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk369.py), ~1 GPU-h) is already queued to test whether our allocation beats PM-KVQ on Qwen counters at **matched every-write rounding** (`X` vs `N/A/H/I`), cleanly resolving the write-rule confound without touching any rival.
   - `owed 51` (`SC / GC` under `SS`'s uniform SR on H1R, ~0.5 GPU-h) fixes the flaw caught by [p179.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p179.md): `r4721`'s `SC / GC = 0.775` used `SB`'s dropped per-head rounding rather than `SS`.

3. **Budget discipline:** Only ~188 of 1,600 GPU-h remain in E-0194 ([facts27.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/facts27.md)). Spending ~5–6 GPU-h now to decide whether dynamic per-(head, width) rounding is a real Contribution 2—while the user-ordered `steps 367, 368` finish the faithful baselines—avoids both abandoning Contribution 2 prematurely and sinking budget into noisy answers before the codec is settled.

#### Cheapest decisive test (~5–6 GPU-h after `step 369` finishes)

1. **Read `step 369` (`r4794–r4795`)** to settle whether `X` beats `N/A/H/I` by `>= +2.0` lines (sim. 95% CI > 0) on Qwen counters at matched every-write rule.
2. **Profile/batch `hy363` first**, then run the **held-width rounding grid (`8/6/4/3/2` bit, fold-once-in-9, KV exact)** on **Qwen3.5-4B** and **Nemotron-3-Nano-4B** (8 calibration texts for constants, 8 unseen texts for verdict; H1R already on file in `r4622`), with six arms:
   - `A`: uniform nearest;
   - `B`: uniform SR;
   - `C_rec`: per-(head, width) choice by the error-recursion criterion `σ_SR^2 / σ_N^2 < (1 + a φ) / (1 - a φ)` (zero tuned constants, measured on set 1; also checks `owed 48` cross terms);
   - `C_sp`: per-(head, width) choice by stored-path replay price;
   - `D`: SR with exact-state row scale (tests scale-feedback `H2` on Nemotron 4b/3b);
   - `E`: published decay-band SR mask (`2611.12127`, `owed 45`) at the same SR head count as `C`; plus a batch-composition duplicate of `A` (`owed 46`) as noise floor.
3. **In parallel (~0.5 GPU-h):** Run `SC / GC` under `SS`'s uniform SR on H1R (`owed 51`).

#### What each outcome changes

- **If `C_rec` or `C_sp` beats `min(A, B)` by `<= 0.90` (CI < 1) on Nemotron 4b/3b or Qwen, beats decay mask `E` (`<= 0.90`) on at least one model, and stays `<= 1.02` on H1R:** Lock it as **Contribution 2**, plug it into real gradual queues on all three hybrids at `.50`, and measure Qwen answers + hardware overhead (`G-97`, counter-hash RNG tok/s).
- **If `D / A <= 0.90` on Nemotron 4b/3b while `B / A > 1` (scale feedback causes SR's loss):** Pivot Contribution 2 to fixing the row-scale rule under SR and re-test on the same grid.
- **If neither `C` nor `D` beats `min(A, B)` and `E`:** **Close rounding-choice as a Contribution 2 lever across all three hybrids.** Immediately shift the remaining budget to locking **Contribution 1 + D1 acceptance**: finish `steps 367, 368` (and `owed 43` original-code checks), read `QBitDelta`/`FisherQuant` in full (`owed 22`), verify physical peak memory (`owed 2, 12, 13`), and—if `step 369` failed—run `owed 1` (rivals under fold-once-in-9 on counters) or—if `owed 51` `SC/GC <= 0.90`—run the coupled-prefix H1R pilot (`owed 33`).

#### Comparison with continuing and the strongest unmeasured alternative

- **Vs. continuing the current course (`i27` choice, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L7477)):** This **continues and sharpens** the `i27` decision (`step 369` -> `owed 53` + `owed 51`, with `steps 367, 368` alongside). The specific addition over `i27`'s plan is including the **exact-scale SR diagnostic (`D`)** in the Nemotron/Qwen grid so that if SR loses on Nemotron due to dynamic scale inflation rather than bias-variance, we catch it in the same pass instead of misreading it as a dead end.
- **Strongest unmeasured alternative — Coupled-prefix `SP` vs. `G2` answer pilot on Falcon-H1R-7B under `SS` (`owed 33`, Codex's `i27` direction):** Contribution 1 still has no unconfounded content-accuracy win on any model, and H1R is the strongest KL win (`SP / G2 = 0.709` nearest).
  - *Cheapest observation that could change this recommendation:* `owed 51` (`SC / GC` under `SS`, ~0.5 GPU-h, already included above) plus checking the upper bound of rescuable puzzles on H1R (`B` wrong after exposure). Even if `SC / GC <= 0.90`, H1R puzzles have tight headroom (`U = 74.5` vs `P4 = 67.0`, `+7.6 [-0.7, 16.1]`, `r4377`) and building a coupled-prefix + coupled-RNG fork engine is heavier than the `5 GPU-h` rounding grid that can simultaneously rescue Contribution 2 across three models. If `step 369` fails *and* `owed 51` passes (`SC / GC <= 0.90`), this alternative moves to first place right after the rounding grid.

---

#### Progress

#### What changed in the last six hours (15:45 → 21:45) and what the `1231-1545` choice established

The `1231-1545` choice (`D1 D2 D3`) was executed decisively and overturned its own leading hypothesis:

| Line | Runs / Files | What it established | What stays open |
|---|---|---|---|
| **8-bit state store (`step 345, 360, 363, 364`)** | `r4440`, `r4495`, `r4515`, `r4622`, `r4629`, `r4679`, `r4721` ([facts27.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/facts27.md)) | **Refuted** FP8 waiting writes (`Qo / E8 = 0.034`, `E8w / E8 = 0.994`, INT8 `1.313`). Proved H1R's 8-bit matrix loss is recursive accumulation of correlated nearest-rounding errors: SR cuts it to `0.031` above floor and halves real-queue KL (`SS / SP = 0.534 [0.482, 0.591]`, 8/8). **Reversal:** Nemotron prefers nearest at 4b (`2.24`) and 3b (`1.23`). | Qwen3.5-4B SR vs. nearest grid (`owed 53`); per-(head, width) rounding rule on Nemotron/Qwen; `SC/GC` under `SS` (`owed 51`); decay-weighted cross terms on H1R (`owed 48`). |
| **Qwen counters attribution (`step 344, 355`)** | `r4432`, `r4459–r4471` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L7200)) | Pooled 200-text in-engine check: starting codes (`+1.69 [0.18, 3.12]`) and cuts (`+1.72 [0.93, 2.49]`) split the `+3.18` gap. Exact-prompt `G` still beats all four PM-KVQ rivals (`+5.5` at `.50`, `+4.5` at `.60`), with fewer recall slips before first program failure (`p176`). | Write-rule confound (`G` folds once in 9 vs. every-write rivals) — being tested now by `step 369` (`r4794–r4795`) and `owed 1`. |
| **Original-code audit & Qwen main table (`steps 353–361, 367–368`)** | `r4442–r4475`, `r4505–r4562`, `r4722–r4724`, `r4749`, `r4759`, `r4767`, `r4771` ([RESEARCH.md](file:///login2-data/leesangjun/SJ/actquant/rloop/RESEARCH.md), [room368.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/room368.txt)) | Fixed coded-KV / 128-token-rounded-state prompt bug (`gate355` PASS); solved K-mean subtraction root cause (`r4472`: BF16 `q·K` rounding / FP16 overflow on Qwen2.5, cured by FP32 scores). Re-measured main table (`N4/N8 .50/.60`): `.50` leads over PM-KVQ 5b/6b are reach-only (`-5.8` inside reach at N4 `.50`); N8 `.60` ties 5b/6b (`+3.2 / +1.5`, ahead on puzzles, `-7.1 [-14.1, -0.5]` on maths). | Rebuilding `2611.38968` with its own asymmetric state code + PW (`step 367`, parity PASS `r4759`) and PM-KVQ with layer sensitivity + IP (`step 368`, parity PASS `r4771`, affects 6/24 `.50/.60` cells and most `.70/.80` cells); physical peak memory (`owed 2, 12, 13`). |
| **Engine throughput (`steps 346, 365`)** | `r4453`, `r4710` | Bit-identical prompt cache + batched cuts: `joint300` (`G`) sped up to `23.5–25.4` steps/s (`11×` faster state cuts); `joint187` (`X`) sped up `5.7×` on state cuts (`2.9×` whole run). | `hy363` / `hy363q` profiling (`69–72%` busy) before `owed 53`; model-load overhead (`~7%`). |

#### Three-day context (12-28 → 12-31) and root cause of where progress stalled

Over 12-28 to 12-30, the project built the joint greedy queue, exhausted order/surrogate search on Qwen, and adopted fold-once-in-9 (`fill`). On 12-31, generalizing to Mamba-2 hybrids produced the stored-path score (`SP`, at the single-cut KL ceiling across three hybrids) and uncovered the recursive matrix-rounding accumulation mechanism (`step 345/360/363`).

**Root cause of the stall:** Two structural issues repeatedly absorbed GPU-hours without advancing the core contributions:
1. **Unverified baseline/engine parity:** Quiet deviations from published implementations (coded prompt KV, 128-token prompt state rounding, missing PM-KVQ IP, GGA+PW codec substituted for `2611.38968`) accumulated over days and forced a full re-measurement of the Qwen main table and both baselines in the final 6-hour window.
2. **Evaluating generality on one model at a time:** Testing per-head rounding only on H1R (where uniform SR is already at ceiling) and write-rule-confounded counters on Qwen delayed discovering whether Contribution 1 has a clean content win and whether Contribution 2 has a general cross-hybrid mechanism.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

1. **Unfaithful baseline & prompt implementations forced ~30+ GPU-h of re-measurement (`steps 353, 355, 361, 367, 368`):**
   - `win179.py` (coded prompt KV) and `chunk169.py` (prompt state rounded every 128 tokens) were left open since 12-28 02:07 ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L7190)), biasing the static baseline by `-7.5` points (`r4463–r4464`).
   - `plan.md` falsely recorded PM-KVQ as having its sensitivity + IP, and `log.md` (16:43) assumed IP had no effect at `.50/.60` until [room368.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/room368.txt) proved 6 of 24 `.50/.60` cells change widths (forcing `r4739–r4746` to be withdrawn and `8K .60` `A/H/I` re-run). `pick367.py` also checked feasibility on an empty prompt (`p179`).
   - *Why it could happen:* Baseline parity was tracked in prose instead of executable tests against the original code.
   - *One change that ends it:* Gate every baseline driver on an automated parity test (`refs/<baseline>/test.py`) against the original implementation plus actual-prompt feasibility before dispatching any table run.

2. **`step 346` grouped cuts hooked only `joint300`, not `joint187` (`X`), costing ~2.9–3.5 card-hours on `k361.sh` ([gpu_loss.json](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/gpu_loss.json), [gpu_use.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/process/review/1231-2145/gemini/gpu_use.txt)):**
   - `r50X0` spent `905/1,669 s` and `u50X0` `983/2,899 s` in one-by-one `Store.t` / `convert` (`log.md` 19:37, 20:39) until `step 365` ported grouped cuts (`r4710`, `5.7×` faster cuts). Overall 24 h gs14 utilization was `68%` across `169.3` card-hours (`20%` slow, `53.7` card-hours lost; Slurm `16.3` card-hours at `90%`).
   - *Why it could happen:* Engine optimizations were wired via per-driver hooks (`hook346.py`) instead of a shared cut module.
   - *One change that ends it:* Route all Qwen drivers through one shared batched-cut module and log phase timings on the first run of any script.

3. **`dict.setdefault` CPU storm in `grid356.py` / `grid367.py` and repeated Slurm bad-node retries:**
   - `grid356.py:39` (`HAD.setdefault(device, hadamard(...))`) rebuilt a `256×256` Hadamard matrix on 64 CPU threads at every KV call, saturating 49/64 gs14 cores, pulling `g356.sh` to `42%` GPU util (`gpu_loss.json`), and forcing `r4753–r4755` to be killed and resumed (`log.md` 21:09). *One change:* Keep `OMP_NUM_THREADS=2` in the shared launcher (`gs14d.sh`, done) and never construct tensors inside `dict.setdefault`.
   - Over 25 Slurm jobs (`r4572–r4581`, `r4624–r4633`, `r4653–r4677`, `r4694–r4718`) failed on broken 48 GB nodes (`n77–n80, n84, n89`) where CUDA cannot open the GPU. *One change:* Maintain an auto-updated `--exclude` list in the Slurm submit wrapper triggered on CUDA-init failure.

4. **Premature conclusions / unread prior record:**
   - Rejecting per-head rounding from H1R alone (`log.md` 21:15) where uniform SR had no headroom (`0.031` above floor); already corrected by `owed 53`.
   - `SC / GC` in `r4721` used `SB`'s dropped rounding instead of `SS` (`p179`, `owed 51`).
   - `QBitDelta` (`rs-12098009`) and `FisherQuant` (`2612.33476`) remain unread in full (`owed 22`) before claiming novelty for `SP`.

---

#### Material Uncertainties

- **`step 369` (`r4794–r4795`) is queued, not read:** We do not yet know whether `X` keeps a `>= +2.0`-line content lead over `N/A/H/I` on Qwen counters when every arm uses every-write rounding.
- **Qwen3.5-4B SR vs. nearest is completely unmeasured** under fold-once-in-9, and Nemotron's `step 360` missed its readability gate (`B / E8 = 0.866 < 0.9`, `r4515`) with batch-composition repeat spread (`0.870–1.208`, `p178`, `owed 46`) still unquantified.
- **Rebuilt baselines (`steps 367, 368`) are still running:** Final main-table leads at `8K .60`, `16K .60`, and `.70/.80` will change once PM-KVQ's IP and `2611.38968`'s asymmetric code finish.
- **Physical peak memory (`owed 2, 12, 13`)** is still unmeasured for `G` and all non-Qwen hybrids.
- **Budget:** `188` GPU-h remain in E-0194's 1,600 h budget (`facts27.md`); if the rounding grid fails, closing D1 acceptance (and asking the user before spending beyond 1,600 h) takes priority.

## D2 (direction)
- next: Run the stored-error build-up test now, Qwen first: whole state held at 8/6/4/3/2 bit, nearest against stochastic rounding, at every write and once in 9; then the derived rule per head and width (e' = a e + rho) against the best uniform rounding and the published decay-band mask on Nemotron and Qwen; then arm X with the chosen rounding against X on Qwen 4K and 8K at .50 and .60, read as ended %, paired length and right %. User-ordered rival rebuilds go on beside it; the 16K reruns do not go ahead of it.
- why: Build-up of the state's rounding error is the first cause this week with a large measured size, its published cure flips sign by model and width, a rule with no tuned constant is on file and unrun, and Qwen has no rounding grid. Output length is the one readout where a state code can reach answers: ended texts are 95 to 100 % right and published work ties state rounding bias to longer output.
- evidence: r4440 exact writes .994, INT8 writes 1.313; r4495 fresh -.001, stochastic .031, 56 of 1,056 heads hold 90 %; r4622 H1R stochastic better at all five widths; r4629 Nemotron 4 bit 2.24 [1.98, 2.82], 3 bit 1.23; r4721 SS/SP .534 [.482, .591], SB/SS 1.054, SC/GC .775; r4575 choice agrees between halves 61 to 78 %; log 19:59 step 364 energies; r4463 static +7.5 [1.8, 13.2] by newly ended texts; r4536 X - 5-bit form -2.0 [-8.9, 4.9]; ideas/i27/claude/answer.md; arXiv 2611.12127 abstract
- test: Step 0 on files: the rule's sign from step 364 statistics against r4622 and r4629. Step 1: Qwen held-width grid, 8 texts, with a duplicate arm. Step 2: rule / min(nearest, stochastic) on fresh texts, Nemotron 4 and 3 bit and Qwen. Step 3: X with the chosen rounding against X, 400 rows a cell.; cost: step 0 CPU minutes; step 1 about 3 to 4 GPU-h; step 2 about 4 to 6 GPU-h after hy363 is batched; step 3 about 4 GPU-h (reviewer's estimates)
- decide: if the rule is <= .90 of the best uniform rounding with the interval below 1 on Nemotron or Qwen and beats the mask, then it is the contribution 2 candidate: real queues on three models and the length readout; if Qwen shows no rounding effect at any width or fold period, then stochastic rounding is reported as a published part, the line stops, and the user is asked about the floor at .50; otherwise (length moves, right % does not) report a length effect and credit nothing to allocation.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1231-2145 (blind reviewer: claude)

#### Recommendation

**Put the "when does the stored state error build up" test on the cards now, with Qwen first, instead of leaving it second behind step 369 and about fifty main-table reruns.** Read it in answers through output length and ended texts, not through KL alone.

This is the test already on file as owed 53 (from `ideas/i27/claude/answer.md`). I would widen it in two ways:

- **Add the fold period as an arm.** Rounding at every write against once in 9 is still a hand-set choice (user 20:35: "이건 뭐에 맞춰서 하는게 맞지?"). The same error recursion should predict it, so one grid can answer both the rounding and the fold question by measurement.
- **Add a length readout on Qwen.** Run arm X with the rounding the rule picks against X as it is, and read ended %, paired length of ended texts, and right %.

**Why this is the strongest line now**

- **It is the first mechanism this week with a large measured size.** On Falcon-H1R the 8-bit matrix code makes most of the queue's KL, and it does so by build-up through the recursion. Coding the exact state fresh leaves −.001 of the KL above the floor, and stochastic rounding leaves .031 (r4495). In the real .50 queue stochastic over nearest is .534 [.482, .591], 8 of 8 texts (r4721).
- **The cure is not general, and that is the opening.** On Nemotron nearest is better at 4 bit (2.24 [1.98, 2.82]) and at 3 bit (1.23) (r4629). The papers the log names report stochastic rounding worse on Qwen-family states at some widths (log 19:13). Uniform stochastic rounding is published; a criterion for which rounding at which head and width is not in the three papers the project read.
- **A derived rule exists and has not been run.** Stored error follows e' = a·e + ρ, so stochastic rounding wins when its extra one-fold energy is smaller than the build-up factor of correlated errors. It has no tuned constant. Step 364's post hoc energies agree in direction on H1R at 8 and 4 bit and are near a tie on Nemotron (log 19:59).
- **Choosing by the stored-path price was only judged where it could not show.** On H1R, per-head choice over stochastic everywhere was 1.054 [.911, 1.165], but stochastic wins at all five widths there (r4622). The choice also agreed between halves of the texts for only 61 to 78 % of heads (r4575), so the price is a noisy chooser. Nemotron and Qwen are where a choice has room.
- **Qwen has no rounding grid at all**, and Qwen is the only model with answer tables that have room.

**Why length is the answer readout**

- In the main table an ended text is 95 to 100 % right, so the score is mostly whether a text ends before memory is full (r4534, `reach361.py`).
- "Lost in Rounding" (2611.12127), which I opened, says in its abstract that rounding the recurrent state makes hybrid models write longer, that this is mostly rounding bias, and that stochastic rounding removes it.
- The project has seen the same thing: with the exact prompt the static row gained +7.5 [1.8, 13.2], almost all from texts that newly ended (r4463, p176's split of 87 gained and 57 lost).
- So a state code that stops the model writing longer should show as more ended texts at .50 and .60. That is the one route I can see from today's KL gains to answers on Qwen.

**Cheapest decisive sequence**

| Step | What | Cost |
|---|---|---|
| 0 | Postdiction on files: compute the rule's sign per head and width from step 364's saved statistics and compare with the held-width results r4622 and r4629. | CPU, minutes |
| 1 | Qwen, whole state held at 8 / 6 / 4 / 3 / 2 bit: nearest against stochastic, at every write and once in 9, 8 texts, with one duplicate arm as noise floor (owed 46). | about 3 to 4 GPU-h |
| 2 | Nemotron and Qwen: the rule per head and width against the best uniform rounding and the published decay-band mask (owed 45), on fresh texts. | about 4 to 6 GPU-h after `hy363` is batched |
| 3 | Qwen answers: X with the chosen rounding against X, 4K and 8K at .50 and .60, 400 rows. | about 4 GPU-h |

These costs are my estimates from the budgets of steps 360, 361 and 363.

**What each outcome changes**

- **The rule beats the best uniform rounding by 10 % or more on Nemotron or Qwen, and the mask too:** it becomes the contribution 2 candidate. Take it into real queues on all three models, then step 3.
- **Qwen shows no rounding effect at any width or fold period:** the lever is specific to Mamba-2 states at high width. Report stochastic rounding as a published part and stop the line. The largest remaining loss at .50 is then the bytes of the lowest setting, which is a question for the user.
- **Step 3 moves length but not right %:** report it as a length effect and do not credit allocation.

**Against continuing as queued.** The present order is step 368 tests, 16K .50 H and A, step 369, 16K .60 X, the B rows, then the G rows (log 21:22). Owed 53 is not built and waits for "hy363 made faster first". Both outcomes of step 369 lead to the same next step (`mk369.py`, decision 21:22), so nothing is gained by waiting for it. The 16K reruns are user-ordered and should go on, but their .50 cells are already known to read as reach (owed 47), so they should not hold the cards ahead of the only open mechanism.

**Strongest alternative nobody has measured.** That is the wall at .50, where the texts that do not end carry the largest answer loss in the table. The log records them only as stopped when memory is full; i27 puts them at 32 to 40 % of texts. No score or codec moves it; only a lower floor does (below 2-bit KV, fewer state bytes at the floor, or dropping tokens), and that question to the user is unanswered in the RESEARCH.md Queue. No GPU observation is worth buying before the user answers. Ask once, with the reach split of step 361 beside it.

#### Progress

**Six hours (15:45 to 21:45)**

- **The last choice was carried out and its test read.** Step 345 found the matrix codes carry the loss, not the waiting writes: exact writes on an 8-bit matrix leave .994 of the KL. INT8 writes are worse (1.313), so that branch is closed on H1R (r4440).
- **The cause was then found in three steps.** Step 360 showed build-up through the recursion, step 364 showed correlated errors (shown on Nemotron, post hoc on H1R), and step 363 showed the size in real queues.
- **Our head order still pays on H1R at equal counts:** .775 [.700, .845] against GGA's (r4721). The same ratio under stochastic rounding everywhere is owed (51).
- **Qwen counters:** starting codes and cuts each cost about 1.7 lines of 100 (r4432). G leads all four rivals with the exact prompt at both caps (r4466, r4467), but the write rule differs; step 369 tests that now.
- **The fidelity audit the user ordered found real faults.** The prompt was read on coded KV and its state rounded 51 times on counter prompts. The PM-KVQ port had no integer program, and 2611.38968 ran without its own state code. All Qwen tables are provisional (log 16:43); gates against the originals now exist (r4454, r4455, r4759, r4771).
- **Main table with the exact prompt:** X leads at .50 mostly by reach. At N4 .60 it has no lead over the 5-bit form (−2.0 [−8.9, 4.9], r4536), and at N8 .60 it is shown only over the 4-bit form and the static split (r4723).
- **Engine:** grouped cuts are bit-identical and 2.9 times faster for the whole run on arm X (r4710), and 8.2 to 23.5 steps a second on joint300 (r4453).

**Three days.** 12-28 to 12-30 built the queue, closed the search over orders and found the fold-once rule. 12-31 took the method to other hybrids, put the score at its ceiling, and moved the work to the state code, where the first cause with a large size appeared.

**What the last direction left open**

- Whether any of this holds on Qwen.
- Whether a criterion beats uniform rounding anywhere.
- Whether a KL gain reaches answers; 2611.12127's abstract says the heads ranked highest by teacher-forced KL did not reproduce its length effect.

**Root cause of the stall.** The project has no answer readout on which its own parts can show. The .50 cells measure the bytes of the lowest setting, H1R puzzles have no loss to recover, and counters hold about 3 lines. KL gains of .53 to .78 therefore stay claims on eight given texts. Reading length and ended texts as outcomes of the state code is the cheapest repair.

#### Records missed, work bought twice, GPU time

- **Table rebuilt before its rivals were repaired (about 8 GPU-h budgeted).**
  - The 16:43 audit already named the missing integer program and the missing state code of 2611.38968. Step 361 was sent from 17:50 on the record line "no effect at .50 / .60", which `room368.txt` shows wrong in 6 of 24 cells.
  - Bought twice: the N8 .60 rows of A, H and I and the N4 .60 row of A (r4553 to r4558, r4531, r4532), the S rows (r4523, r4524, r4561, r4562), and the loss grid of step 356 (r4473 to r4475), replaced by step 367 three hours later.
  - It could happen because repairs went in one at a time and the launcher does not know an arm's open departures.
  - One change: a main-table row is queued only when every line of that arm's `refs/*/departs.md` is closed or told.
- **Step 346 told as the repair while arm X did not use it.** r4533 to r4538 ran with one-by-one state cuts (905 of 1,669 s, 983 of 2,899 s), about 2 card-hours; the researcher found it at 19:37 after the user asked again. One change: every run prints its cut path and `[t346]` shares in the result line.
- **Slurm cards that CUDA cannot open.** Roughly 90 submissions between r4563 and r4719 failed on n77 to n80, n84, n89 or on missing mounts. Few card-hours were lost, but the step 363 queues were sent at 18:52 and read at 21:15. `kjobhyb.sh` takes an exclude list only when one is passed. One change: a standing bad-node list in `kjob194.sh` and `kjobhyb2.sh`, plus a ten-second mount and CUDA preflight.
- **49 of 64 host cores on a Hadamard matrix** rebuilt at every call (`grid356.py:39`, steps 356 and 367), found when the user asked at 21:0x and repaired.
- **`gpu_use.txt`** shows 53.7 of 169.3 gs14 card-hours lost in 24 h. The largest items (`k322n.sh`, `k322r.sh`, the 317 scripts) are from before this window; in the window `k361.sh` lost 3.5 of 16.1, which is the arm X item above.
- **A verdict frozen on one model:** "stochastic everywhere kept" (21:15) was read on H1R alone and corrected by round i27 seven minutes later; nothing was spent on it.

#### Uncertainties

- I did not check which rounding the Qwen state code of arm X uses today. The records mention an earlier dither engine (E-0170) and step 210, so the Qwen grid may be partly on file.
- The rule's agreement with step 364 is post hoc, on two texts a model, in state energy rather than KL.
- The length route rests on one paper's abstract and one static row; it may not hold under a falling width.
- `room368.txt` covers the main-table classes only. If the counter texts behave like the 16K class, the .60 rivals of step 369 change with the integer program and only its .50 verdict is final. A CPU run of `room368.py` on the counter specs settles this.
- I opened the abstracts of 2611.12127 and 2611.01864 only; the other papers are as the log reports them.
- I ran no code and wrote nothing.

Sources: [Lost in Rounding, arXiv 2611.12127](https://arxiv.org/abs/2611.12127), [Quantizing Recurrent Language Models Is Easier Than You Think, arXiv 2611.01864](https://arxiv.org/abs/2611.01864)

## D3 (direction)
- next: Complete step 369 with correction-free arm O at both caps, then test Falcon head ordering at equal width counts under uniform stochastic rounding. Continue the requested baseline repairs alongside these tests.
- why: The project has evidence for a large state-storage effect and a possible allocation advantage, but its generated-content comparison still changes the write correction along with allocation. Separating them determines which contribution deserves the next investment.
- evidence: E-0194 r4440, r4495, r4622, r4629, r4721: Falcon stochastic rounding cuts gradual KL to .534 of nearest, while Nemotron four-bit KL rises to 2.24. r4459-r4471: G leads the strongest existing counter rival by 5.5 and 4.5 points with different write rules. mk369.py:7 retains a correction whose previous estimate was +2.25 [0.0, 4.5]. joint199.py already implements the correction-free control.
- test: Use the step 369 exact-prompt texts, seeds, caps and schedules for O with b and c zero at every width. Compare O and X against all four every-write rivals with paired simultaneous intervals, correct lines within common reach and recall slips before the first program failure. Check the counter-specific PM-KVQ feasibility as well. On Falcon compare the two head orders under SS rounding and identical width counts.; cost: Step 369 already budgets two runs of 0.5 GPU-hours each. Estimate another 1-2 GPU-hours for O plus a smoke test, allowing for its older driver. The Falcon control can reuse the existing prices and eight texts. The rounding mechanism check can start from saved traces.
- decide: If O retains the content lead, prioritize allocation and its transfer across architectures. If only X wins, isolate the correction and its interaction with allocation. If neither wins, prioritize state storage and the matched fold-once-in-nine comparison. Credit Falcon head ordering only if its advantage survives the winning rounding rule.

### D3: the reviewer's whole analysis (read it all before choosing)

#### Research review — 31 December, 21:45

#### Recommendation

**Finish the current Qwen counter experiment, but add the missing control that isolates allocation. Then test whether the allocation advantage survives the best available state rounding on Falcon-H1R.**

This is the shortest route to establishing the contribution the user wants. There is now substantial evidence that the way the state is stored matters, and encouraging evidence that the order of compression matters. The project still cannot say confidently how much correct generated content comes from its allocation method alone.

The immediate experiment is inexpensive. Step 369 already has two runs queued, r4794 and r4795. Add two corresponding runs of arm O, which uses exactly X's allocation schedule with the write correction disabled. The implementation already exists in `experiments/E-0194/code/joint199.py` and `mk199.py`.

Use the same exact prompt, 100 texts, seeds, memory caps and every-write rounding as the four existing progressive rivals. Report correct lines, correct lines within common reach, and new recall errors before either output first breaks the requested program.

This gives three useful outcomes.

- **O beats the strongest rival on common content.** The allocation itself has earned further investment. Test which decisions produce the gain and whether they transfer across hybrid architectures.
- **X wins and O does not.** The correction or its interaction with allocation deserves investigation. The score has yet to establish an independent advantage.
- **Neither wins while G remains ahead.** Concentrate on state storage and the frequency of rounding. The comparison giving every rival G's write rule becomes especially important, subject to the outstanding user decision.

Keep the requested reconstruction of the published baselines running alongside this experiment.

#### What changed in the last six hours

#### The previous review found a real problem and a surprisingly effective remedy

The previous reviewers agreed that the starting 8-bit state accounted for most of Falcon-H1R's measured error. The researcher chose to separate errors in the stored matrix from errors in the buffered updates, then investigate whichever component mattered.

That decision paid off.

| Test | Result | Consequence |
|---|---|---|
| Step 345, r4440 | Exact buffered updates leave 99.4% of the error. INT8 updates increase it to 131.3%. | Close the update-format branch on Falcon-H1R. |
| Step 360, r4495 | Stochastic rounding leaves 3.1% of the error above the numerical floor. Re-encoding a fresh exact state essentially removes it. | Repeated matrix rounding is the important mechanism. |
| Step 363, r4622 | Stochastic versus nearest rounding gives KL ratios of .067, .076, .348, .644 and .846 at 8, 6, 4, 3 and 2 bits. | The repair works across the tested Falcon widths. |
| Step 363, r4629 | Nemotron gives .88, 1.04, 2.24, 1.23 and 1.15 at those widths. | A universal stochastic rounding rule fails. |
| Step 363, r4721 | In the actual gradual Falcon schedule, stochastic rounding reduces KL from 25.14 to 13.41 thousandths of a nat per token. Choosing rounding per head gives 14.15. | The simple published remedy wins here. The proposed per-head selection has earned no additional credit. |

The mechanism needs more careful wording than the first interpretation of r4495. Step 364 found little correlation at the specified eight-fold lag on Falcon and failed its predefined bias test. Nemotron showed substantial correlation, yet stochastic rounding was worse at four bits. Its additional local rounding noise outweighed the benefit of removing correlation.

The promising scientific question is therefore **when the error accumulated over successive state updates outweighs the extra noise introduced by stochastic rounding**. The measurements at 19:52 and 19:59 support that distinction. They do not yet establish a general predictor.

The other notable result is that Falcon's allocation remains promising after improving the codec. With stochastic rounding on both sides, the joint schedule has .298, .266 and .215 of the corresponding fixed-state progressive rivals' KL within their respective reaches. These are large differences. The equal-width-count comparison against GGA's head order gives .775 [.700, .845], but that comparison used the mixed rounding rule which subsequently lost to uniform stochastic rounding.

Complete owed #51 under the winning rule before crediting the head score. No generated-answer advantage has yet been established from these Falcon measurements.

#### The comparison against existing methods became more trustworthy

The user's request to check the original implementations uncovered differences that changed the scientific interpretation.

- Correcting prompt processing raised the static baseline from 47.0% to 54.5% at 4K and .60, entirely through more completed answers (r4463–r4464).
- The original PM-KVQ sensitivity calculation and integer program had been omitted. `room368.txt` establishes that restoring them can change six of the 24 cells at .50 and .60, with additional changes to memory allocation between layers.
- The state quantizer of 2611.38968 is now independently checked against its original implementation. At four bits its own code with PW incurs .190 additional nats against .006 for the previously substituted GGA code with PW (r4759, r4767).

These corrections were necessary. The [PM-KVQ paper, section 3](https://arxiv.org/pdf/2505.18610) explicitly uses sensitivity to assign different widths to different blocks. Having all layers fall together removes a principal part of its allocation method.

The earlier record was available. `plan.md` already described PM-KVQ's per-layer allocation, while `refs/pmkvq/departs.md` records the inherited implementation without it. Even that departure record's assertion that .60 cannot change is contradicted by the subsequent feasibility calculation.

The underlying problem was allowing a method's intended specification to stand as evidence of what its executable actually did. **Make the reference comparison executable before generating large tables.** For each method, retain a small reference case that checks the prompt transition, the selected widths, the times of compression and the resulting stored values. Generate the comparison description from those checks. Steps 355, 367 and 368 have already supplied much of the necessary machinery.

#### The corrected answer results narrow the claim

The latest exact-prompt results for Qwen3.5-4B are informative even while the rivals are being rebuilt.

| Setting | X | Best existing progressive rival | Difference |
|---|---:|---:|---:|
| 4K, .50 | 60.8 | 50.0 | +10.8 [3.4, 18.1] |
| 4K, .60 | 72.5 | 74.5 | −2.0 [−8.9, 4.9] |
| 8K, .50 | 60.5 | 48.2 | +12.2 [5.6, 18.9] |
| 8K, .60 | 66.0 | 64.5 | +1.5 [−4.3, 7.3] |

Sources are r4534, r4536, r4749 and r4723. These are provisional comparisons by the memory ledger.

At .50, much of the advantage comes from generating farther. At 4K the advantage disappears within the strongest rival's length limit. At 8K the corresponding difference is +4.8 [−1.5, 10.8]. At .60 there is no established overall advantage over the strongest progressive rival. The 8K result also moves in opposite directions on puzzles and mathematics.

The counters offer another way to measure content. Under corrected prompt processing, G scores 47.6% against 42.1% at .50 and 50.9% against 46.4% at .60. At .50 the simultaneous interval on common lines against the five-bit rival still includes zero. At .60 all four common-line comparisons are positive. The first-error analysis also finds fewer recall slips before either output breaks (r4459–r4471, p176).

Those are useful results. G rounds once in nine writes and its rivals round every write. Step 369 addresses that difference from the project's side.

#### Why progress has been slower than it should be

Over the preceding three days, the project repeatedly found a large effect and then discovered that a different part of the system explained it.

- **28–29 December.** Early compression of slow state heads substantially changed mathematics results and damaged puzzle outputs. Recovering precision for the answer helped some settings, but a simple prompt-dependent choice matched or beat it elsewhere. The user's concern about generality was justified (`RESEARCH.md`, steps 224, 246 and 247).
- **29–30 December.** The counter tasks separated remembering information from merely completing an answer. Gradual compression clearly beat applying the final widths immediately. The whole-plan predictor exposed dependence on how long ago a cut occurred. Less frequent rounding then produced a substantial improvement in state fidelity, with much smaller gains in generated content (steps 269, 294, 295, 299 and 305).
- **31 December.** The project found a much larger storage effect on another architecture, discovered that its remedy reverses on Nemotron, and corrected important baseline discrepancies.

The weakness is now **how effects are attributed when several decisions change together**. There is no shortage of plausible ideas. The project has repeatedly expanded a promising comparison before establishing which component earned its gain.

Step 369 contains a specific example. Its frozen rule permits crediting allocation when X wins by at least 2.3 points without the correction-free control. The justification is an earlier average correction benefit of 2.25 points on mathematics and puzzles. That estimate had an interval of [0.0, 4.5], came from different tasks, and preceded the prompt repair. It supplies no upper bound on the correction's effect on counters.

The project's own `joint199.py` already supplies the intervention needed to answer this. Run it regardless of the size of X's lead. Preserve the frozen X comparison as a comparison of complete methods.

There is another inexpensive improvement. `read369.py` bases its positive decision on all requested lines. The previous day's work already showed that preserving the requested format can improve this quantity without improving recall (`log.md`, 12-30 16:57, p152 and r3926). Use the existing first-program-failure analysis from p176 alongside the main result before calling a gain an improvement in memory.

#### The strongest alternative

The most promising independent research direction is a **principled rule for choosing rounding from the persistence of state errors**.

For a fixed sequence of updates, propagate the observed local rounding errors through the actual recurrent state transitions. Measure how much the propagated errors reinforce one another and compare that with the added local variance of stochastic rounding. Predict the preferred rule on calibration texts, then test those predictions on different texts against nearest rounding, uniform stochastic rounding, the published decay-based mask and the existing stored-path price.

Start with the already recorded Falcon and Nemotron traces from step 364, particularly the four-bit cases where the preferred choice reverses. Use the actual state transition for Qwen when extending the test. A scalar decay approximation requires separate justification there.

This is stronger than simply adding another per-head price. It explains why the same remedy helps one architecture and harms another. It also offers a cheap way to reject a proposed mechanism before spending more GPU time on it. The project has already recorded the necessary warning about the unverified cross terms in owed #48.

I would put this second for the next six hours. Uniform stochastic rounding already wins the Falcon comparison, and the newly proposed selection rule has yet to establish an advantage over it. Meanwhile, the Qwen answer attribution can be resolved with two small additional runs using existing code.

The other outstanding alternative, estimating cut damage from an already compressed prefix (owed #25), remains worthwhile if the matched allocation comparison fails. Its cheapest test is still a paired exchange from the same compressed prefix at decisions where two schedules disagree. The new storage evidence makes it less urgent than establishing what the present allocation already contributes.

#### GPU use and turnaround

The latest 24-hour sample in `gpu_use.txt` records 169.3 card-hours on gs14 at 68% mean utilization and 16.3 on Slurm at 90%. Its estimated losses are 53.7 and 1.6 card-hours respectively. These are sampling estimates, not a measurement of recoverable research time. The sample misses 366 E-0194 runs.

Two causes were demonstrated and repaired.

- **Repeated individual state conversions.** Grouping conversions reduced their time from 181.6 to 15.8 seconds in r4453. The fix initially reached only one driver. The other driver subsequently spent 983 of 2,899 seconds in conversions in r4537, with a similar result in r4538. Porting the grouped implementation reduced whole-run time from 481 to 168 seconds in r4710. Put the conversion implementation and its byte-equivalence test beneath both drivers so future optimizations reach both together.
- **Repeated CPU construction of an unchanged matrix.** `grid356.py:39` evaluated the Hadamard construction on every dictionary lookup. Three loss-grid runs occupied 49 CPU cores. After caching the matrix correctly and limiting threads, total use fell from 54 to 11 of 64 cores (`log.md`, 21:09). This fault had also affected r4473–r4475. Keep the corrected implementation shared between the loss grids.

The remaining engineering priority is the recurring hybrid replay work. `k322n.sh` and `k322r.sh` account for 11.2 estimated lost card-hours together. Profile the recurring operation before expanding the Qwen and Nemotron rounding grids. Retain the user's requested bounded engineering effort.

Slurm was checked repeatedly and used for independent hybrid work. There were over 100 waiting jobs at 17:16 and roughly 180 ahead on L40S at 20:21, alongside several unusable CUDA placements. The record supports congestion and failed placements. It does not establish a large preventable delay from leaving available Slurm cards unused.

#### What would count as progress by the next review

The strongest six-hour outcome would be a defensible statement about whether the joint schedule improves generated content with the state coding rule held fixed, accompanied by the corrected published rivals and a Falcon head-order comparison under its winning rounding rule.

That would decide where the next research effort belongs. The remaining acceptance conditions still include equal measured peak memory, actual generation throughput, published long-output benchmarks and generality across hybrid architectures. The current ledger comparisons and fixed-text KL results do not establish those conditions.


## The researcher's choice
{"review": "process/review/1231-2145", "time": "2026-12-31 22:03", "chosen": "D1 D3 D2", "why": "One order serves all three: step 369 with the correction-free arm O at both caps (D3, B1), then the head order on Falcon-H1R under stochastic rounding everywhere (D1, D3; owed 51), then the rounding grid at held widths on Qwen and Nemotron (D1, D2; owed 53) with rounding at every write beside once in 9 on Qwen (D2) and exact-scale stochastic rounding (D1). D2 wanted the grid before step 369: step 369 and O are two half-hour runs already in line and settle what may be claimed, the grid first needs hy363 made faster, so nothing is held up. D2's free step 0 was done at once: the lag-1 form of the rule FAILS on step 364's records (it predicts nearest everywhere; stored energy says the opposite in 7 of 8 rows), so the grid's rule arm must replay the stored error, not use a and phi. D2's answers step (length, ended %) comes only after a rounding wins on Qwen. The user's rebuilds (367, 368) go on beside.", "test": "O and X against the four PM-KVQ rivals on 100 counter texts at .50 and .60 by read370.py: all lines, lines both wrote, recall slips before the first program failure", "blockers": {"B1": "arm O (joint199, b = c = 0) built with the fast path and in line at both caps (r4843, r4866, parity first); rule (1) of mk369.py replaced before any output by mk370.py: credit to allocation only if O passes all three readings; integer program cannot change the counter rivals (room368c.txt); owed until read"}}
