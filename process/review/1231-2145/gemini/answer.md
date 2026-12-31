## Recommendation

**Let `step 369` finish (~30 min) while the user-ordered baseline rebuilds (`steps 367, 368`) complete in parallel, then immediately run the cross-hybrid per-(head, width) rounding criterion test (`owed 53`, folding in `owed 45, 46, 48`) on Qwen3.5-4B and Nemotron-3-Nano-4B—alongside the cheap `SC/GC` check under uniform stochastic rounding on Falcon-H1R (`owed 51`).**

### Why this is the strongest direction for the next six hours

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

### Cheapest decisive test (~5–6 GPU-h after `step 369` finishes)

1. **Read `step 369` (`r4794–r4795`)** to settle whether `X` beats `N/A/H/I` by `>= +2.0` lines (sim. 95% CI > 0) on Qwen counters at matched every-write rule.
2. **Profile/batch `hy363` first**, then run the **held-width rounding grid (`8/6/4/3/2` bit, fold-once-in-9, KV exact)** on **Qwen3.5-4B** and **Nemotron-3-Nano-4B** (8 calibration texts for constants, 8 unseen texts for verdict; H1R already on file in `r4622`), with six arms:
   - `A`: uniform nearest;
   - `B`: uniform SR;
   - `C_rec`: per-(head, width) choice by the error-recursion criterion `σ_SR^2 / σ_N^2 < (1 + a φ) / (1 - a φ)` (zero tuned constants, measured on set 1; also checks `owed 48` cross terms);
   - `C_sp`: per-(head, width) choice by stored-path replay price;
   - `D`: SR with exact-state row scale (tests scale-feedback `H2` on Nemotron 4b/3b);
   - `E`: published decay-band SR mask (`2611.12127`, `owed 45`) at the same SR head count as `C`; plus a batch-composition duplicate of `A` (`owed 46`) as noise floor.
3. **In parallel (~0.5 GPU-h):** Run `SC / GC` under `SS`'s uniform SR on H1R (`owed 51`).

### What each outcome changes

- **If `C_rec` or `C_sp` beats `min(A, B)` by `<= 0.90` (CI < 1) on Nemotron 4b/3b or Qwen, beats decay mask `E` (`<= 0.90`) on at least one model, and stays `<= 1.02` on H1R:** Lock it as **Contribution 2**, plug it into real gradual queues on all three hybrids at `.50`, and measure Qwen answers + hardware overhead (`G-97`, counter-hash RNG tok/s).
- **If `D / A <= 0.90` on Nemotron 4b/3b while `B / A > 1` (scale feedback causes SR's loss):** Pivot Contribution 2 to fixing the row-scale rule under SR and re-test on the same grid.
- **If neither `C` nor `D` beats `min(A, B)` and `E`:** **Close rounding-choice as a Contribution 2 lever across all three hybrids.** Immediately shift the remaining budget to locking **Contribution 1 + D1 acceptance**: finish `steps 367, 368` (and `owed 43` original-code checks), read `QBitDelta`/`FisherQuant` in full (`owed 22`), verify physical peak memory (`owed 2, 12, 13`), and—if `step 369` failed—run `owed 1` (rivals under fold-once-in-9 on counters) or—if `owed 51` `SC/GC <= 0.90`—run the coupled-prefix H1R pilot (`owed 33`).

### Comparison with continuing and the strongest unmeasured alternative

- **Vs. continuing the current course (`i27` choice, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L7477)):** This **continues and sharpens** the `i27` decision (`step 369` -> `owed 53` + `owed 51`, with `steps 367, 368` alongside). The specific addition over `i27`'s plan is including the **exact-scale SR diagnostic (`D`)** in the Nemotron/Qwen grid so that if SR loses on Nemotron due to dynamic scale inflation rather than bias-variance, we catch it in the same pass instead of misreading it as a dead end.
- **Strongest unmeasured alternative — Coupled-prefix `SP` vs. `G2` answer pilot on Falcon-H1R-7B under `SS` (`owed 33`, Codex's `i27` direction):** Contribution 1 still has no unconfounded content-accuracy win on any model, and H1R is the strongest KL win (`SP / G2 = 0.709` nearest).
  - *Cheapest observation that could change this recommendation:* `owed 51` (`SC / GC` under `SS`, ~0.5 GPU-h, already included above) plus checking the upper bound of rescuable puzzles on H1R (`B` wrong after exposure). Even if `SC / GC <= 0.90`, H1R puzzles have tight headroom (`U = 74.5` vs `P4 = 67.0`, `+7.6 [-0.7, 16.1]`, `r4377`) and building a coupled-prefix + coupled-RNG fork engine is heavier than the `5 GPU-h` rounding grid that can simultaneously rescue Contribution 2 across three models. If `step 369` fails *and* `owed 51` passes (`SC / GC <= 0.90`), this alternative moves to first place right after the rounding grid.

---

## Progress

### What changed in the last six hours (15:45 → 21:45) and what the `1231-1545` choice established

The `1231-1545` choice (`D1 D2 D3`) was executed decisively and overturned its own leading hypothesis:

| Line | Runs / Files | What it established | What stays open |
|---|---|---|---|
| **8-bit state store (`step 345, 360, 363, 364`)** | `r4440`, `r4495`, `r4515`, `r4622`, `r4629`, `r4679`, `r4721` ([facts27.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/facts27.md)) | **Refuted** FP8 waiting writes (`Qo / E8 = 0.034`, `E8w / E8 = 0.994`, INT8 `1.313`). Proved H1R's 8-bit matrix loss is recursive accumulation of correlated nearest-rounding errors: SR cuts it to `0.031` above floor and halves real-queue KL (`SS / SP = 0.534 [0.482, 0.591]`, 8/8). **Reversal:** Nemotron prefers nearest at 4b (`2.24`) and 3b (`1.23`). | Qwen3.5-4B SR vs. nearest grid (`owed 53`); per-(head, width) rounding rule on Nemotron/Qwen; `SC/GC` under `SS` (`owed 51`); decay-weighted cross terms on H1R (`owed 48`). |
| **Qwen counters attribution (`step 344, 355`)** | `r4432`, `r4459–r4471` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L7200)) | Pooled 200-text in-engine check: starting codes (`+1.69 [0.18, 3.12]`) and cuts (`+1.72 [0.93, 2.49]`) split the `+3.18` gap. Exact-prompt `G` still beats all four PM-KVQ rivals (`+5.5` at `.50`, `+4.5` at `.60`), with fewer recall slips before first program failure (`p176`). | Write-rule confound (`G` folds once in 9 vs. every-write rivals) — being tested now by `step 369` (`r4794–r4795`) and `owed 1`. |
| **Original-code audit & Qwen main table (`steps 353–361, 367–368`)** | `r4442–r4475`, `r4505–r4562`, `r4722–r4724`, `r4749`, `r4759`, `r4767`, `r4771` ([RESEARCH.md](file:///login2-data/leesangjun/SJ/actquant/rloop/RESEARCH.md), [room368.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/room368.txt)) | Fixed coded-KV / 128-token-rounded-state prompt bug (`gate355` PASS); solved K-mean subtraction root cause (`r4472`: BF16 `q·K` rounding / FP16 overflow on Qwen2.5, cured by FP32 scores). Re-measured main table (`N4/N8 .50/.60`): `.50` leads over PM-KVQ 5b/6b are reach-only (`-5.8` inside reach at N4 `.50`); N8 `.60` ties 5b/6b (`+3.2 / +1.5`, ahead on puzzles, `-7.1 [-14.1, -0.5]` on maths). | Rebuilding `2611.38968` with its own asymmetric state code + PW (`step 367`, parity PASS `r4759`) and PM-KVQ with layer sensitivity + IP (`step 368`, parity PASS `r4771`, affects 6/24 `.50/.60` cells and most `.70/.80` cells); physical peak memory (`owed 2, 12, 13`). |
| **Engine throughput (`steps 346, 365`)** | `r4453`, `r4710` | Bit-identical prompt cache + batched cuts: `joint300` (`G`) sped up to `23.5–25.4` steps/s (`11×` faster state cuts); `joint187` (`X`) sped up `5.7×` on state cuts (`2.9×` whole run). | `hy363` / `hy363q` profiling (`69–72%` busy) before `owed 53`; model-load overhead (`~7%`). |

### Three-day context (12-28 → 12-31) and root cause of where progress stalled

Over 12-28 to 12-30, the project built the joint greedy queue, exhausted order/surrogate search on Qwen, and adopted fold-once-in-9 (`fill`). On 12-31, generalizing to Mamba-2 hybrids produced the stored-path score (`SP`, at the single-cut KL ceiling across three hybrids) and uncovered the recursive matrix-rounding accumulation mechanism (`step 345/360/363`).

**Root cause of the stall:** Two structural issues repeatedly absorbed GPU-hours without advancing the core contributions:
1. **Unverified baseline/engine parity:** Quiet deviations from published implementations (coded prompt KV, 128-token prompt state rounding, missing PM-KVQ IP, GGA+PW codec substituted for `2611.38968`) accumulated over days and forced a full re-measurement of the Qwen main table and both baselines in the final 6-hour window.
2. **Evaluating generality on one model at a time:** Testing per-head rounding only on H1R (where uniform SR is already at ceiling) and write-rule-confounded counters on Qwen delayed discovering whether Contribution 1 has a clean content win and whether Contribution 2 has a general cross-hybrid mechanism.

---

## Records Missed, Work Bought Twice, and GPU Time Lost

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

## Material Uncertainties

- **`step 369` (`r4794–r4795`) is queued, not read:** We do not yet know whether `X` keeps a `>= +2.0`-line content lead over `N/A/H/I` on Qwen counters when every arm uses every-write rounding.
- **Qwen3.5-4B SR vs. nearest is completely unmeasured** under fold-once-in-9, and Nemotron's `step 360` missed its readability gate (`B / E8 = 0.866 < 0.9`, `r4515`) with batch-composition repeat spread (`0.870–1.208`, `p178`, `owed 46`) still unquantified.
- **Rebuilt baselines (`steps 367, 368`) are still running:** Final main-table leads at `8K .60`, `16K .60`, and `.70/.80` will change once PM-KVQ's IP and `2611.38968`'s asymmetric code finish.
- **Physical peak memory (`owed 2, 12, 13`)** is still unmeasured for `G` and all non-Qwen hybrids.
- **Budget:** `188` GPU-h remain in E-0194's 1,600 h budget (`facts27.md`); if the rounding grid fails, closing D1 acceptance (and asking the user before spending beyond 1,600 h) takes priority.

```review
direction: {next: "Finish queued step 369 (matched every-write counters) while user-ordered baseline rebuilds (steps 367, 368) run in parallel, then run the cross-hybrid held-width rounding criterion grid (owed 53, 45, 46, 48 + exact-scale SR diagnostic) on Qwen3.5-4B and Nemotron-3-Nano-4B alongside SC/GC under uniform SR on Falcon-H1R (owed 51).", why: "Contribution 1 is at its single-cut KL ceiling and step 369 + owed 51 cheaply resolve its open attribution questions, whereas Contribution 2 has no non-published method yet and steps 360/363/364 just exposed a large model- and width-dependent reversal (SR/nearest 0.067 on H1R 8b vs 2.24 on Nemotron 4b) driven by recursive error correlation vs per-fold variance—never yet measured on Qwen3.5-4B or tested per-(head, width) where uniform SR fails.", evidence: "E-0194/log.md: r4440 (E8w/E8 0.994, Qo/E8 0.034), r4495 (H1R sr 0.031 above floor), r4622 (H1R SR/nearest 0.067-0.846), r4629 (Nemotron 0.88 at 8b, 2.24 at 4b, 1.23 at 3b), r4679 (step 364 energy buildup vs 2.2-7.4x fold variance), r4721 (SS/SP 0.534, SB/SS 1.054), p179.md (SC/GC used SB), facts27.md (188/1600 GPU-h left), mk369.py.", test: "Profile/batch hy363, then run 8/6/4/3/2-bit held-width fold-once-in-9 KL on Qwen3.5-4B and Nemotron-3-Nano-4B (8 cal + 8 unseen texts): uniform nearest (A), uniform SR (B), error-recursion rule C_rec, stored-path rule C_sp, exact-scale SR diagnostic (D), decay-band mask 2611.12127 (E, owed 45), and batch-composition duplicate (owed 46); plus SC/GC under SS on H1R (owed 51).", cost: "~1 GPU-h for queued step 369 + ~5 GPU-h for the batched Qwen/Nemotron rounding grid + ~0.5 GPU-h for owed 51 (~6.5 GPU-h total, alongside user-ordered steps 367/368).", decide: "if C_rec or C_sp achieves <= 0.90 of min(A, B) (CI < 1) on Nemotron 4b/3b or Qwen and <= 0.90 of decay mask E on >= 1 model (with <= 1.02 on H1R) then adopt as Contribution 2 and run real queues across all 3 hybrids plus Qwen answers with measured tok/s; else if exact-scale SR (D/A <= 0.90 where B/A > 1) isolates scale feedback then derive and test the scale fix; otherwise close rounding choice for Contribution 2 and dedicate remaining budget to Contribution 1 / D1 closure (owed 2, 12, 13, 22, 43, and owed 1 or coupled H1R pilot owed 33 if step 369 fails and owed 51 <= 0.90)."}
blockers: []
```
