### Recommendation

**Let the already-running Qwen KV-order controls (`steps 396, 397`, `r5156–r5169`) finish, then make the Falcon-H1R-7B counters benchmark (`step 398`, `r5170–r5173`) the decisive pivot for the next six hours—extending `step 398` to include both our stored-path head score (`SP`) and published stochastic rounding (`SS`) alongside `F5` and `G2`.** Stop further Qwen3.5-4B score or state-rounding ablations.

#### Why this is the strongest direction now

1. **Every fine-grained scoring and state-codec lever has hit a structural wall on Qwen3.5-4B.**
   - Over the last six hours, clean ablations retired our state-head price (`Op - Og = -3.75 [-6.6, -0.9]` at 8K+16K `.50`, `r5085`; `-1.1 [-3.8, 1.6]` across 4K/8K/16K, `pool384.txt`; `+0.15 / +0.13` on counters, `r5112–r5113`), showed the state/KV exchange rate is one-sided (`+2.4 [-0.9, 5.5]` for `KV × 0.25`, `+4.5 [1.4, 7.6]` for `KV × 4`, `r5120`), and killed stalled-entry stochastic rounding (`1.21–43.7×` nearest KL, `r5149`), leaving **Contribution 2 empty** on Qwen (`X - Op = +0.44 [-2.31, 3.12]` in answers, `r4976`).
   - On Qwen3.5-4B at 8K `.50`, the recurrent state is only **22% of memory at the start and 10% at the end** ([facts31.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/facts31.md)), and at `.60` our method (`Og`) has **no lead over PM-KVQ@5** at any length (`+0.8, +1.0, +4.8`, all CIs include 0, `r5116, r5126, r5128`).
   - What *does* earn content on Qwen counters is **cutting KV one unit at a time only when needed** (`Oa - Od = +2.52 [1.19, 3.82]`, common lines `+3.43 [2.07, 4.82]`, fewer recall slips `-0.55 [-0.90, -0.18]`, `r5144`, [read393_50.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read393_50.txt)). Meanwhile, the KV-order gain on Qwen puzzles (`Og - Ob = +3.50 [0.7, 6.4]`, [pool391.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/pool391.txt)) is **100% ending sooner** (`+26 right / +26 ended` puzzles, `+1/304` when both end; `-3/121` on maths, [p190.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p190.md)), with zero content gain on counters (`-0.28 [-1.64, 1.13]` at `.50`, `+0.82 [-0.15, 1.82]` at `.60`, `r5132, r5153`). Per the user's rule (`12-29 15:1x`, [goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md)), ending sooner cannot be credited to allocation.

2. **Falcon-H1R-7B counters just reopened the one place where state allocation and state coding have large measured leverage.**
   - At 09:03 (`r5148` corrected, [read392b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read392b.txt)), fixing a regex mismatch (`Step 12. K:` vs `12. K:`) revealed that uncompressed Falcon-H1R-7B actually achieves **44.0% right (93.5% written)** on 20 counters (comparable to Qwen's `53.9%`), reversing its false exclusion since 12-31.
   - Unlike Qwen, Falcon-H1R-7B (44 Mamba-2 + 44 attention layers) is state-heavy and has massive measured KL signals for **all three** mechanisms: coupled queue vs PM-KVQ (`0.215–0.298`, `r4721`), stored-path head score vs GGA+PW (`0.709` nearest, `0.835 [0.772, 0.963]` under stochastic rounding, `r4925`), and stochastic vs nearest rounding (`0.534 [0.482, 0.591]`, `r4721`). Previously, H1R only had noisy puzzles with no headroom (`+0.5 [-5.0, 6.0]`, `r4985`).

3. **Why `mk398.py` as written is too narrow—and how to make it decisive cheaply:**
   - [mk398.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/mk398.py) currently queues `P4, P5, P6, P8` (`r5170–r5173`) under **nearest** rounding (`once in 9`), and plans to follow with `F5` and `G2` (GGA head order) under nearest only.
   - That leaves two decisive questions unanswered in the same pass: (a) does **our stored-path head score (`SP`)** beat GGA's (`G2`) on H1R content? and (b) does **published stochastic rounding (`SS`)** actually improve H1R content (and if so, does our queue still beat the best rival when the rival also gets `SS`)?

#### Cheapest decisive test (~4–5 GPU-h on Slurm L40S after `r5170–r5173` finish)

1. **Read `steps 396 & 397` (`r5156–r5169`)** as they finish on gs14. Do **not** launch new Qwen KV-score runs even if `Og` beats `Ow` and `Oy`; inspect saved puzzle outputs first to see if any content error (misread clue/cell) drives the extra endings.
2. **Read `step 398` room (`r5170–r5173`, `P4, P5, P6, P8` on H1R counters `.50`).**
3. **If `uncompressed (44.0%) - best(P4..P8) >= 3.0` points**, run 4 arms (~4 GPU-h) on the same 100 H1R counter texts (`eng323.py`, once-in-9):
   - `F5` (fixed `@5` state, KV one-at-a-time) vs `P5` — tests cross-hybrid transfer of one-at-a-time KV cutting;
   - `G2` (coupled queue, GGA head order, nearest) vs best rival — tests coupled state+KV lowering on content;
   - `SP` (coupled queue, stored-path head order, nearest) vs `G2` — tests whether our head score earns content on a state-heavy hybrid;
   - `SS` (`G2` with published stochastic rounding) vs `G2` — tests whether H1R's `0.534×` KL gain reaches content. (If `SS - G2 >= 2.0` lines with CI > 0, add `P_best` under `SS`, ~1 GPU-h, before crediting any allocation lead.)

#### What each outcome changes

- **If `G2` or `SP` beats `best(P4..P8)` and `F5` by `>= 1.9` lines (CI > 0, including common lines, surviving `SS` if `SS` wins):** We have a **general, cross-hybrid content win** for coupled dynamic state+KV allocation (and, if `SP > G2`, for our stored-path score). Next: measure **equal physical peak memory** and **tok/s** (`D1`/`D3`), resolve PM-KVQ's public-code vs paper pairing (`owed 43, 52`), and gate one published long-output state-tracking task so content claims do not rest on synthetic counters alone.
- **If only `F5 > P5` holds (one-at-a-time KV wins, falling state and `SP` add nothing on content) or room `< 3` points:** **Close the search for finer state/KV scoring.** Honestly frame Contribution 1 as **just-in-time single-unit gradual KV+state lowering** (reach at `.50` + one-at-a-time KV content), report Contribution 2 as closed/published-codec-sufficient, and spend the remaining budget (~150 GPU-h of 1,700 h) on **D1 acceptance** (physical peak memory, `owed 43/52` pairing audit, and a clear report to the user on the `.60` ceiling and Contribution 2 status).

#### Comparison with continuing and the strongest unmeasured alternative

- **Vs. continuing the current course:** Continuing runs `396`, `397`, and `398` (`P4..P8` → `F5`, `G2` under nearest only). Adding `SP` and `SS` (~2 GPU-h) prevents both missing a real H1R head-score win and crediting `G2` against a nearest-handicapped rival.
- **Strongest unmeasured alternative — Uncompressed W4 reference row on Qwen 4K/8K/16K main tasks:** Held on question 2 to the user since 12-28 ([facts31.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/facts31.md), [RESEARCH.md](file:///login2-data/leesangjun/SJ/actquant/rloop/RESEARCH.md)). Right now we do not know whether the ~33% misses at 8K/16K `.60` (where no arm hits full memory) are compression loss or the uncompressed W4 model's own ceiling (`room50.py` only compared `.50` against `.60`).
  - *Cheapest observation that could change this recommendation:* One uncompressed W4 run at 8K (200 items × 2 seeds, ~1.5 GPU-h), **only after the user answers question 2**. If uncompressed W4 is ~68–70%, `.60` has zero room and closes forever; if it is ~85%+, `.60` holds a large unaddressed compression loss that would immediately supersede H1R counters.

---

### Progress

#### Last six hours (03:45 → 09:45) and what the `0101-0345` choice established

The `0101-0345` choice (pool `step 383`, run crossover `385` and plain-code KL `387`) was executed cleanly and triggered a rapid chain of decisive ablations:

| Line | Runs / Files | What it established | What stays open |
|---|---|---|---|
| **State-head score (`steps 383, 385, 387, 388`)** | `r5083–r5086`, `r5101–r5104`, `r5109–r5113` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L8070-L8140)) | **Retired our head price on Qwen:** `Op - Og = -3.75 [-6.6, -0.9]` at 8K+16K `.50` (`-1.1 [-3.8, 1.6]` with 4K; `+0.15/+0.13` counters). Neither plan difference carried the gap alone (`385`). Plain-code KL ranked `Og` `1.70–2.20×` *worse* than `Op` (`387`), invalidating KL as a standalone answer proxy. | Whether `SP` earns content on state-heavy Falcon-H1R (`step 398`). |
| **Exchange rate & full `Og` table (`steps 384, 386, 389, 390`)** | `r5105–r5108`, `r5114–r5129` | Exchange rate is **one-sided** (`Og - Oq = +2.4 [-0.9, 5.5]`, `Og - Oh = +4.5 [1.4, 7.6]`; counters flat, second-half hazard `0.88 [0.80, 0.98]` vs `Oh`). `Og` beats all 4 PM-KVQ forms at `.50` across 4K/8K/16K, and beats **none** of the `@5` forms at `.60` or `.70`. | Physical peak memory; PM-KVQ public-code pairing (`owed 43, 52`); uncompressed W4 ceiling. |
| **Decomposing the `.50` win (`steps 391, 393, 395–397`)** | `r5132–r5169` ([pool391.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/pool391.txt), [read393_50.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read393_50.txt), [p190.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p190.md)) | **Content (counters `.50`):** One-unit-at-a-time KV cutting explains nearly the whole gain (`Oa - Od = +2.52 [1.19, 3.82]`, slips `-0.55 [-0.90, -0.18]`); KV order (`-0.28`) and falling state (`+0.14`) add no content. **Main tasks:** `Og - Ob = +3.50 [0.7, 6.4]` (`.50`) and `+3.50 [0.0, 7.2]` (`8K .60`), **100% via ending sooner** on puzzles. | `steps 396, 397` (`Ow` sensitivity queue, `Oy` permuted KV heads) still running. |
| **Contribution 2 (`step 394`)** | `r5149–r5152` | **Killed** stalled-entry stochastic rounding (published `2612.29580` App. E and `(1-a)/2` threshold) on Qwen (`1.21–43.7×` nearest KL). Nearest+PW stays best on Qwen. | Whether stochastic rounding moves content on H1R (`step 398`). |
| **Second hybrid (`steps 392, 398`)** | `r5147–r5148`, `r5170–r5173` ([read392b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read392b.txt)) | Nemotron failed counters (`6–10%`, out). H1R parser bug fixed: uncompressed `44.0%` right (`93.5%` written), reopening H1R for content answers (`step 398` running). | `step 398` room and method arms. |

#### Three-day context (12-29 → 01-01) and root cause of the stall

From 12-29 to 12-31, the project built the coupled queue, exhausted head-order and surrogate search on Qwen, audited and rebuilt faithful baselines (`steps 355–368`), and discovered the Mamba-2 recursive rounding mechanism (`steps 345, 360, 363`). Yet by 01-01 morning, almost every proposed component of Contribution 1 (head score, exact exchange rate) and Contribution 2 (dither, RSR, write correction, once-in-9, rounding predictor, stalled-entry SR) had been retired or failed to move answers on Qwen.

**Root cause:** The project tried to separate fine state/KV scoring and state quantization on **one model (Qwen3.5-4B) where state is only 10–22% of `.50` memory and the main tasks collapse into a binary ending/reach readout**, while the one state-heavy hybrid with large KL signals (Falcon-H1R-7B) was locked out of the content benchmark by a parser mismatch since 12-31.

---

### Records Missed, Work Bought Twice, and GPU Time Lost

1. **Line-format regex bug falsely excluded Falcon-H1R-7B from counters since 12-31 (`r5148`, [read392b.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read392b.txt)):**
   - H1R wrote `Step 12. K: 3 + 4 = 7` instead of `12. K:`, causing the parser to drop 81–87% of lines and report `9.6%` (actually `44.0%`). This delayed cross-hybrid content testing by >24 hours and kept work trapped on Qwen.
   - *Why it could happen:* Task gates checked only aggregate `% right` without asserting a minimum parsed-line fraction or inspecting raw outputs on failure.
   - *One change:* Make every gate fail-open to a raw-output dump (2 texts) whenever `parsed_lines < 0.5 * expected_lines`, before any model is excluded.

2. **Hand-written summaries drifted from `results.jsonl` (`facts376.md` in `i28`; `facts31.md` in `i31`):**
   - `facts376.md` omitted step 305's loss of once-in-9 (`r4075, r3913, r3918`); `facts31.md` wrote that uncompressed counters were `+1.5–2` lines above `Og` (true for `G` once-in-9, false for every-write `Og`, which is `8.3` lines below `53.9`).
   - *Why it could happen:* `facts*.md` is compiled manually from memory/notes instead of generated from `results.jsonl` filtered by `(arm, codec, write_rule)`.
   - *One change:* Generate the numeric summary block of `facts*.md` directly from `results.jsonl` with explicit `(codec, write_rule)` columns.

3. **GPU time lost, disk-full launch refusals, and low-priority `.70` runs ([gpu_use.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/process/review/0101-0945/gemini/gpu_use.txt), [gpu_loss.json](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/gpu_loss.json)):**
   - **Utilization improved** after `step 381` (`cut381.py`, `r5069`: state cuts `155 → 31.9 ms/event`, busy `72.5 → 82.6%`): gs14 rose to **79% mean utilization** across `174.4` card-hours (`36.4` card-hours lost, down from `53.7`), and Slurm held **93%** across `21.1` card-hours (`1.4` lost). Remaining `k371c.sh` loss (`7.0/38.2` h, `82%`) is Python step-launch overhead (`~10–15%`), not worth blocking research on.
   - **Disk-full refusals hit twice** (`02:30` gs14 `/SSD < 20 GB` rejecting `r5017–r5029`; `07:43` `/data-store1` at `38 GB` delaying `step 392`). *One change:* Auto-prune `/SSD` files whose `md5` matches `/data-store1` in the launcher whenever free space `< 30 GB`.
   - **Avoidable spec/fill waste (~12–15 GPU-h):** `r5130, r5134, r5136, r5137` (`step 391` `Oa`) crashed on the `token >= 256` table check and re-ran as `Oc`; `4K/8K .70` (`r5007–r5016, r5090–r5099`) ran with retired `Op` and paper-pairing PM-KVQ (`owed 43/52` open) on a flat cell. *One change:* Run a 1-second spec invariant check in `mk*.py` before queuing, and hold low-priority `.70/.80` fills whenever a higher-priority mechanism or cross-hybrid test is ready.

---

### Material Uncertainties

- **`steps 396 & 397` (`r5156–r5169`)** are unread; we do not yet know whether Qwen's puzzle-ending gain (`Og - Ob = +3.50`) survives new seeds, PM-KVQ sensitivity order (`Ow`), or within-K/V permutation (`Oy`).
- **`step 398` (`r5170–r5173`)** is unread; we do not yet know whether `P4–P8` lose `>= 3` points to uncompressed H1R (`44.0%`) on counters `.50`, nor whether `F5`, `G2`, `SP`, or `SS` improve content there.
- **Uncompressed W4 accuracy on Qwen 4K/8K/16K** is unmeasured (waiting on user question 2), leaving the `.60` headroom unknown.
- **PM-KVQ public-code vs paper pairing (`owed 43, 52`)** changes all 8K/16K `.60` and `.70` rival plans and remains unmeasured; **physical peak memory** (`D1`/`D3`) remains ledger-only for `Og` and all non-Qwen hybrids.
- **Budget:** E-0194 was raised to `1,700` GPU-h (`01-01 01:13`), leaving roughly ~150 GPU-h for closing D1 acceptance and cross-hybrid validation.

```review
direction: {next: "Let running Qwen KV-order controls (steps 396, 397) finish without launching new Qwen score or rounding ablations, then extend step 398 on Falcon-H1R-7B counters (.50) beyond F5 and G2 to include our stored-path head score (SP) and published stochastic rounding (SS) alongside the best rival.", why: "Fine state/KV scoring and state quantization have hit a structural ceiling on Qwen3.5-4B (state is only 10-22% of .50 memory; main-task KV-order gains are 100% ending sooner; Contribution 2 is empty after step 394), whereas fixing the counter parser bug (r5148) just reopened state-heavy Falcon-H1R-7B (44.0% uncompressed) where coupled allocation (0.215-0.298 KL), stored-path head scoring (0.709/0.835 KL), and stochastic rounding (0.534 KL) all have large measured signals.", evidence: "E-0194/log.md: r5085 (Op-Og -3.75 [-6.6,-0.9]), r5109 (KL 1.70-2.20x opposite), r5120 (rate one-sided), r5132/r5144 (read393_50.txt: Oa-Od +2.52 [1.19,3.82], Og-Ob -0.28), p190.md (+26/+26 puzzle endings, +1/304 both ended), r5149 (step 394 KILL 1.21-43.7x), r5148/read392b.txt (H1R 44.0% right, 93.5% written), r4721/r4925 (H1R SS/SP 0.534, DS/CS 0.835), mk398.py.", test: "Read r5170-r5173 (P4/P5/P6/P8 room on 100 H1R counter texts at .50). If uncompressed (44.0%) - best rival >= 3.0 points, run F5 (fixed @5, one-at-a-time KV), G2 (coupled queue, GGA order, nearest), SP (coupled queue, stored-path order, nearest), and SS (G2 with stochastic rounding) on the same 100 texts; if SS - G2 >= 2.0 (CI > 0), also run P_best under SS.", cost: "~4-5 GPU-h on Slurm L40S after r5170-r5173 finish (steps 396/397 already running on gs14).", decide: "if G2 or SP beats best rival and F5 by >= 1.9 lines (CI > 0, common lines > 0, surviving SS if SS wins) then adopt cross-hybrid coupled allocation (and SP if SP > G2), move to physical peak memory + tok/s + owed 43/52 pairing + one published long-output state-tracking task; otherwise close finer scoring and Contribution 2, frame Contribution 1 around just-in-time single-unit lowering, finish D1 physical-memory acceptance, and ask the user about the uncompressed W4 ceiling row and .50 floor."}
blockers: []
```
