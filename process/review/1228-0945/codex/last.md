# Research review 1228-0345 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-28 03:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1228-0345 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Finish running N4 .60 (r2796) and N8 .60 (r2785-r2798), hold N16 .60 and .50/.70 until two parallel gates clear: (1) fuse the four state-write kernels (72% of packed-engine step time, user 03:38) with a bit-exact test, and (2) run s179w smoke + fresh-text measured damage for Q (served vs unrestricted) vs R vs L (state-last) checking C1 cheap-state pricing; then branch on N8 .60 R-vs-P (finished vs cut texts).
- why: State writes consume 77/107 ms (72%) at 100 slots on the packed KV store, so fusing them saves ~40-50 GPU-h across the remaining ~98 GPU-h Step 179 sweep; meanwhile P8 beat R on old-cap N16 (88.5 vs 86.5) and on finished texts at N8/N16, C1 state heads (199/208 of R's first cuts) are underpriced 2.9x post hoc, and Step 179 P now has the same rotated+signed KV codec with 0% cuts at N16 .60 and .70.
- evidence: E-0194/log.md 03:34 r2789 (state kernels 77/107 ms = 72%), 00:15 r2713 (P8 88.5 vs R 86.5 at N16; ended 94.7 vs 87.7), 23:48 r2670 (N8 ended P8 96.1 vs R 92.9), 02:53 r2761/verdict178.txt (Q law PASS), 03:24 (unrestricted Q test); partner/p91.md (C1 ratio 2.90 [1.19,4.93]); forecast179_served.txt (P 0% cut at N16 .60 and all .70; Q vs L 0.3-1.6 nats at .60, 5.6 nats at N4 .50).
- test: While N8 .60 finishes: (a) bit-exact unit test of fused state-write kernels; (b) s179w smoke + fresh-text measured damage of Q served, Q unrestricted, R, and L at N4 .60 and .50; (c) grade N4/N8 .60 with P-finished vs P-cut split, and if P ties or beats R on N8 .60 run L on N8 .60 before N16.; cost: ~1.5-2 GPU-h for s179w + fresh-text damage gate, 0.3 GPU-h for fused-kernel test, conditional ~1.5 GPU-h for N8 .60 arm L if P ties/beats R (saves ~40-50 GPU-h on remaining Step 179 runs).
- decide: If R beats P on N8 .60 without losing on finished texts, promote the lowest-damage fresh-text arm (Q unrestricted, Q served, or R) and launch N16 .60, then .50, then .70 on the fused packed engine; otherwise (P ties or beats R on N8 .60) run L on N8 .60: if L > R fix cheap-state pricing before N16, if L ~ R < P diagnose the KV side before N16.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Let the running N4 `.60` (`r2796`) and N8 `.60` (`r2785–r2788`, `r2794–r2798`) jobs finish, but do NOT launch N16 `.60` or the `.50`/`.70` sweeps until two cheap gates clear and N8 `.60` is diagnosed.**

In the next six hours, do three things in parallel:

1. **Fuse the state-write kernels now (0 accuracy GPU-h, user 03:38):** The packed-KV profile (`r2789`, [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md) 03:34) shows that at 100 slots, **72% of GPU time (`77` of `107 ms/step`) is spent in four unfused state-write kernels** (`_comp 29.4 ms`, `_sts 21.6 ms`, `_rsr 13.5 ms`, `_m0 12.6 ms`), vs `4.3 ms` for packed KV and `15 ms` for model matmuls. Fusing these kernels (with a bit-exact unit test against the current engine) cuts the remaining ~80–90 GPU-h Step 179 sweep by ~2–3× and directly advances D3 (`>= 6,000 tok/s`).
2. **Run the Step 178 unified-queue (`Q`) gate before N16 `.60` (~1.5–2 GPU-h):** Run `s179w` smoke and the fresh-text measured-damage check comparing **four** paths at N4 `.60` and N4 `.50`: (a) served `Q`, (b) unrestricted `Q` (no hand-set law limits, user 03:23), (c) `R` (`8→A2` in one jump), and (d) **`L` (state-last)**. Specifically check whether the first ~200 cheap state heads (`C1`), which [p91.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p91.md) found underpriced by **2.90× `[1.19, 4.93]`** on `f164f`, actually hurt more than forecasted when lowered early.
3. **Gate N16 `.60` (and `.50`/`.70`) on the N8 `.60` `R` vs `P` decomposition (~1.5h from now):**
   - Decompose N4 `.60` and N8 `.60` grades into accuracy on texts `P` finishes, texts cut by `P`'s memory limit, and one-sided finishes ([p91.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p91.md)).
   - **If `R` beats `P` on N8 `.60` without losing on finished texts:** promote the best fresh-text path (`Q` unrestricted, `Q` served, or `R`) and launch **N16 `.60`, then `.50` (highest joint headroom), then `.70`** on the fused packed engine.
   - **If `P` ties or beats `R` on N8 `.60` (especially on finished texts, repeating old-cap N16 `88.5 vs 86.5`):** **hold N16 `.60`** and immediately run **`L` (state-last, same per-head KV, ~1.5 GPU-h)** on N8 `.60`. If `L > R`, early state lowering is underpriced and must be corrected before N16; if `L ≈ R < P`, the deficit is on the KV side (per-head KV order/requantization vs PM-KVQ).

#### Why this matters now (and vs. alternatives)

- **The unsolved `P8 > R` warning threatens the entire `.60` and `.70` table:** On the old caps, `P8` (PM-KVQ on fixed 8-bit state) beat `R` at N16 (`88.5` vs `86.5`, `r2713`) and led `R` on finished texts at both N8 (`96.1%` vs `92.9%`, `r2670`) and N16 (`94.7%` vs `87.7%`, `r2713`), *even though `P8` had a weaker 2-bit KV codec and 26/45 memory cuts*. Under Step 179 ([forecast179_served.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/forecast179_served.txt)), `P` now gets the **same rotated+signed KV codec** AND has **0.0% texts cut at N16 `.60` and all `.70` cells** (and only 3.5% cut at N8 `.60`). Meanwhile, `R` still lowers state heads starting halfway through the sequence (`6,190` on N8 `.60`, `13,528` on N16 `.60`) for only `0.25–0.65` nats of forecasted saving over `L` (state-last) — even though `C1` state heads may be underpriced by ~2.9×. Running N16 `.60` and `.70` with `R` before checking N8 `.60` risks spending ~60 GPU-h to rediscover that `R` lowers state too early.
- **vs. Continuing the current course:** Continuing would run `R` (the older `8→A2` one-jump arm with hand-set `A2` widths, not `Q`) at N16 `.60` on slow unfused state kernels before `Q` is gated and before the `P > R` mechanism is resolved. Holding N16 `.60` for ~1.5–2h while fusing state kernels and running `Q`'s fresh-text check avoids buying N16 twice.
- **vs. Strongest unmeasured alternative — Long-prompt early-binding regime (4K–8K prompts):** On the current short-prompt benchmarks (28–166 prompt tokens), [forecast179_served.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/forecast179_served.txt) shows `Q` vs `L` (state-last) differs by only `0.31–1.62` nats at `.60` and `0.06–0.55` nats at `.70` (only N4 `.50` reaches `5.59` nats whole-range). On a long prompt (4K–8K tokens), KV is already large at token 0, so interleaving state heads with prompt KV is a live trade-off from step 0 rather than only in the last 1–2K tokens. **Cheapest observation:** **0 GPU-h** rerun of [sched179.py](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/sched179.py) with `p ∈ {4096, 8192}` to see whether `Q` beats `L` by `> 10` nats; only if it does, buy a `~1 GPU-h` token-0 fork (prompt KV `4→3` vs cheap state heads) after Step 179 `.60` settles `Q`/`R` vs `P`.

---

#### Progress

#### Last six hours (12-27 21:45 → 12-28 03:45)
The `1227-2145` chosen direction (`D1 D2 D3`) was executed decisively and then folded into a major experimental cleanup (Steps 178 and 179):

- **What the last direction's tests established:**
  - *Exact-window gate (`Step 175`, `r2684`, 00:07):* **Settled.** Replacing the 256-token BF16 window with 4-bit recent KV costs `12.0 [11.0, 13.1]` nats/text over 8,192 tokens (`128` exact costs `4.6 [4.0, 5.2]`). The exact recent window is not waste.
  - *Score-chosen final state widths (`Step 177`, `r2532`, `r2715`, 00:32):* **Stopped** by its frozen law gate after one refit (`b .048`, `c .033` vs `.03` limit; 14.3% bytes off > .1), leaving width selection by score untested, not refuted. However, `floor178.txt` showed the error sat in ~10 outlier heads, which directly motivated Step 178's cell-wise served menu.
  - *Reinforcement vs squared-effect (`Step 169`, `r2392`; `Step 176`, `same176.txt`):* Reinforcement predicts damage (`X/Y = 1.55 [1.42, 1.70]`, 16/16 fresh texts), **but** changes only 2.2% of freed state bytes (`r = .99`, 0.9–1.8% damage). So `R` is really one per-head squared-effect ranking.
  - *Per-head KV (`f164h`, `r2711`, 00:18):* **Validated** — 64/64 withheld contrasts ordered right.
  - *Old-cap main run & baselines (`r2394–r2398`, `r2522`, `r2670`, `r2713`, `r2675–r2676`, `r2716`, `r2410`, `r2412`, `r2696`, `r2679`):* `R` beat hand order `H` (`98.2` vs `95.5`, `+2.8 [1.0, 4.8]`) and matched KV-only `O` (`93.0`, `+5.2 [2.8, 8.0]`) at N4, tied state-last `L` (`97.2`, `+1.0 [-0.8, 3.0]`), beat `P8` at N4 (`79.5`) and N8 (`85.2`) via reach, **but failed to beat `P8` at N16 (`86.5` vs `88.5`, `-2.0 [-5.5, 1.2]`)**. `cSG` (`11.8 / 4.0 / 0.5`) and `U8` (`0.0` at N4) collapsed.
  - *Unified stepwise queue (`Step 178`, `r2761–r2764`, [verdict178.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/verdict178.txt)):* **Law check PASSED** at 6, 4, 3, 2 bits on served cells (`495 / 536 / 290 / 50` cells; `|d b| <= .020`, `|d c| <= .008`). Forecast ([forecast179_served.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/forecast179_served.txt)) beats `R` by 19% at N4 `.60` (`0.83` vs `1.03` nats) and removes hand-set `A2` widths.
  - *Clean protocol & packed KV engine (`Step 179`, `r2744–r2798`):* Unified KV codec (Hadamard + KIVI min/max + `KVSIGN=1`, signs check `r2756`: `+5.0 [-2.5, 12.5]`), KIVI 128-token window, ratio caps `{.60, .50, .70}`, new KV prices (`r2766–r2772`), and a bit-exact packed KV store (`r2783–r2792`, 4.4 vs 21.9 GiB at 50 rows, 3× faster attention). N4 `.60` is nearly complete; N8 `.60` is running.

- **What was left open:** (1) Why `P8` beat `R` on finished texts at N8 and N16 (`L` at N8/N16 was stopped before finishing); (2) whether `Q` (served or unrestricted) actually beats `R` in measured damage on fresh texts; (3) whether `R`/`Q` beats `P` at equal KV codec under Step 179; (4) measured packed peak memory, fresh locked verdict set (Step 179 uses N8 dev items where `KVSIGN` was chosen, [p92.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p92.md)), and Qwen3.5-9B transfer.

#### Three-day arc and root cause where it stalled
- **12-25 → 12-26:** Isolated forgetting-law cause of `HX1017` (`r1095`), then decoupled bit-width from forgetting (`Step 142`), unlocking `+4.8` to `+14.5` joint wins.
- **12-27:** Built per-head KV + state pricing on one nat unit and validated per-head KV and the exact window.
- **12-28 00:00 → 03:45:** Fixed the two biggest experimental confounds (256-token window and mixed 2-bit KV codecs), built a packed KV store, and formulated a true stepwise unified queue (`Q`).
- **Root cause holding back a decisive win:** **Two unclosed loops — an unverified state-vs-KV exchange boundary on cheap state heads (`C1` 2.9× underpriced in [p91.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p91.md), coinciding with `P8 > R` on finished texts) and a 72% state-write kernel bottleneck (`r2789`) — sit directly in front of a 98 GPU-h sweep.** Closing both before N16 `.60` turns the next 6 hours from a slow rerun of `R` into a decisive test of `Q` at 2–3× higher throughput.

---

#### Records Missed, Work Bought Twice, and GPU Time Lost

1. **Mixed 2-bit KV codecs and inherited 256-token window (~25–30 GPU-h of old-cap runs superseded):**
   - Between 21:45 and 02:04, old-cap `R` (N8/N16), `P8` (N4/N8/N16), `cSG` (N4/N8/N16), `U8` (N4/N8/N16, `r2680–r2681`, `r2688–r2689`, `r2729`), and `H/O/L` ran with `KVarN + signs` in `R`/`cSG`, plain `min/max` in `P8`, and unrotated `min/max` in `U8`, plus a 128–255 exact window inherited from `engine98j.py` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md) 00:56, 01:45). All became history-only once Step 179 unified the codec and window.
   - *Why it could happen:* Codec choices and window formulas lived inside separate per-arm driver files (`joint164`, `joint140h`, `joint166u`) rather than one shared contract.
   - *One change that ends it:* Require every compared arm to load one shared `codec_contract` config (KV codec, rotation, signs, window, state codec) asserted identical at launch, with intentional published-baseline deviations (e.g. `G`/`U` nearest rounding) explicitly declared in the header.

2. **Pre-smoke launches, withdrawn-job Slurm twins, and `U` feasibility slip (~3–4 GPU-h + queue churn):**
   - `P8` mains (`r2426–r2458`) launched before smoke `r2425` and failed on `LS == PB` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md) 21:51); `twin194.py` submitted 111 Slurm twins of already-withdrawn jobs (`r2543–r2683`, 23:05–23:09) because their logs still said `QUEUED`; `sched179.py` used `q - 1` instead of `q` blocks for `U` at N4 `.60` (`r2776`, `r2780`, ~1.6 GPU-h), requiring extra arm `V` (`r2781–r2782`, ~1.6 GPU-h, [p93.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p93.md)); minor startup failures (`r2732–r2735`, `r2748–r2755`, `r2765`).
   - *Why it could happen:* Launchers did not enforce `smoke == PASS`, live `jobs.jsonl` status filtering, or `min(fit) == T` assertions for feasible static baselines.
   - *One change that ends it:* Add those three assertions to the single launcher wrapper before any multi-job dispatch.

---

#### Material Uncertainties

- **Pending N4 `.60` and N8 `.60` grades:** Neither cell is graded yet (`r2796` and `r2785–r2798` still running at 03:43). If `R` decisively beats `P` on N8 `.60` (including on finished texts), the `P8 > R` worry was an artifact of the old cap/codec and N16 `.60` can proceed as soon as `Q` and the fused state kernel pass.
- **Unrestricted `Q` law drift:** Allowing all cells without hand-set law limits sends 46–92 steps at `.50` into heads with `|a|` off by `> .01` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md) 03:24); only the fresh-text measured-damage test will show whether that helps or hurts.
- **Development vs. verdict set:** Step 179 runs on N4/N8/N16 development items (and `KVSIGN` was selected on N8 dev, [p92.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p92.md)), so a fresh locked evaluation set and Qwen3.5-9B transfer remain owed for the charter verdict.
- **Scope read:** `PROMPT.md`, `root.txt`, `event.md`, `last.md`, `CHARTER.md`, `RESEARCH.md`, `process/goal_sources.md`, `prompts/gap.md`, `decisions.jsonl` (lines 1–100), `experiments/E-0194/plan.md` (lines 1–250, 1480–1581), `experiments/E-0194/log.md` (lines 3920–4362), `experiments/E-0194/partner/p90.md`, `p91.md`, `p92.md`, `p93.md`, `experiments/E-0194/forecast179_served.txt`, `verdict178.txt`, `code/sched179.py`. Ran no project code, wrote nothing, opened no other review folder.

## D2 (direction)
- next: Finish and validate the fused state-write kernel, continue the requested ratio runs, and use the faster engine for a fresh common-horizon test of the joint width queue.
- why: The strongest fixed-state rival already reaches the full N16 target at .60. The unresolved contribution is whether the score chooses safe state widths that improve quality independently of extra reach.
- evidence: E-0194/log.md r2713 R minus P8 -2.0 [-5.5, 1.2] at old N16, r2715 width-law failure, r2761 calibrated-cell pass, r2789 state kernels 77 of 107 ms; forecast179_served.txt N4 .60 R 1.03 versus Q .83, N4 .50 free floor 4424 versus constrained 4296 tokens; process/consults/c139/answer.md
- test: Verify kern180 against kern158 through real transitions at 100 and 200 rows. On fresh identical N4 texts compare R, calibrated Q and unrestricted Q at .60, then compare floor and eligibility choices through the same horizon at .50. Read the requested .60 N16 R versus fixed-state PM-KVQ separately for equal reach and measure complete packed peaks.; cost: Estimate 1 to 3 GPU-hours for kernel equivalence and timing plus 2 to 5 GPU-hours for the paired replay, subject to measured throughput. N16 is already in the requested campaign. No additional baseline accuracy arm.
- decide: Advance Q if measured common-horizon damage falls at least 10 percent against R and transition behavior holds. Remove the eligibility limits only if the paired uncertainty excludes material harm. If the gain fails, keep R and reprice the disputed transitions at final constants. If equal-reach N16 also fails, concentrate state lowering where it buys otherwise unavailable tokens. Preserve the frozen pooled accuracy verdict and require measured peak agreement for acceptance.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish the faster state-write kernel, then use the time it saves to establish whether the score can choose how far to lower the state.** Continue the requested three-ratio comparison in parallel. The most informative research result available in the next six hours is whether the new joint queue improves measured damage at the same memory and token reach, particularly where a fixed 8-bit state already lasts to the end.

The project now has a promising answer to *how* to schedule compression. Its weakest link is whether the score correctly values the state widths it chooses. The current accuracy campaign alone cannot settle that.

#### What changed in six hours

The strongest rival changed, and with it the interpretation of the previous results.

| Old-cap result | N4 | N8 | N16 |
|---|---:|---:|---:|
| R, our head-wise schedule | 98.2 | 91.5 | 86.5 |
| PM-KVQ with fixed 8-bit state | 79.5 | 85.2 | 88.5 |
| Paired advantage of R | +18.8 | +6.2 | −2.0 |

At N8, 45 of the rival's 400 generations ran out of memory. R answered 80% of those correctly. Among the 355 the rival finished, its accuracy was 96.1%, against R's 92.9%. At N16 only 26 generations ran out of memory and the rival finished ahead overall, with a paired difference for R of −2.0 [−5.5, 1.2]. The finished subset is selected by the rival's behavior, so these are descriptive comparisons. They nevertheless identify a serious competing explanation for the apparent benefit of joint allocation.

These results also used different KV codecs. They establish that the fixed-state rival deserves priority and that extra reach matters. They cannot establish the superiority of either allocation rule under a common codec. (`experiments/E-0194/log.md`, r2670 at 23:48, r2395 at 00:07, r2713 at 00:15; `plan.md`, step 179 amendment at 01:45.)

The new experiment is a substantial improvement. The user settled the ratio caps, 128-token residual window, common rotated KIVI, and subsequently the packed engine and larger batches. The newest instructions also ask for testing without the hand-set eligibility limits and speeding up state writes. These supersede the older instructions to retain the 256-token window and defer remeasurement. (`process/goal_sources.md`, 12-28 01:15–03:38.)

At the latest recorded update, 03:43, N4 at .60 had generated all four original arms, with the additional full-length static arm awaiting completion of its end check. N8 was running on the packed engine. I found no completed common-code accuracy verdict. The old table should remain historical.

#### What the previous review's choice established

Both selected questions produced useful information.

* **Exact recent KV matters.** Removing the old exact window cost 12.0 [11.0, 13.1] nats per text. Keeping 128 exact and coding the other 128 at 4 bits cost 4.6 [4.0, 5.2]. This justified abandoning the proposed zero-window comparison. The new KIVI window changes the storage and conversion behavior, so those numbers do not predict its accuracy. (`E-0194/log.md`, r2684, step 175.)
* **The score's proposed terminal widths could not be tested under the intended forgetting behavior.** After the permitted refit, mean absolute errors in the two new-write coefficients were .048 and .033 against .03 limits. Stopping avoided an uninterpretable accuracy comparison. It left the width hypothesis open. (`log.md`, r2532 and r2715, step 177.)
* **The order has some value, with a narrow attribution.** At N4, R beat the matched hand order by 2.8 [1.0, 4.8] points and matched KV-only by 5.2 [2.8, 8.0]. Its advantage over state-last was 1.0 [−0.8, 3.0]. Squared effects alone produced almost the same ordering. The evidence supports avoiding a costly staging decision, while the stronger claim about the score remains open. (`log.md`, r2675, r2676, r2716; `same176.txt`.)

The project was right to move from choosing one terminal plan to step 178's queue of individual width changes. A badly calibrated head can now lose one option without rejecting an entire plan.

#### Why this is the important problem now

The preceding three days explain why width selection deserves the next discriminating test.

On December 25, substituting the mean state-update behavior reproduced 20.9 points of a 22.1-point deployed-plan difference on fresh items. On December 26, dynamic KV beat static allocation by 6.5 points, but adding the then-current state schedule lost 1.1 points. On December 27, delaying the state transition earned 4.0 [1.0, 7.0] points at N8, and the improved joint schedule beat matched KV-only by 10.5 [3.0, 18.0] on fresh F16 puzzles. The latter evidence covered 100 puzzles with two seeds, with fresh mathematics still outstanding. (`E-0194/log.md`, r1095, r1192, r1944, r2138 and its 18:35 correction.)

Together these results make a coherent case. The time spent in a low-width state changes what old information survives, and delaying that transition can help. The unresolved question is whether the model can identify **which heads are safe to lower, for how long, in exchange for which KV bytes**.

The new queue makes a specific prediction about that question.

| Cap .60 | R forecast | Queue forecast | Queue reduction | Fixed 8-bit PM-KVQ reach |
|---|---:|---:|---:|---:|
| N4 | 1.03 | .83 | 19% | 4,040 / 5,120 |
| N8 | 1.92 | 1.76 | 8% | 12,085 / 12,288 |
| N16 | 1.87 | 1.81 | 3% | 24,576 / 24,576 |

These are forecast nats per text over the common range, from `E-0194/forecast179_served.txt`. N4 gives the largest predicted improvement to test cheaply. **N16 at .60 is the essential accuracy comparison**, because the rival already reaches the full target. A positive result there would answer a question that the old N4 win could not.

The principal cause of slow learning is that calibration, scheduling and accuracy have repeatedly been evaluated under different conditions. The resulting scores sometimes predict a large distinction while the available accuracy comparison has almost no room to expose it. Step 159 forecast 79% greater damage for state-last and found only +0.2 [−2.8, 3.2] points for the searched order against gradual state-last at N8. The new cap design materially improves this situation.

#### The cheapest decisive method test

Use the already planned fresh fixed-text replay, with two changes to its interpretation.

1. **At N4 .60, compare R, the calibrated queue and the unrestricted queue on identical prefixes and identical evaluation horizons.** Record cumulative output KL against the same reference, plus actual state transitions and their fitted update errors. Use one common numerical floor. Preserve the already chosen 10% improvement criterion for the queue, now applied to measured damage. The existing forecast leaves only about .10 nats per text of margin beyond that criterion.
2. **At N4 .50, compare the unrestricted and calibrated queues through the same token, then assess the additional reach separately.** The free-floor queue holds 4,424 tokens against the floor-constrained queue's 4,296. The forecasts over their respective full ranges are 5.26 and 4.72 nats. Comparing those totals directly penalizes the longer-running policy for generating another 128 tokens. Through the shorter common horizon, determine whether it lowered state too aggressively. Beyond that horizon, count the additional completed correct answers in the requested accuracy experiment.

The second distinction matters even if the queue wins at .60. At .60 the queue never reaches the old 7 MB floor, making that experiment incapable of establishing the value of removing it. Partner p93 identified this and the researcher adopted it at 03:00. The .50 experiment is where the floor becomes a genuine method decision.

For the unrestricted queue, an interval containing zero does not establish that removing the limits is harmless. Agree with Codex on the largest acceptable increase in damage before reading the replay. A useful bound is the amount that would erase the queue's required improvement over R. If the uncertainty exceeds that margin, retain the calibrated path provisionally.

The 03:24 decision to test the unrestricted queue was particularly valuable. At N4 .50, it enters 554 previously excluded cells in 2,531 state transitions. Some excluded 2-bit heads lose approximately 4.6% of old content per write against a target around .1%. Yet the aggregate forecast changes only from .76 to .74. This discrepancy makes the test more informative than another schedule comparison. (`log.md`, 03:22–03:24; `process/consults/c139/answer.md`.)

If the unrestricted path fails, replay the heavily used disputed transitions at the final fitted constants and compare the estimated and measured effects after 256 and 2,048 tokens. The old prices already include mean error under older constants. Adding another residual penalty to them would double-count part of the error. The c139 analysis establishes this from `price103.py`, `price102.py` and `price164h.py`. Reprice only the transitions capable of reversing the decision first.

#### How to get the answer sooner

The user's latest request to resolve the kernel bottleneck is well supported.

The packed KV unit test reduced the storage example from 21.9 to 4.4 GiB and eight-layer attention from 32.5 to 10.9 ms at 50 rows. The full-model profile then showed that state kernels consumed 77 of 107 ms of GPU work at 100 rows. KV reading and the recent window together took approximately 4.3 ms. (`log.md`, r2783, r2784, r2789.)

The new `code/kern180.py` already targets the right cause. It combines four launches into two per width class and replaces two full FP32 intermediate matrices with small saved vectors. Finish this first. Compare it with `kern158.py` on the same replay, using actual width transitions, identical state codes and scales, correction decisions, queue contents, and end-to-end tokens per second at 100 and 200 rows. Include a later segment after substantial state lowering. The existing profile at token 1,540 precedes R's forecast first N8 state transition at 6,190.

Halving the measured state work would reduce the profiled 107 ms of device work to roughly 69 ms, an illustrative 1.56× device speedup before other overheads. That is enough to justify a short engineering test. The 200-slot result r2793 was still pending in the record I read. Larger batches alone have a weaker case until that result is available.

Keep producing the established .60 comparisons while validating the kernel. Use the faster implementation for subsequent matched cells once equivalence is established. Send ready independent replay or complete comparison cells to compatible Slurm pools. At 03:46 `process/status.txt` showed all eight gs14 cards occupied and no shared-pool jobs. Earlier L40S and RTX PRO 6000 submissions started promptly at 23:36. I cannot establish that compatible cards were actually available at 03:46, so I would charge no specific idle hours.

One engineering issue affects the research claim directly. `code/pkv179k.py:203` reports allocated rings at twice the ledger allowance, and `code/state159b.py:2,41–47` allocates separate stores for intermediate widths. `code/state179.py` extends that arrangement to the width queue. Packed KV correctness therefore does not establish equal physical peak memory. Record the peak of the complete live allocation, including concurrent state stores, rings and conversion scratch, under matched batches for every compared arm. Reuse storage across mutually exclusive widths if that is what prevents the claimed cap from being realized. The existing development accuracy runs remain useful as ledger comparisons.

#### What could have been learned sooner

Two recurring causes account for the consequential repeated work.

**The experimental configuration was distributed across drivers, plans and descriptions.** The earlier PM-KVQ misunderstanding had already prompted a recommendation to make baseline specifications explicit. The same underlying issue resurfaced in the 256-token residual window, different 2-bit codes and signs omitted from the first packed smoke tests. The signs gap was repaired by 03:43. The old static-joint N8 checks failed after 2.28 GPU-hours combined, and its replacement r2729 consumed another 1.46 hours before cancellation. The superseded N16 runs r2688–r2689 consumed 4.50 hours. These were legitimate requested experiments under the requirements then known. The avoidable portion cannot be separated reliably. (`E-0194/jobs.jsonl`; `log.md`, 00:36–02:04 and 03:30–03:43.)

The lasting fix is a single machine-readable comparison specification that supplies the reference test, loss calibration, schedule builder, launch command and result label. Include residual behavior for each of K and V, signs, conversion, correction, state widths, prompt charging and physical allocation. Run the exact specification on a short transition replay before an accuracy dispatch. The project's December 17 memory entry about PW missing from cost calibration already documents this class of failure.

**The score was evaluated before establishing that its predicted choice mattered under the deployed behavior.** Step 177's failed law gate correctly prevented another expensive ambiguous result. Step 178 improves the situation, although its successful coefficient check reused texts previously examined in steps 153 and 177. The fresh transition replay is therefore the highest-value remaining check. Make the schedule builder emit the competing choices, their common-horizon forecast differences, and the transitions responsible for those differences before authorizing a method comparison.

#### Strongest alternative

A simpler policy could preserve the expensive state until KV has absorbed the available compression and then lower state only as required. The old matched state-last result and the new N16 reach calculation make this a credible rival explanation. The current user instruction excludes extra reference accuracy arms, so there is no justification for launching another campaign against it now.

Its cheapest informative observation is already available in the requested .60 N16 cell. If R cannot beat fixed-state PM-KVQ where both reach the target, and the fresh replay shows little advantage for the new queue, prioritize understanding why the predicted KV damage advantage fails to translate into natural completion. The next method should then concentrate state compression near the point where it buys otherwise unavailable tokens. If the queue reduces measured damage and the common-code comparison wins where reach is equal, advance the queue and test it on locked fresh mathematics and puzzles.

The work of the last six hours has made that choice possible. The remaining uncertainty is substantial enough that I would keep the existing R result and the prospective queue result separate, preserve the frozen pooled .60 reading, and reserve the equal-peak claim until the physical measurements agree.

## D3 (direction)
- next: Keep step 179 running; add arm L (state last, same menu) at N8 .60 on the packed engine paired with R, read R - P on co-ended texts, and run r = .50 before r = .70
- why: The forecast separates our arms by under 1 nat at .60 and .70, and R lowers the state where an 8-bit state fits to the end, while measured evidence (P8 over R on ended texts, cheap heads under-priced 2.9x, A2 mis-ranked) says the state price is too low; as launched the step shows reach, not the order
- evidence: forecast179_served.txt (N8 .60: R 1.92, Q 1.76, L 2.57, P 10.09; N16 .60 state 5.75 bit in R vs 8.00 in L); log 00:15 r2713 P8 88.5 vs R 86.5, ended texts 94.7 vs 87.7; log 23:48 r2670 96.1 vs 92.9; log 00:32 r2716 R - L +1.0 [-0.8, 3.0]; log 00:56 cheap178 x2.90 [1.19, 4.93]; plan.md step 179 reading: order credited only against state last
- test: L against R at N8 .60, 200 items x 2 seeds, paired with r2785 and r2786; plus R - P on texts both ended, no new run; cost: about 3 GPU-h; the split reading is free
- decide: if L is level with or above R, or P leads R on co-ended texts, then lower the state only when KV is at its floor, skip our variants at .70 and spend on .50 reach; otherwise (R - L >= 3 with the interval above 0) credit the joint order and run the queue against R at .50

### D3: the reviewer's whole analysis (read it all before choosing)

#### Research review 1228-0345

#### Recommendation

**Keep step 179 running, but add the state-last arm (L) to the cells where every arm reaches the end, and run r = .50 before r = .70.** As launched (R, P, G, U/V), step 179 can show that ours reaches further than the baselines. It cannot show that lowering the state jointly is better than lowering it only when forced, which is the user's "how".

**Why this is the question now.** The project's own forecast (`forecast179_served.txt`) says our arms barely differ, while the measured evidence says early state lowering may cost points.

| Cell | R (nats a text) | Queue | State last | PM-KVQ, 8-bit state | Texts cut, P / R |
|---|---|---|---|---|---|
| N4 .60 | 1.03 | 0.83 | 2.45 | 7.62 | 20.6 % / 0 |
| N8 .60 | 1.92 | 1.76 | 2.57 | 10.09 | 3.5 % / 0 |
| N16 .60 | 1.87 | 1.81 | 2.12 | 10.24 | 0 / 0 |
| N16 .70 | 0.39 | 0.38 | 0.44 | 2.98 | 0 / 0 |
| N4 .50 | 1.01 | 0.76 | 3.36 | 9.82 | 64.6 % / 15.8 % |

- **The forecast gaps are too small to see.** The record converts roughly 4 to 12 nats to one point (plan.md Open decisions; last review D2). The queue's "19 % less than R" at N4 is 0.2 nats.
- **R lowers the state where it need not.** At N16 .60 and at every .70 cell an 8-bit state fits to the end, yet R ends at 5.2 to 6.3 mean state bits for a forecast gain of 0.05 to 0.65 nats over state last.
- **The measured downside is large.** At the old caps, on texts P8 ended, P8 scored 94.7 against R 87.7 at N16 and 96.1 against 92.9 at N8 (log 00:15, 23:48; a selected set, so descriptive). P8 beat R overall at N16, 88.5 against 86.5. Partner p91 found the cheap heads' price low by 2.90 times [1.19, 4.93] (log 00:56).
- **The price has mis-ranked accuracy before.** A2 beats the squared-cost widths although the price calls it 1.8 times worse (plan.md Open decisions).

**The test.** Run arm L (spec written, not launched, log 03:11) at N8 .60 on the packed engine, paired with R (r2785, r2786). That is about 3 GPU-h. With no new run, also read R minus P at N8 .60 on texts both ended.

- **If L is level with or above R, or P leads R on co-ended texts:** the state price is too low for free generation. The method becomes per-head damage a byte inside each memory, with the state lowered only when KV is at its floor. Skip our-method variants at .70 and do not spend on the queue's accuracy at .60.
- **If R leads L by 3 or more with the interval above 0:** joint order is credited for the first time against the right rival. Then run the queue against R at .50, the only ratio where the forecast gives it room.

**Against continuing unchanged.** That yields a clean baseline table, which is needed. But the pooled .60 verdict will be carried by N4 reach (P cut on 20.6 % of texts), and the frozen reading already says order is "credited only against state last" (plan.md step 179), an arm not in the run. The .70 cells cost a third of about 98 GPU-h for a forecast tie.

**Strongest unmeasured alternative: dropping tokens when memory is full.** At .50 every arm stops when full and the text counts as wrong (ours 3.7 to 15.8 % of texts). Below 2 bits or eviction is the only lever there, and the user's question on it is still unanswered (RESEARCH.md Queue). The cheapest observation is free: the share of cut texts in the .50 runs bounds what eviction could recover. Buy a fork test (about 0.5 GPU-h) only if that share is the main loss.

#### Progress

**Six hours.**
- **Main run read at three lengths.** R scored 98.2 / 91.5 / 86.5 at N4 / N8 / N16. It beats KV only at matched widths at N4 (+5.2 [2.8, 8.0]) and the hand order at N4 (+2.8 [1.0, 4.8]).
- **Not shown.** R is not separated from state last (+1.0 [-0.8, 3.0]) and not ahead of P8 at N16.
- **Baselines fail for different reasons.** P8 loses only by running out of memory. GGA+PW static (11.8 / 4.0 / 0.5) fails through its state codec: our own static plan with corrected writes had 69.5 at N4. 2611.38968 (0.0 at N4) fails on 2-bit KV with no exact window.
- **Settled.** The exact window stays (12.0 nats without it). The reinforcement term does not change the order (.99). One KV head is the right unit (64 of 64 contrasts).
- **Frame rebuilt on the user's words.** Ratio caps, window 128, one KV code with signs, and a packed KV store (bit for bit, 4.4 against 21.9 GiB).
- **Stepwise state widths.** The write law passes at 6, 4, 3, 2 bit (r2761).
- **Not read yet.** N4 .60 is whole but ungraded for arm V (`read179a60a.txt`), so no result at the new caps exists.

**Last direction (D1 D2 D3).**
- The window gate was answered: it stays.
- The widths test (D2) ended on its law rule, "untested, not refuted". Step 178 then passed the law cell by cell, so D2's question is open again inside the queue.
- "No further order-against-order arm" was kept, apart from L, which the user stopped at 00:38 (r2720, r2724, r2730 ended early, under 1 GPU-h).

**Three days and root cause.** The arc ran from forgetting law, to first joint win, to a per-head joint allocator, to finding that reach and the state codec carry nearly all measured accuracy. The stall has one cause: the price is fitted to mean KL on fixed texts, and every decision it makes that accuracy could check is either within noise or came out the other way. The fix is to test the price only where it disagrees with state last by more than the noise, which is the test above.

#### Work bought twice

The old-cap table (R, H, O, L, P8, K8, cSG, U8 at three lengths) became "history only" at 01:45. I did not sum the hours; it is tens of GPU-h.

- **Cause.** Four inherited settings were listed nowhere: the 256 window (from E-0098), the floor cap, the 4.45-bit state floor (from E-0136), and a different 2-bit KV code per arm. Each surfaced through a user question (goal_sources 00:38 to 01:45).
- **Record on file, not applied.** The last review's D3 asked for one specification per baseline including its KV quantizer. The baselines went out at 22:00 to 23:00 without it.
- **The one change.** Have the spec generator print a settings row per arm (KV code, window, state codec, write correction, cap formula, origin of each constant) and compare the rows across arms before launch. Step 179's single engine does this in effect; keep it as a rule.

#### Uncertainties

- **Packed-store distance for P.** The -.00165 nats a token (r2787) is expected to be negative: the tokens were sampled from the BF16 engine, so the mean is minus a KL. The open point is its size, seven times R's (-.00023) and about 11 nats over a 7,000-token text, as large as P's forecast damage. Explain it before N8 P is scored.
- **Acceptance (a).** The charter asks for a win over the best static plan that fits. Our own static plan with corrected writes is not among step 179's arms; G and U round to nearest.
- **Nats to points.** The conversion is rough.
- **Scope.** I made no literature search, because the recommendation lies inside the project's records. I ran no code and wrote nothing.
- **Read.** PROMPT.md, last.md, CHARTER.md, RESEARCH.md, goal_sources.md (12-28), plan.md (Open decisions, steps 178 and 179), log.md 12-27 22:08 to 12-28 03:43, `forecast179_served.txt`, `read179a60a.txt`, jobs.jsonl (five runs).


## The researcher's choice
{"review": "process/review/1228-0345", "time": "2026-12-28 03:49", "chosen": "D1 D2 D3", "why": "All three ask for the same next facts: fused state write, the queue's measured damage on fresh texts, and whether lowering the state early pays where an 8-bit state fits to the end. Taken: (1) kern180 unit test, then N16 on it; (2) measured damage of R, served queue, unlimited queue AND state last on identical fresh texts through the same horizon at N4 .60 and .50, reach told apart, largest harm allowed for dropping the limits fixed with Codex before reading; (3) R - P split into texts P ends, texts P is cut on, no new run, at every length. NOT taken: holding N16 .60 (the user asked for all ratios, and it is the one cell where P reaches the end, so it decides most); accuracy of state last is not launched: the user said 12-28 to measure nothing beside the three baselines, so it is put to the user. .50 runs before .70 (the user's order). Physical peak (256-slot rings, separate state stores) stays owed before any equal-peak claim.", "test": "Fresh fixed texts, N4 .60: damage of the queue against R through the same token, paired; at least 10 % below keeps the queue, state last not above R means the state price is too low"}
