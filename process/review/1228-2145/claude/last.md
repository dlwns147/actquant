# Research review 1228-1545 (3 of 3 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-28 15:00.
Reviewers: codex, claude, gemini.

Choose on the wake that shows it: `python3 scripts/lab.py choose 1228-1545 <D1 | D2 | D3 | several: "D1 D3" | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Make the close hazard (log p of </think>/end on forced texts) the primary reading of the c161 replay and retrodict today's arms O, V, T (B as a true forecast if frozen before its answers are opened); if it orders them, price each unit as damage + expected extra tokens x bytes per token and run one cell at .50 N8; meanwhile read not-ended maths by cap in the running .70/.80 rows
- why: Three price forecasts missed today, all toward texts that do not end, and V's loss grows with length; ended texts are 96-100 % right in every arm, so the all-token squared-KL price measures the wrong outcome; the close-hazard gradient of all heads exists since 12-24 and was never used as the price; the user's 07:58 and 09:0x words ask for exactly this problem and a non-heuristic handling; published work shows quantized reasoning models over-think but fixes it by logit penalty or reruns, not by allocation under a cap
- evidence: log.md 15:41 V-X +3.2/-5.0/-8.2 [-13.0,-3.5], pooled -3.3 [-6.4,-0.2], not ended 41.8 vs 32.5, right among ended 98.3 vs 97.0 (r3100-r3108); 14:43 T-X -7.0 [-12.5,-1.5] (r3109-r3111); 11:44 X-O +2.25 [0.0,4.5] vs forecast +6 to +10; log.md:174 r46 close hazard x2.95 [2.17,3.93], +1.10 nat; step 9a r54-r95; step 192 1,393 tokens = 6.4 MB vs 7.6 MB; log 11:44 maths N8 39.6 (.50) vs 40.1 (.60); c161/mine.md, answer.md; arXiv 2606.00206, 2606.02011
- test: Forced long traces, each arm's real .50 configuration at 2-3 schedule points: summed close hazard vs X beside KL per token; frozen pass = right sign for V, T, O and V's deficit growing N4 to N16; cost: about 2 GPU-h (the c161 replay, reading changed); conditional price build plus about 3 GPU-h for .50 N8 two seeds; the .70/.80 reading is free
- decide: if the hazard reading gets 3 of 3 signs and V's length trend then build the termination-priced queue and run .50 N8 against X; otherwise stop fixed-text price work, state the method as it is, put arm K to the user once, and ask for the W4 reference row if maths stays near 40 at .80

### D1: the reviewer's whole analysis (read it all before choosing)

#### Research review 1228-1545

#### Recommendation

**Change what the criterion is judged by: from average next-token damage on fixed texts to the unit's effect on closing the answer (the `</think>` / end hazard). Test that first as a zero-risk retrodiction of today's three missed forecasts, inside the replay c161 already proposes.**

**Why this is the next step.** Today the price was asked to forecast three accuracy rows and missed all three, each time towards texts that do not end.

| Arm | Forecast from the price | Measured against X | Where the loss sits |
|---|---|---|---|
| O (write correction off, steps 199/201) | +6 to +10 | +2.25 [0.0, 4.5] over six cells | not shown in any single cell |
| V (queue length priced with bits, step 207) | +4 [2, 6] | N4 +3.2, N8 −5.0, N16 −8.2 [−13.0, −3.5]; pooled −3.3 [−6.4, −0.2] | not ended 41.8 against 32.5 at N16; right among ended 98.3 against 97.0 |
| T (dither at 3 bit, step 210) | −5 to +2 | −7.0 [−12.5, −1.5] | mostly finishing (ended in one arm only: 65 against 83), though T also ends wrong in 10 of 239 |

- **The outcome is ending, and the score cannot see it.** In every arm since step 179, texts that end are 96 to 100 % right. The score is half the squared effect on later log-probs, averaged over all tokens (RESEARCH.md Now). A delayed close is a rare-token, signed, first-order effect that this average hides.
- **The tool is already on file.** Step 7 and step 9a (12-24, r46, r54 to r95; log.md:119-174) measured the close hazard and its gradient for all heads on forced maths texts. The signal was large: summed close hazard ×2.95 [2.17, 3.93], mean log p(`</think>`) +1.10 nat, visible in 97 % of texts from the first 512 tokens.
- **It was set aside for a reason that does not hold.** At 07:25 bytes-to-finish was dropped as "not computable before generation". The expected shift of the close hazard per unit and width is computable on calibration texts, as step 9a did.
- **It is the user's own wording.** At 07:58 they said not ending is one problem quantization error causes, and it should be built into the method without heuristics. At 09:0x they asked for a problem of the joint setting and its solution. A late close is paid twice under a shared cap: as damage, and as extra tokens bought as KV from the same memory (step 192: 1,393 tokens = 6.4 MB against 7.6 MB freed).
- **The literature has the problem but not this solution.** [2606.00206](https://arxiv.org/abs/2606.00206) (listed as a NeurIPS 2026 oral) shows quantized reasoning models think longer and fail to commit; its fix is a logit penalty on hesitation words. [2606.02011](https://arxiv.org/abs/2606.02011) reports the same failure at 2 bit and repairs it by loop detection and FP16 reruns. Neither prices bit allocation by its effect on termination, and neither has a memory cap where length costs bytes.

**Cheapest decisive test (about 2 GPU-h, the c161 replay with a different primary reading).**
- On held-out long forced traces, set each arm's real configuration at two or three points of its .50 schedule (X, O, V, T, and B).
- Read the summed close hazard against X beside the KL per token.
- Freeze beforehand: the hazard reading must give the right sign for V, T and O, and V's deficit must grow from N4 to N16.
- Add B (r3146, r3147) only as a true forecast if the reading is frozen before its answers are opened; otherwise use the next arm.

**Decide.**
- **Signs right (3 of 3, V growing with length):** build the price as damage plus (expected extra tokens × bytes per token at the current widths), per state head, KV head and width. It is signed and additive at first order, so the greedy queue stays valid. Then buy one cell, .50 N8, against X.
- **Hazard on forced text does not separate arms that differ by 9 points in ending:** the effect is feedback through the model's own words. No fixed-text price can see it, so stop price work. State the method as it is and put the derived-retention arm K to the user once.

**Against continuing unchanged.** c161 as written makes KL per token against time-held the primary reading. The researcher's own forecast for it is "probably V's own fault, X little changed" (c161/mine.md), and c161 itself forecasts 0 to +2 points. That would be the eighth candidate term judged by the same reading that has not moved accuracy.

**Strongest unmeasured alternative: the loss is not compression at all.** Maths at N8 is 39.6 at .50 and 40.1 at .60, and PM-KVQ's 8-bit state has 35 to 41 (log 11:44 (b)). The uncompressed original ends about 73.5 on other items. The W4 reference row has waited for the user's word since 12:0x. A free observation is already running: read not-ended maths by cap in step 212's .70 and .80 rows of X and N. If maths stays near 40 at .80, where little is lowered, the loss is W4 or the 8-bit state, and the reference row becomes the first thing to ask the user for.

#### Progress

**Six hours (10:00 to 15:45).**
- **Write correction on/off is closed as open.** Six cells give +2.25 [0.0, 4.5]; it stays in the codec and is not the contribution (log 11:44).
- **The main table is complete at .50 and .60.** X leads N by +36.2, +23.5, +13.0 at .50; at .60 the lead is shown at N4 only (N8 +3.8 [−1.8, 9.3], N16 +3.8 [−1.4, 8.9]).
- **Nine candidates were tested and none shown.** Derived write rule (step 200, failed on read error), decay kept outside codes (203a), queue length per head (204), price adapted on the text (205), raising a head again (206), V (207), 3-bit dither T (210), and the shared pool (put off by the user). B (211) is running and is tidying only.
- **Two useful facts came out.** A ceiling estimate says a perfect lowering could add 9.2 / 8.1 / 5.1 points to X at .50 (log 11:44 (c)). And the maths loss does not depend on the cap.

**The last chosen direction (D2 with D3's guard removal).**
- Established: the correction's size, and that the derived guard-free rule holds the write law but does not lower read error (r3066).
- Never tested: the fixed-pair rival (arm J), dropped on the user's word at 10:27.
- Never run: the reference row (D1).

**Three days and root cause.** The arc ran from the forgetting law, to a joint win, to a per-head queue, to "accuracy is reach and ending". The chain is weakest at the test: every idea is forecast with a quantity that is not the outcome. Ideas are plentiful and tried quickly, but the filter passes losers (V, T) and cannot rank winners.

#### Work bought on a forecast that could not see the outcome

These share one cause: plan.md freezes an accuracy forecast from first-order damage and nothing else.

- **V:** about 10 GPU-h of accuracy runs (r3100 to r3108, by requested run length) plus about 4 for constants and smokes, and an agent build.
- **T:** about 4 GPU-h (r3096 to r3111).
- **O at .60:** about 8 GPU-h, bought after N4 .50 already read +3.0.

The one change that ends it: every frozen accuracy step also carries a not-ended forecast from a 0.3 GPU-h forced-text close-hazard reading of the new arm against X. The row is bought only if that forecast clears the rule.

#### Uncertainties

- I did not read the result lines of step 9a itself, only step 7's (r46). The harness may need porting to the step 179 codec.
- Forced texts are the original's; a closed-loop text that wanders may not be represented. That is exactly what the "otherwise" branch decides.
- I read only the abstract-level summaries of the two arXiv papers. log.md cites 2606.02011 at line 969; I did not confirm whether 2606.00206 was ever read.
- The GPU-hour figures are requested run lengths, not measured.
- I did not open B's results or step 212's outputs. I ran no code and wrote nothing.

Sources: [2606.00206](https://arxiv.org/abs/2606.00206), [2606.02011](https://arxiv.org/abs/2606.02011), [2504.04823](https://arxiv.org/html/2504.04823v2)

## D2 (direction)
- next: Do not launch c161's width-repricing loop. Finish Step 211 (arm B) and Step 212 (.70/.80), compute the truncated ceiling Acc(X at .80, T <= T_max) - Acc(X at .50) and 32-text batch-pool cutoff-rate drop on CPU (0 GPU-h), and in parallel benchmark X vs N physical peak VRAM and prototype a single shared physical state slab on idle gs14 GPUs; then present the ceiling proof to the user to choose between lifting the pause on the shared batch memory pool (Step 203b) or locking X/B for fresh-set + 9B verdicts.
- why: Eight consecutive single-text method candidates failed or collapsed in 6 hours because X(.50) is already within ~0-2 pp of X(.60) inside the hard T_max wall (X(.60)-X(.50) = +11.0/+8.3/+3.0 pp with 9.2/8.1/5.1 pp finishing past T_max). Chasing c161's +2 pp forecast repeats the stall; measuring the free .80 truncated ceiling settles whether any single-text headroom exists while shared-slab VRAM work advances Charter D1/D3 regardless of branch.
- evidence: log.md:4845 (11:44 hazard 9.2/8.1/5.1), read179c60_XNG.txt (X 68.5 vs N 64.8), read179c50_XO.txt (X-O +4.0 [-0.2,8.2], 6-cell +2.25 [0.0,4.5]), log.md:4804-4895 (Steps 200/203a/204/205/206/207/210 all failed/dropped; V -8.2 at N16, T -7.0 at N4), log.md:4823 (pool203b 9-33% damage reduction), c161/answer.md (+2 [0,+4] forecast), gpus.json
- test: 0 GPU-h CPU check on Step 212 .80 outputs: paired Acc(X at .80, T <= T_max) - Acc(X at .50) at N4/N8/N16 plus pool203b cutoff-rate drop on saved .50 lengths; in parallel ~1-2 GPU-h physical peak VRAM measurement + shared state-slab prototype for X vs N at N4/N8 .50.; cost: 0 GPU-h for ceiling + batch-pool cutoff audit (reusing running Step 212); ~1-2 GPU-h on idle gs14 for physical peak VRAM + shared state slab; conditional ~2-3 GPU-h for 32-sequence batch-pool PoC if user lifts the 10:46 pause.
- decide: if Acc(X at .80, T <= T_max) - Acc(X at .50) >= 5 pp (CI > 0) then run c161's <=2 GPU-h long-horizon replay to diagnose the compression loss; otherwise (< 3 pp) declare single-text fixed-floor lowering saturated and ask the user to choose between (a) running the 32-sequence shared batch pool PoC (Step 203b) or (b) locking X/B on the shared physical slab for fresh-set + Qwen3.5-9B verdicts.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Stop launching single-text score/codec refinements (do not start `c161`'s long-horizon width-repricing loop). Let the running Step 211 (`r3146–r3147`, arm `B`) and Step 212 (`r3118–r3150`, `.70`/`.80` main table) finish, use `.80` to measure the truncated single-text ceiling `Acc(X at .80, T <= T_max) - Acc(X at .50)` at zero extra GPU cost, and in parallel build and benchmark a single shared physical state slab to close `X`'s equal-peak-VRAM gap — then put the ceiling proof to the user to choose between (a) lifting the pause on the shared batch memory pool (`Step 203b`) or (b) locking `X`/`B` for fresh-set and Qwen3.5-9B verdicts.**

#### Why this is the best next step (and why it matters now)

Over the last three days (12-25 → 12-28), the project moved from diagnosing static forgetting (`r1095`), to unifying KV + state pricing in one queue (`Step 179`), to establishing a clean, zero-forgetting main table where `X` decisively beats all published baselines at `.50` (`+36.2 / +23.5 / +13.0` over `N`, `+58.2` to `+65.5` over `G=S`). Yet **in the last six hours alone, eight consecutive single-text method candidates failed or collapsed to noise** (`Steps 200, 201, 203a, 204, 205, 206, 207, 210`).

The root cause is already sitting in [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L4845) (11:44): **the single-text, fixed-floor-menu problem is mathematically saturated by `X`:**

- At `.50`, `X` scores `64.2 / 58.2 / 65.5` (N4 / N8 / N16); at `.60` — where `X` **never hits full memory** — `X` scores `75.2 / 66.5 / 68.5` ([RESEARCH.md](file:///login2-data/leesangjun/SJ/actquant/rloop/RESEARCH.md#L22-L27), [read179c60_XNG.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read179c60_XNG.txt)).
- The total gap `X(.60) - X(.50)` is `+11.0 / +8.3 / +3.0` points, **of which `9.2 / 8.1 / 5.1` points are `.60` texts that finish *beyond* `.50`'s hard floor-width token wall `T_max`** ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L4845)).
- That leaves **at most ~0–2 points of quality headroom inside `.50`'s wall** — smaller than the ±5-point 95% CI on 400 texts — and at `.60` N8/N16, `X` (`66.5 / 68.5`) is already `+3.8 / +3.8` points *above* `N` (`62.8 / 64.8`), which never lowers its 8-bit state at all.

Because every single-text method shares the same floor widths (2-bit state + 2-bit KV + 128-token window), every one hits the exact same `T_max` wall. Any further single-text score, ordering, or write-law tweak is hunting for a top-tier contribution inside a ~0–2-point box.

#### Comparison with alternatives

- **vs. Continuing the current course ([c161/answer.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/consults/c161/answer.md), long-horizon width repricing after `V` failed at N16):** Even `c161` forecasts only `+2 [0, +4]` points over `X` at N16 `.50` — inside measurement noise and bounded by the `+3.0`-point total `X(.60) - X(.50)` gap. Spending 2 GPU-h on replay plus ~8 GPU-h on accuracy to chase 2 points repeats the exact failure mode of Steps 196, 198, 200, 204, and 207.
- **vs. Strongest unmeasured alternative — Shared Batch Memory Pool ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L4823-L4825), `Step 203b`, `prior/k6`, [ideas/i2/outside/answer.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/answer.md)):** Under a shared batch cap $N \cdot B$ (`batch × length` in [CHARTER.md](file:///login2-data/leesangjun/SJ/actquant/rloop/CHARTER.md#L9)), a KV cut on sequence $i$ frees $O(t_i)$ bytes while a state cut on sequence $j$ frees $O(1)$ bytes, so one unified queue automatically cuts **KV on long sequences** and **state on short sequences** while finished sequences return memory to running ones — **breaking the per-sequence `T_max` wall**. It is the *only* idea in the 3-day record where our criterion beat the strongest uniform-width rival by more than 3% (**9–33% lower forecast damage** in `pool203b.py`). The user paused it at 10:46 ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L423)) *before* write correction (`Step 201`), queue lowering (`Step 207`), and 3-bit dither (`Step 210`) all closed.
  - **Cheapest observation that could change the decision (0 GPU-h):** Combine (1) `Acc(X at .80, T <= T_max) - Acc(X at .50)` from Step 212's already-running `.80` outputs (which acts as the unlowered-state / high-KV ceiling `C0` for free) with (2) a 0 GPU-h CPU replay of `pool203b` on the saved `.50` trajectories measuring the exact drop in full-memory cutoffs (currently 32.5–39.8% of texts). If the truncated `.80` gap is `< 3` pp while batch pooling cuts memory-stopped texts by `>= 15` pp, put both numbers to the user once to decide between (a) a ~2–3 GPU-h paired 32-sequence batch-pool PoC and (b) locking single-text `X`/`B` for fresh-set + 9B verdicts.
- **Parallel non-gating work on idle gs14 GPUs (~1–2 GPU-h):** Measure `X` vs `N` physical peak VRAM and prototype a single shared physical state slab (replacing `X`'s 5 concurrent state stores and 2× KV rings). Both branches (a) and (b) require equal measured peak memory under [CHARTER.md](file:///login2-data/leesangjun/SJ/actquant/rloop/CHARTER.md#L11-L13).

---

#### Progress

#### Last six hours (12-28 09:45 → 15:45) and last three days (12-25 → 12-28)
- **Main table completed at `.50` and `.60`; `.70`/`.80` running:** `.60 N16` landed (`r3042–r3043`, [read179c60_XNG.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read179c60_XNG.txt)): `X 68.5` vs `N 64.8` (`+3.8 [-1.4, 8.9]`, open) vs `G=S 37.0` (`+31.5`). At `.60`, `X` leads `N` only at N4 (`+24.5`), while at `.50` `X` leads `N` at all three lengths (`+36.2 / +23.5 / +13.0`). Step 212 (`.70` and `.80`, `r3118–r3150`) is running on Slurm + gs14 per the user's 15:24 request.
- **Last chosen direction (`1228-0945`: `own: D2, with D3's removal of hand-set guards, after step 199`) — what it established, left open, or never tested:**
  - *Write correction `(b, c)` inside `X` (`Steps 199, 201`, `r3057–r3062`, `r3067–r3072`):* **Established as small (~2–3 pp), not a standalone contribution.** `.50` N4/N8/N16: `+3.0 [-2.8, 8.8]`, `+2.0 [-3.5, 7.5]`, `+4.0 [-0.2, 8.2]` (mean `+3.0 [0.0, 5.9]`); `.60`: `+3.0`, `0.0`, `+1.5`; six cells pooled: `+2.25 [0.000, 4.46]` ([log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L4835-L4843), [read179c50_XO.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/read179c50_XO.txt)).
  - *Derived heuristic-free write rule (`Step 200`, `r3063–r3066`):* **Failed** both frozen criteria (3-bit `|b| .028 > .02`; read error rose `.076 → .089`; SR `.32` and Weyl `.23` far worse; [log.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/log.md#L4804-L4810)).
  - *D2's fixed-pair-per-head control (`Step 202`, arm `J`, `r3073`) and whole-model closed-loop KL replay:* **Never tested** — dropped on the user's 10:27 word ([goal_sources.md](file:///login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md#L421)) once `X - O` proved small.
- **Exhaustive single-text method search after 10:27:**
  - *Closed/dropped:* Decay-separated state (`Step 203a`, `r3074`, `< 1%`), per-head `K` damage (`Step 204`, `r3075–r3076`, `-8% to +2%`), online per-text pricing (`Step 205`, `.992–1.003`), re-raising state width (`Step 206`, `1.3–1.7%`), joint `(bits, K)` lowering (`Step 207` arm `V`, `r3087–r3108`: N4 `+3.2`, N8 `-5.0`, N16 `-8.2 [-13.0, -3.5]`, pooled `-3.3 [-6.4, -0.2]`), 3-bit quad dither (`Steps 208, 210` arm `T`, `r3080–r3082`, `r3096–r3111`: `-7.0 [-12.5, -1.5]`).
  - *Answered user question:* 2-bit write loss without dither (`Step 209`, `r3086`: `32.4%` lost vs `8.0%` with dither, which trades `4.45%` old content).
  - *Running:* `Step 211` arm `B` (2-bit nearest + refitted correction, `r3146–r3147`, tidying only).
- **Three-day trajectory & root cause of stall:** The project solved the core engineering and experimental baseline cleanly, then stalled on finding a novel method contribution because it kept testing single-text score/codec tweaks **without first checking the truncated ceiling (`Acc(C0, T <= T_max) - Acc(X, .50)`)**, while the one structural problem with large headroom (cross-sequence batch pooling) remained paused and Charter requirements (physical peak VRAM, fresh evaluation set, 9B transfer) remained unstarted.

---

#### Work Bought Twice and GPU Time Lost

- **Arm `V` (`Step 207`, `r3087–r3108`, ~10–12 GPU-h) launched full accuracy runs after its own damage screen (`Step 204`, `r3075–r3076`) had already failed** (`-8% to +2%` at `.50`), using the same 2,048-token read-error price known to diverge from long-horizon accuracy, and without gating on the 74-head norm blowup (`r3097`) or the cheaper late-extension control ([p104.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/partner/p104.md)). Result: `-3.3` pooled, `-8.2` at N16.
- **Idle gs14 cards (2–5 GPUs free between ~10:45 and 15:29; [gpus.json](file:///login2-data/leesangjun/SJ/actquant/rloop/process/gpus.json), [status.txt](file:///login2-data/leesangjun/SJ/actquant/rloop/process/status.txt)):** Cards waited on serial single-text gate results (`V`, `T`, `B`) because no non-gating Charter work (physical VRAM benchmark / shared slab) was queued.
- **Minor script/env retries (~0.7–1.0 GPU-h):** Unpushed code (`r3077–r3079`), buffer/name bugs (`r3083, r3085, r3087, r3090, r3097, r3112`), slow `r3099` replaced by `r3102`. (`r3115–r3117` were cancelled pending at 0 GPU-h when moved to gs14 — good practice.)
- **One change that ends both:** Add a mandatory **ceiling-vs-noise gate** (`recoverable room under T_max >= 2× CI half-width`, ~8–10 pp) before building kernels or launching full accuracy runs for any single-text tweak, and keep one non-blocking Charter deliverable (physical shared slab, then fresh-set / 9B setup) ready in the queue for idle GPUs.

---

#### Material Uncertainties

- **Step 212 (`.70`/`.80`) and Step 211 (arm `B`, `r3146–r3147`) are still running:** If `.80` jumps ≥ 8–10 pp over `.60`, compression-induced lengthening inside `X(.60)` is real and reopens single-text codec/pricing work; if `.80` stays near `.60`, single-text saturation is confirmed.
- **W4-only uncompressed ceiling (`W4 + FP32 state + BF16 KV`) is still unmeasured** (awaiting user approval); `.80` (`8-bit state + 4/3-bit KV`) bounds compression loss from lowering, not from the 8-bit state / 4-bit KV floor itself.
- **All results remain on 4B development items with ledger-matched memory:** Equal physical peak VRAM, locked fresh items, and Qwen3.5-9B transfer remain unverified under [CHARTER.md](file:///login2-data/leesangjun/SJ/actquant/rloop/CHARTER.md).

## D3 (direction)
- next: Keep X and finish B and the requested low-priority benchmarks. Use actual N16 schedules and common-prefix interventions to determine whether state-width cuts delay correct completion in a way the joint score misses.
- why: Queue pricing predicted gains but lost 9.2 accuracy points at X's N16 deadline. The deficit appears early in puzzles and late in maths. V also changes the initial eight-bit state, so its failure cannot yet justify a new width price.
- evidence: E-0194/log.md Steps 199–211, r3066, r3075, r3100–3101, r3105–3111, r3114; side_q179c50V.json and side_q179c50X.json at first cut +4000 tokens V-X puzzles -13.0 pp and maths -0.5 pp, at +10000 maths -11.5 pp; plan207.py:19–35; Step 198 saved only 0.2–1.2%; consult c161; prior k35 and k53, arXiv 2612.12939.
- test: Reconstruct actual exposure, then compare unchanged X, initial queue only, post-cut queue only, width only with eight writes, and both from matched checkpoints. Measure exact incremental KL and completion behavior at matched absolute positions. Compare any horizon effect against published Corrected Fisher before developing a history-dependent marginal price.; cost: CPU analysis first, then a timed pilot and at most 2 GPU-hours for replay and a small paired free-generation check. One N16 accuracy comparison only after independent replay validation.
- decide: If width-only late damage rises materially and the published correction leaves consequential ranking errors, price cuts conditional on prior precision history and require at least 3% lower held-out exact damage before generation. If the error is immediate, test finite-cut costs. If confined to queue history, keep eight writes. If fixed-text predictions hold but free completion changes, investigate completion-sensitive pricing. Wide intervals leave the mechanism open.

### D3: the reviewer's whole analysis (read it all before choosing)

#### Test whether the joint score prices the wrong consequence of a state cut

**Keep X as the working method. Spend the next six hours finding out whether the score can predict which precision cuts delay a correct answer.** The strongest opportunity is to derive a better price for exchanging state and KV memory during generation. The evidence for another improvement to the rounding rule is considerably weaker.

Continue the running nearest-rounding experiment and the requested low-priority .70/.80 benchmarks. Give the next available research cards to a small, controlled replay of real N16 cuts before launching another full accuracy arm.

#### The finding that changes the direction

The latest result is more informative than the failure of another candidate.

Arm V allows the allocator to reclaim memory from the queue of recent state writes. Its forecast favored doing so. It buys 384 additional generation tokens at every length. Its measured accuracy goes in the opposite direction as length increases.

| .50 cap | V minus X, accuracy points | At X's own deadline | From the additional tokens |
|---|---:|---:|---:|
| N4 | +3.2 [−2.5, 9.0] | −1.0 | +4.2 |
| N8 | −5.0 [−10.5, 0.5] | −7.0 | +2.0 |
| N16 | −8.2 [−13.0, −3.5] | −9.2 | +1.0 |

`experiments/E-0194/log.md`, Step 207, r3100–3101, r3105–3108, 14:02–15:41.

The first important observation is that **even at N4 there is no demonstrated improvement in answer quality at equal reach**. The second is that V's N16 loss is primarily a loss of completions. Among answers that end, V gets 98.3% right and X gets 97.0% right. Those are different subsets, so the percentages alone cannot establish the cause.

I found a further distinction in the saved results that changes the proposed experiment.

#### The deficit begins at different times in the two tasks

I counted correct natural completions in the existing N16 .50 result files relative to each item's first memory-induced cut in X. The boundary follows the byte rule in `code/mk179.py:12–14` and `code/sched179.py:37–48`. These are cumulative differences over all items, including those that never finish.

| Deadline relative to X's first cut | V minus X, MATH | V minus X, ZebraLogic |
|---|---:|---:|
| Before the cut | 0.0 pp | −4.5 pp |
| +4,000 tokens | −0.5 pp | −13.0 pp |
| +6,000 tokens | −1.0 pp | −13.0 pp |
| +10,000 tokens | −11.5 pp | −11.0 pp |
| Final, each arm's own limit | −13.5 pp | −3.0 pp |

Source files `E-0194/b/results/side_q179c50{V,X}.json`, 100 items per task with two seeds each. This is a post hoc analysis. Approximate paired 95% intervals clustered by item are −21.2 to −4.8 for puzzles at +4,000 and −18.0 to −5.0 for maths at +10,000. The intermediate deadlines were exploratory.

Puzzles recover much of their earlier deficit. Maths develops its deficit late. A single average curve of damage against time since a cut could obscure both effects.

There is another reason to separate the causes. V can change the queue **at the initial eight-bit state**, before X lowers anything. Its starting option is chosen independently per head (`code/plan207.py:19–28`). Step 204 had actually predicted that dispensing with the queue at eight bits would reduce damage by 15–18% at .50. Consequently, V and X can enter the first precision cut with different state histories and generated prefixes.

The proposed long replay in `process/consults/c161/mine.md` is worthwhile. A replay starting both arms at two bits would miss this distinction. The independent answer in `c161/answer.md` improves the experiment substantially by separating queue and width changes. I would add a common-prefix intervention and task-specific completion measurements.

#### What changed in six hours

The user has clarified the research question several times. The fixed per-text cap and dynamically shrinking state and KV remain the goal. The contribution must solve a problem arising in the method itself. The 11:27 instruction allows the search to move beyond write correction, the 10:46 instruction defers shared pools, and the 15:24 instruction makes the larger-cap benchmark secondary. These are the priorities I used (`process/goal_sources.md`, `RESEARCH.md`, Queue).

**The write correction has now received the requested test.** At .50, X minus O was +3.0, +2.0 and +4.0 points across the three lengths. At .60 it was +3.0, 0.0 and +1.5. The six-cell mean was +2.25 [0.00, 4.46]. No individual cell establishes a gain. The previous forecasts of +6 to +10 at .50 were substantially too optimistic (`log.md`, Steps 199/201, r3057–3062, r3067–3072, 10:02–11:44).

The previous review's chosen direction was to test that ablation, then compare the correction with a fixed fitted alternative. The first part is complete. The second remains untested. Partner p100 established that all 400 pairs diverged before the first cut, with median divergence at token 122. Step 202's proposed fixed eight-bit correction control was stopped at 10:27 on the user's explicit instruction. That was the right decision. The on/off result measures the entire correction's contribution and cannot establish a need for width-specific correction.

The derived correction also encountered a more fundamental problem. At three bits it reduced the measured write-law error substantially, yet read error rose from .076/.077 with nearest rounding to .089/.088. The table itself gave .083/.085 (`r3066`, Step 200, 10:14, with p100's qualification at 10:21). Consult c157 explains why equal attenuation of erase and write can preserve a resting point while changing the update speed. Restoring both coefficients to zero is therefore a poor standalone objective.

**The dither experiments independently expose the same weakness.** Without dither at two bits, the median lost new-token component is 32.4%, compared with 7.97% with dither, at the expense of increasing old-content loss from 0.07% to 4.45%. At three bits the dither reduced new-token loss from 13.6% to 2.15%, yet accuracy fell by 7.0 points [−12.5, −1.5]. The number of heads exceeding 1.5 times the exact norm increased from 37 to 183 (`r3084`, `r3086`, `r3102–3103`, `r3109–3111`, Steps 209–210).

That makes the current two-bit nearest-rounding test useful for simplifying the codec. Keep its original −3-point decision rule. Partner p105 has already shown why its global norm count cannot independently identify the mechanism. Only 20 of the 37 flagged heads actually reach two bits in the N4 schedule, accounting for 0.39% of two-bit head-writes. The researcher correctly withdrew the stronger interpretation before seeing the answers (`log.md`, 15:31–15:36, r3114, r3146–3147).

The main table also finished at .60 N16. X scored 68.5 against PM-KVQ's 64.8, a difference of +3.8 [−1.4, 8.9]. Neither saturated memory. As at .60 N8, the lead remains open (`r3042–3043`, 09:59).

#### Why this is the right problem after three days

Three results give a stronger direction than searching for another coefficient or scheduler option.

1. **The model's response to state error can dominate the allocation.** On December 25, Step 93 reproduced 20.9 points of a 22.1-point difference using the mean state-update law alone on 746 previously unused items (`r1095`, 23:46). That is convincing evidence that the kind of recurrent error matters. The user has since set aside added forgetting, so the finding should guide diagnosis without reintroducing it as a heuristic.

2. **An apparently better damage score has already failed to earn better answers.** On December 26, Step 134's closed-loop score gained +2.2 [−0.9, 5.4] over D32. Equal weighting of windows gained another +3.3 [0.3, 6.3] over that score (`r1502`, 22:56). Earlier Step 123 also found no clear three-point opportunity for exchanging more state precision at the tested caps. These results should lower confidence in improvements judged exclusively by the existing proxy.

3. **The new joint method demonstrates useful reach, but its detailed choice of cuts remains underidentified.** The December 27 fresh puzzle result for the preceding method was encouraging, +10.5 [3.5, 18.0] at N16 (`read151c.txt`). Under the current no-added-forgetting settings, X beats PM-KVQ by 36.2, 23.5 and 13.0 points at .50. At N4 the entire advantage is reach. At N8 and N16 the gains at PM-KVQ's own deadline are +6.2 and +8.2. Fixed final widths Z already recover much of that advantage (`read179a50_XYNG.txt`, `read179b50_XYZNG.txt`, `read179c50_XYZNG.txt`, p99).

The last result is precisely why the user's concern about combining existing methods is justified. Lowering state precision makes additional tokens possible. The project has much weaker evidence that its particular score decides correctly when doing so is preferable to lowering KV.

The recent screens narrow the search further. The corrected age-dependent schedule in Step 198 saved only 0.2–1.2% forecast damage. Step 205's text-specific estimates barely improved the fixed score. Step 206's optimistic allowance for restoring precision saved at most 1.3–1.7%. The GGA comparison in `comp191.txt` had state rank correlations of .971–.991, and the 5–6% advantage at .50 was judged by the project's own price.

**The bottleneck is the objective used to select ideas.** Many variants are inexpensive to evaluate against that objective. The project has fewer independent measurements showing which errors change future generation. V is particularly valuable because it has exposed that gap experimentally.

#### The cheapest decisive experiment

#### 1. Use the recorded schedules before taking a GPU

Reconstruct the actual head-width and queue histories from X and V at .50 N16. Tabulate, separately for maths and puzzles, the first queue difference, first precision cut, and accumulated exposure to each `(width, queue length)` combination. Include all items at each deadline, carrying forward completed items.

This should take less than an hour of engineering and no new generation. The saved result files already support the completion analysis above. The saved schedules supply the missing exposure information.

Use the measured exposure to choose a frequent transition for the replay. A head held at two bits for 10,000 tokens is an informative test only if such exposure occurs materially in the deployed plan. The illustrative N16 schedule in `comp191.txt` still averages 5.22 state bits at token 19,833. Its mean is 3.15 only near exhaustion.

#### 2. Spend at most two GPU-hours separating the mechanisms

Select held-out long traces from both tasks, including unfinished generations. Freeze the selection and the transitions before examining the new measurements. Reuse a common prefix checkpoint and identical subsequent KV actions.

| Branch | Question answered |
|---|---|
| X unchanged | Reference |
| V's initial queue policy until the first cut, then X | Does damage originate before precision changes? |
| X until the cut, then queue changes alone | Does shortening recent-write protection cause the loss? |
| X until the cut, then an earlier state-width reduction with eight writes retained | Does the same error exist in X's own precision decisions? |
| Both changes after the cut | Is the combined effect substantially different from the separate effects? |

These are diagnostic interventions. An isolated change may have different byte use. Any proposed deployment schedule must subsequently satisfy the same cap.

Measure exact whole-model incremental KL per token and the existing score's forecast on identical continuations. Stagger the cut onset so the early and late exposure measurements can be compared at the same absolute token positions. Record the probability of leaving reasoning and producing the final answer, alongside the ordinary next-token divergence. Use a small paired free-generation subset to check whether the fixed-text differences survive generation.

A pilot should determine how many shared-prefix branches fit the two-GPU-hour limit. Prefer fewer well-matched transitions over a broad underpowered matrix.

Freeze these decisions before running.

- **A material late increase also occurs with eight writes retained.** Require a paired late/early KL-rate ratio above 1.25 with uncertainty excluding one, at actual exposures. Test whether correcting the horizon changes the ranking of state and KV actions.
- **The forecast is wrong immediately, but the rate remains stable.** Measure the actual marginal cost of a finite width change against deferring it. The first-order approximation or the history inherited from previous cuts is the more promising target.
- **The effect is confined to queue changes or the initial eight-bit history.** Retain eight writes in X. Close V as evidence about its codec implementation. It would provide little basis for changing X's width price.
- **Fixed-text costs agree while free completion differs.** Investigate how state errors change the probability of leaving reasoning and finishing correctly. Use the saved time-dependent completion differences to select the relevant windows. A flat teacher-forced curve alone cannot establish feedback.
- **Intervals are wide.** Leave the mechanism open. Do not fit a new price to an inconclusive screen.

#### 3. Make the new method compete with a real alternative

The strongest unmeasured alternative is already in the project's literature record. [Beyond the Calibration Window](https://arxiv.org/abs/2612.12939) derives a per-head correction for temporal contributions missed by a short calibration window. It also reports an adaptation to recurrent-state quantization. A generic claim that longer-lived heads need a horizon correction would overlap substantially with this work.

The project recognized this on December 26 at 18:52 and 21:55, and again in prior k53 on December 28 at 04:03. I found evidence of reading and discussion, but no completed comparison applying that correction to the current schedule. Step 198 tested a different idea, a width-level curve with the current width's age.

The cheapest discriminating observation is to calculate that published correction on the existing head traces and compare its predicted ordering with the exact replay above. This need not consume another generation arm.

If the published correction explains the error, adopt it as the stronger control and move on. If two heads with similar corrected importance have substantially different marginal damage depending on their **previous width and accumulated error**, there is a credible new method to develop.

For that method, estimate the additional future damage of making a particular cut now versus deferring it, conditional on the head's current error history. Compare that quantity per byte with the corresponding KV action. The technical distinction is that a previous precision cut changes the starting state for the next one. A static correction to head importance cannot necessarily capture that.

Require a changed allocation and at least 3% less **independently measured** held-out replay damage than both X and the published correction before buying a new accuracy comparison. Then use N16 .50, the same two seeds and natural answers, and report correct completions at a common deadline as well as at each method's own reach.

My forecast conditional on passing that screen is a modest +2 points over X, plausibly −1 to +5. The investigation is worthwhile because it can establish whether there is a real method contribution even if the first candidate fails.

#### How to make the next six hours faster

The project generated and screened several substantive ideas this window. The blind ideas round, c157, c158 and the partner reviews produced useful corrections. The immediate opportunity is to make their strongest evidence available at the point where the next expensive experiment is chosen.

**Put one independent forecast-versus-outcome check in every candidate plan.** Step 204's held-out forecast rejected head-specific queues against a simple width-specific policy. Step 207 then appropriately changed the question to reach. Its accuracy gate nevertheless used N4's total gain, where the extra 384 tokens have their greatest relative value. By 14:02 the same-deadline estimate was already −1.0. The later runs were justified by the frozen rule and revealed an important loss. Future reach-changing candidates should have a predeclared common-deadline measure and a small long-exposure check alongside the short-cell gate. This would have brought the diagnostic question forward by roughly 1 hour 40 minutes.

**Carry the successful calibration implementation forward.** The first V calibration had not completed one of five widths after 20 minutes. Splitting widths across cards yielded results by 13:11. The first T calibration, r3099, was also stopped and replaced by the batched decoder r3102, which checked 60 calls bit for bit (`log.md`, 13:05–13:54). The repeated cause was a new calibration path using sequential work. Retain the batched, width-parallel implementation as the common entry point. There is approximately half a GPU-hour of identifiable superseded execution here, subject to actual job start times.

**Keep an independent diagnostic ready while accuracy arms run.** The 13:47 entry records idle cards with no eligible experiment ready. V's longer runs depended on its N4 result, T depended on calibration, and the W4 reference was awaiting the user's word. There is no basis to charge those cards as wasted work. The schedule-exposure analysis and common-prefix replay could have been prepared during that interval without violating any of those dependencies.

The 15:29–15:30 launches are consistent with the user's request for more throughput. The .70/.80 work was submitted at low priority, three pending copies were cancelled when moved to gs14, and the nearest-rounding experiment was launched on two cards. The cancellation records are accounted for.

I found no consequential evidence of a completed identical accuracy comparison being purchased twice during this window.

#### Limits on the conclusion

The new timing analysis is exploratory and uses development items selected by the original model's completion length. The length classes differ in their contents, so the three V results alone cannot identify a causal duration effect. The X and V implementations differ in correction constants as well as queue handling. The controlled branches above are intended to resolve those uncertainties.

The cap remains a ledger measurement. V retains storage for eight queue entries even when its logical allocation shrinks, as p102 established. The charter's equal measured peak-memory requirement, fresh evaluation and model transfer remain outstanding. None of those limitations invalidates the running B ablation or the larger-cap descriptive benchmarks.


## The researcher's choice
{"review": "process/review/1228-1545", "time": "2026-12-28 15:49", "chosen": "own: D1's reading (probability of closing the thinking) on D3's arms (real schedules, V's initial queue apart), in one replay, step 213; D2's free ceiling check at .80 when step 212 is in; shared pool stays with the user", "why": "V, T and O were all forecast wrong by a price that averages over all tokens while every loss is texts that do not end; the forced-text replay just built already records log p of </think>, so the reading costs nothing more; D3 shows from saved results that V loses puzzles before its first cut, so its initial 8-bit queue setting must be an arm; D2's shared pool was put off by the user 10:46", "test": "64 given N16 texts: X, V, T, O, B on their real .50 N8 schedules + V's initial queue alone + staggered cuts; frozen: close hazard against X must have the sign of the measured accuracy for V, T, O (B a true forecast); about 1.5 GPU-h"}
