### 1. User Goal, Exclusions, Established Results, and Omissions

The user wants a principled, better score, search, or solution for **gradually lowering mixed-precision recurrent state (768 heads, 8→6→4→3→2 bit with PW queue) and KV cache (64 head-wise K/V units, 4→3→2 bit) together during generation under a fixed per-text memory cap** (`.50`, `.60`, `.70`, `.80` of uncut KV4 + 8-bit state + 128-token exact window). The user ruled out added forgetting unless shown general across long-output tasks (it failed counters by −21.2 pp), accuracy/labels in the score, token-position KV or eviction, head grouping, forced-end scoring, FP16 state starts, key-row pruning as a core contribution, and moving to 9B before solving the root cause.

**What results establish:**
- Method `X` (one queue over 768 state heads + 64 KV units by first-order gradient damage per freed byte) beats all published baselines at `.50` (+11 to +18 pp on maths/puzzles; +11.1 / +7.7 pp on counters at `.50`/`.60`) and beats its own end widths from token 0 (+56.2 / +22.5 pp on counters).
- Head ranking matters (shuffling state heads loses 20–37 pp), yet 80 queue/score variants (direct search, surrogates, retaken gradients, KL-fitted prices) stay within 1% of `X` in unseen-text KL.
- Periodic folding (`fill`: round once in 9 writes at equal bytes) cuts held-plan KL to 0.60/0.53/0.38 of `X` at 4K/8K/16K, makes 4/3-bit gradient prices calibrated within 10% (previously 5×/2× too low), and cuts state-write time 64% (29.7→10.7 ms). Yet on counters it gave −1.0 pp (`.50`) and −1.1 pp (`.60`) despite cutting fresh recall errors by −1.9 [−3.9, −0.5] per 100 lines at `.50`.

**What `facts.md` left out from `results.jsonl`:**
1. Step 300 ran `fill` with **`X`'s stale per-write prices**, not `fill`'s own prices (`r3890`), even though `fill` cuts 4-bit state KL 16× (75→4.66 m nats) and 3-bit 3.8× (49→12.92) while KV 2-bit is unchanged (`r3857`, `r3877`).
2. **KV 2-bit, not state 4/3-bit, drives recall errors**: KV 2-bit alone drops counters from 70.6% to 46.5% (+7.8 recall errors/100 lines at distance >32, `r3570`), and KV carries 93% of exact-fact recall margin vs 3.4–3.9% for state (`r1505`).
3. **Counters `.60` is already at the uncut ceiling** (uncut 70.6% = `X` 70.6%), and maths/puzzles at `.50` have almost zero within-reach headroom (`X .80` evaluated at `.50`'s reach wall: +1.5, +3.2, −3.2 pp, `r3518`).

---

### 2. Competing Causes of Why Halving KL Did Not Move Right Lines — Answering (a)

- **C1 (Ceiling + memory wall):** Within `X`'s reach, headroom to uncut is only +0.4 pp (counters `.60`), +2.6 pp (counters `.50`), and 0–3 pp (maths/puzzles `.50`). Almost all remaining loss is hitting the 2-bit memory wall (32–40% of maths/puzzles; lines 372–420 on counters). *Predicts:* even an exact state on `X`'s KV schedule gains ≤2.6 pp within reach on counters `.50` and ~0 on maths/puzzles.
- **C2 (Stale prices under `fill`):** Running `fill` with per-write prices misprices 4-bit state 16× too high and 3-bit 3.8× too high, so the queue still cuts KV to 2-bit too early instead of cutting state to 4/3-bit first to protect KV. *Predicts:* re-pricing the joint queue with `fill`'s own calibrated prices shifts state 4/3-bit cuts ahead of KV 3→2 cuts, cutting recall errors where KV 2-bit binds and headroom is ≥8 pp.
- **C3 (Queue-emptying short-range loss):** Rolling PW always keeps the last 8 writes in FP8; `fill` empties the queue every 9th write (mean fill 4), exposing immediate reads to 2/3-bit quantization. *Predicts:* in `r3890` logs, `fill` has more short-distance (1–8 line) slips or earlier first-error lines than `X`, offsetting its −1.9/100 drop in long-range errors.

**Best supported:** **C1 is the primary cause** (already proven by `r3518`, `r3570`, `r3890`: no KL reduction can gain +5 pp where uncut is only +0.4–2.6 pp ahead), **compounded by C2** (stale prices wasted `fill`'s main joint-allocation advantage). C3 is a secondary, zero-GPU check on existing `r3890` logs.

---

### 3. Solution, Ceiling Setting, and First Test — Answering (b) and (c)

**Answer to (c) (Ceiling & where a difference can show):** Yes—on maths/puzzles `.50/.60` and 420-line counters `.50/.60`, `X` is at its within-reach ceiling. A difference between scores can only show where a pre-run check confirms **(i) within-reach headroom `Acc(uncut_at_X_reach) − Acc(X) ≥ 8` pp** and **(ii) both KV 2-bit and low-bit state bind for ≥2,000 tokens before the wall** (e.g., 840-line counters at ~9K tokens, cap `.50`, or 420-line counters at cap `.40`).

**Answer to (b) (The one thing worth doing now):** **Re-priced Periodic-Fold Joint Queue (`Fill-X`)**.
- **Exact specification:** Keep the 8-slot FP8 PW queue (0 extra bytes) but fold all 8 queued writes + current write into the quantized state once every 9 writes (`fill`, already implemented in `r3885`, no write-correction table needed per `r3873`). Replace `X`'s per-write state prices with the `fill`-calibrated gradient prices already measured in `step 300a` (`r3877`, 32 calibration texts, 2,048 tokens, `0.5 * max(mean_g, mean_g2)` per freed byte), keeping the same KV prices and single greedy queue. Every constant comes from `r3877` and the existing `K=8` PW slot budget.
- **Loss removed & mechanism:** Removes the misallocation where `X` cuts KV heads to 2-bit (causing +7.8 recall errors/100 lines) because per-write rounding inflates 4/3-bit state error 4–16×; under `Fill-X`, state heads drop to 4/3-bit earlier, keeping KV at 3/4-bit longer at equal peak memory and 2.8× faster state writes.
- **ONE test to run first (~2 GPU-h):**
  1. *Zero-GPU pre-checks:* Check `r3890` slip distance (1–8 vs >32 lines) for C3, and build `Fill-X`'s queue on CPU from `r3877` (kill if <15% of KV 3→2 cuts move ≥512 tokens later).
  2. *Deciding GPU run:* 50 texts, 1 seed on **840-line interleaved counters at cap `.50`** (3 arms: `Uncut` truncated to `X`'s reached line, `X`, `Fill-X`).
- **Kill numbers:** If `Uncut_at_reach − X < 8` pp, stop score testing on this task (no headroom). If headroom ≥8 pp and `Fill-X − X ≤ +2.0` pp (or 95% CI upper bound < +4.0 pp), kill `Fill-X`.
- **Forecast (with source):** Exact 840-line headroom is unknown (measure `Uncut` vs `X` first); where `Uncut − X ≥ 8` pp (as in the last third of 420-line `.50`, +7.5 pp), delaying KV 2-bit (which costs −24.1 pp globally, `r3570`) should gain +3 to +5 pp over `X`.
- **After each outcome:** If `Fill-X` passes (+4 pp), validate on 100 texts × 2 seeds and N8/N16 maths/puzzles. If headroom ≥8 pp but `Fill-X` fails while C3 holds, test a partial fold (fold oldest 6, keep newest 2 in FP8). If headroom <8 pp, stop score optimization on 4B and escalate to the user.

---

### 4. What NOT to Do Now & Wrong Earlier Decisions

- **Do NOT do now:** No more score/surrogate/order sweeps on N4 `.50/.60` or 420-line counters (flat optimum in KL ≤1%, ceiling ≤2.6 pp); no `step 300` exact-reference KL replay before re-pricing `fill`; no key-row pruning, token-position KV, added forgetting, or 9B sweeps.
- **Wrong earlier decision:** `decided.md` / step 300 tested `fill` with `X`'s stale per-write prices on a saturated task (420-line counters), hiding `fill`'s joint KV-protection benefit behind a 0.4–2.6 pp ceiling. Similarly, steps 294/298/301 spent 50+ runs chasing 1% KL gains without first checking within-reach accuracy headroom.

---

### 5. Nearest Published Work & User Question

- **PACE** (`arXiv:2610.29545`) and **LeapQuant** (`arXiv:2609.38166`) introduce periodic/windowed state rounding with buffered writes, but only for **static** state quantization (4-bit/8-bit), without dynamic lowering during generation, attention KV cache, or re-pricing a joint state+KV queue to trade cheaper 4/3-bit state for longer high-bit KV.
- **PM-KVQ** (`arXiv:2505.18610`) progressively lowers KV only (no recurrent state). **`arXiv:2611.38968`** does static uniform joint KV+state grids with 16-bit error feedback (no gradual lowering or per-head allocation).

**Question for the user:** If a longer recall task confirms that our joint queue is already within a few points of uncompressed accuracy everywhere inside the 2-bit memory wall, should we widen the compression menu below 2 bits to push the wall further, or move to Qwen3.5-9B / a harder task where pre-wall errors are larger?

---

Requirements:
- 2026-12-24 ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"): met by keeping the solution strictly a fixed-memory joint gradual lowering of state and KV.
- 2026-12-27 ("state 는 8+pw부터 시작하는게 낫지 않나?", "4에서 하면 되지 않나? 애초에 우리 kv 탐색공간은 2 3 4 이지 않나"): met by keeping state 8→2 with PW and KV 4→2.
- 2026-12-27 ("계속 뭔가를 묶으려고 하는데 굳이", "state 는 head 단위면서 kv 는 헤드단위로 안하나?"): met by keeping single state-head and KV-head units with no grouping.
- 2026-12-28 ("그니까 그냥 기존 state quant kv dynamic quant 를 섞은 걸로 밖예 안보이는 우리 연구에서 기여점이 될수 잇는게..."): met by co-designing periodic folding with re-priced joint scheduling so the state-vs-KV lowering order itself changes.
- 2026-12-28 ("정답률을 직접 사용하는방법이잖아"): met by using label-free calibrated gradient prices (`r3877`), never accuracy.
- 2026-12-29 ("망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고"): met by excluding added forgetting.
- 2026-12-29 ("토큰 단위는 지금 규려할게 아니라니까"): met by excluding token-position KV.
- 2026-12-29 ("기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지"): met by targeting a measured accuracy gain over `X` where headroom exists, with explicit kill numbers.
- 2026-12-30 ("그냥 pruning으로 느껴지는데", "왜 9b로 갑자기 넘어가는 거지 근본적인 해결책이나 원인을 안찾거?"): met by dropping key-row pruning and keeping 9B out unless the user chooses it after the headroom test.
- 2026-12-30 ("왜 4k로만 판단하고 잇는 거고 왜 손실이 저장할때만 생기는 거지?"): met by moving the deciding test off saturated 4K tasks to a longer binding recall setting and diagnosing why storage-only KL reductions did not transfer.
