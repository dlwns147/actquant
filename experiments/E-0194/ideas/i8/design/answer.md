### 1. Evidence

**Measured losses of the incumbent (`X`).** Under the fixed per-text memory caps (`.50`, `.60` of unquantized 8-bit state + 4-bit KV + 128-token exact window), `X` lowers individual state heads (`8→6→4→3→2` bit, with 8-slot FP8 PW queue) and KV heads (`4→3→2` bit) in one greedy queue by first-order squared log-prob sensitivity per freed byte (`facts.md:5-6`). Three measured regimes define what `X` still loses:
- **MATH + ZebraLogic (`.50`, `.60`, 200 items × 2 seeds):** `X` scores `64.2 / 58.2 / 65.5%` at N4/N8/N16 `.50` and `75.2 / 66.5 / 68.5%` at `.60` (`facts.md:7`). Texts that end are `95–100%` right in every arm; `32–40%` of `X`'s `.50` texts are killed at the length wall when all units hit 2 bit (`facts.md:7,23`). Relaxing `.50→.60` recovers `+11.0 / +8.3 / +3.0 pp`, of which `9.2 / 8.1 / 5.1 pp` are texts ending beyond the `.50` wall (`facts.md:23`). Crucially, `X .50` texts are no longer than `X .80` (`1.003 / 0.997 / 0.975×`, `question.md` step 258), and truncating `X .80` (memory never full) to the `.50` reach yields only `+1.5 / +3.2 / -3.2 pp` at `.50` and `+1.0 / +1.5 / -1.2 pp` at `.60` — no 95% CI above 0 (`question.md` step 257).
- **Interleaved Counters (100 texts, 420 lines):** Uncut gets `70.6%` lines right (`question.md` step 268). At `.60`, `X` gets `70.6%` (`0.0 pp` loss); at `.50`, `X` drops to `63.3%` (`-7.3 pp`, step 269b). Reweighting KV vs state (`×0.25 / ×4 / ×8`) only hurts (`62.2 / 60.4 / 58.3%`, step 273); KV 2 bit alone drops counters to `46.5%` (`+7.8` recall slips/100 accesses over 32 lines back, step 268), with K carrying `75%` of KV recall KL (`question.md` step 274).
- **Codec, buffer, and speed bottlenecks:**
  1. At the `.50` floor, **fixed buffers consume `5.82 MB`**: `4.20 MB` for the 128-token BF16 KV window plus `1.62 MB` (`2,112 B/head × 768`) for the PW queue and scales — more than the `4.13 MB` 2-bit state payload (`facts.md:23`). Putting the recent KV window at 4 bit costs only `12.0 nats` over 8,192 tokens (`1.46 m nats/tok`, `question.md` step 175) vs `32.1 m nats/tok` for `X`'s 2-bit state (`question.md` step 280).
  2. At 8 bit, `K=0` (no PW queue) has `0.65–0.83×` *lower* read error than `K=8` (`question.md` step 204), whereas shrinking `K` to 0 at low bits while still re-encoding every token (`V`, step 207) loses `-5.0 / -8.2 pp` at 8K/16K.
  3. Recomputing scales from the quantized state at every token causes scale-state feedback: 4-bit KL is `7.9×` worse than 2-bit in L0h16/17 (`419 vs 53 nats`, step 239), and removing scale feedback cuts 4-bit state error by `91–92%` (`18.8→1.6`, `16.9→1.4`, step 242). State writes consume `72%` of step latency (`77/107 ms`, step 2789), limiting packed `X` to `6.4 vs 14.1 steps/s` (step 276b).

**Live literature.** Progressive/dynamic KV compressors — **PM-KVQ** ([arXiv:2505.18610](https://arxiv.org/abs/2505.18610), `near_rest.md:5`) and **Downshift** (`arXiv:2612.18060`, `near_rest.md:49`) — lower historical KV blocks while keeping the recent BF16 buffer fixed and leaving recurrent state static. **GGA+PW** (`arXiv:2610.39931`, `facts.md:16`) and **STEPQuant** ([arXiv:2609.38169](https://arxiv.org/abs/2609.38169)) allocate static per-head state bits; **2610.15139** (`near.md:27`) diagnoses scale-state feedback but cures it only with an oracle FP state copy. **LeapQuant** ([arXiv:2609.38166](https://arxiv.org/abs/2609.38166)) introduces per-window leaping (buffering updates and re-quantizing once per window) for *static* 8-bit states (`2.05–3.70×` kernel speedup), without dynamic mixed-precision lowering or 2–4 bit scale anchoring.

---

### 2. Question and Problem

**Provisional question retired.** `question.md:3` ("Why is HX1017 best...") is already answered (steps 1–143: added forgetting raises closing hazard) and excluded (`facts.md:4`; `-21.2 pp` on counters, step 268). The active question (`user_words.md` 12-30 05:45–05:47) is whether a better score (e.g., JSD or whole-plan predictor) over `X`'s irreversible bit-width queue can beat `X`, or whether `X`'s remaining loss is structural.

**Closed quantity:** Offline per-unit scalar prices $p_{u,w}$ ranking irreversible discrete bit-width cuts $(u, w\to w')$ inside the unchanged codec and fixed buffers.

**Defensible gap:**
- **Better scalar pricing inside `X`'s current floor:** **No defensible gap** on MATH/ZebraLogic (`.50` ceiling `+1.5/+3.2/-3.2 pp`, `.60` `+1.0/+1.5/-1.2 pp`, step 257, all below the `±3–6 pp` CI half-width) or Counters `.60` (`0.0 pp`). On Counters `.50`, total loss is `7.3 pp`, but the ceiling from re-ordering cuts alone is **unknown**; cheapest check: run `X` at `.80` truncated to `.50` reach on the 100 counter texts (~0.5 GPU-h).
- **Changing the runtime buffer/update design within the same byte cap:** **Defensible gap.** `5.82 MB` of static-era buffers (`4.20 MB` exact KV window + `1.62 MB` PW queue/scales) caps `.50` reach (`+9.2 / +8.1 / +5.1 pp` room on MATH/ZebraLogic `.50`, `facts.md:23`) and forces K to 2 bit on Counters `.50` (`+7.3 pp` room), while per-step re-encoding drives `72%` of step latency and `91–92%` of 4-bit runaway error.

---

### 3. Hypothesis

**Cause:** `X`, `PM-KVQ`, and `GGA+PW` share two static-quantization assumptions that fail under dynamic generation at a hard cap:
- **(H1) Untouchable BF16 KV window:** Holding 128 recent tokens in BF16 (`4.20 MB`) prices that buffer at $\infty$, though demoting it to 4-bit KIVI costs only `~1.46 m nats/tok` (step 175) — `22×` less than 2-bit state — while freeing `3.09 MB` (`+670 tokens` of 2-bit KV reach, or keeping ~75% of K heads at 3 bit on Counters `.50`).
- **(H2) Always-on sliding PW + self-fed scales:** Keeping an 8-slot FP8 PW queue on 8-bit heads wastes `1.54 MB` and increases read error (`1.2–1.5×`, step 204), while popping 1 write and re-encoding every token at 2–4 bit with scales recomputed from the quantized state multiplies rounding/scale-feedback error `8×` and dominates latency.

**Strongest rival:** (R1) Demoting the recent KV window to 4 bit degrades local reasoning/copying enough to lengthen outputs and erase the `+670`-token gain. (R2) Batch-folding the PW queue lowers the mean exact recent-write window from 8 to 3.5 tokens, hurting recall as `V` did.

**Cheapest separating test (< 2 GPU-h):**
1. N4 `.50` (400 texts) + Counters `.50` (100 texts): `X` vs `X-Win4` (recent 128-token window demoted to 4-bit KIVI when memory fills). Kills H1 if N4 `.50` gain `≤ 0 pp` or Counters `.50` drops `> 1 pp`.
2. 16-text replay + Counters `.50`: `X` vs `X-FoldAnchor` (`K=0` at 8 bit; below 8 bit, batch-fold every 8 writes + scale clamped to pre-cut 8-bit scale). Kills H2 if read error or Counters `.50` worsens vs `X`.

---

### 4. Ideas

#### Idea 1: Dynamic Recent-Window Demotion (KV Buffer-to-Payload Conversion)
- **Design:** Remove the assumption that the 128-token recent KV window must stay BF16. Represent the recent window as one dynamic unit (`4.20 MB` BF16 → `1.11 MB` 4-bit rotated KIVI, or `16` BF16 + `112` 4-bit = `1.50 MB`, flushed in 16/32-token sub-blocks; no eviction, no token-position pricing). Its measured damage per freed MB is `1.46 / 3.09 = 0.47 m nats/tok/MB` (step 175), so the joint queue demotes it before forcing K/state to 2 bit or hitting the wall.
- **Concrete case (N4 `.50`, cap `26.6 MB`, `facts.md:23`):** `X` stalls at ~3,584 tokens (`5.75 MB` state + `16.65 MB` 2-bit KV + `4.20 MB` BF16 window), cutting `35.8%` of texts. Demoting the window frees `3.09 MB` → `+670 tokens` reach (~4,250 tokens, clearing the 4,096 target). On Counters `.50`, those `3.09 MB` keep ~75% of K heads at 3 bit instead of 2 bit.
- **Cost & runtime:** `0` extra bytes; same rotated-KIVI kernel on 32-token sub-blocks (`< 1%` step-time overhead).
- **Predicted score:** N4 `.50`: `70–74%` vs `X 64.2%` (interpolating `X`'s `+11.0 pp` for `+5.3 MB` from `.50→.60`, `facts.md:23`); Counters `.50`: `66–69%` vs `X 63.3%` (from K at 3 bit, step 274).
- **Retires if / Control:** Retires if N4 `.50` gain `< +2 pp` or Counters `.50 < X`. Simplest control: static 4-bit recent window from token 0.
- **Nearest published method:** **PM-KVQ** ([arXiv:2505.18610](https://arxiv.org/abs/2505.18610)) lowers historical KV blocks while holding the recent BF16 buffer fixed; this demotes the recent buffer itself into payload capacity at the memory wall.

#### Idea 2: Width-Gated Batch-Folded PW Queue + 8-Bit-Anchored State Scaling
- **Design (within CHARTER G-97):** (a) **Width-gated PW:** 8-bit state heads run with `K=0` (freeing `1.54 MB` at start, lower read error, step 204); PW slots allocate only when a head drops `< 8` bit. (b) **Whole-queue batch fold:** Below 8 bit, buffer 8 writes in the existing FP8 PW queue and fold/re-encode `M` once every 8 steps (repeats `tried.md:83` B1, never run; differs by gating `K=0` at 8 bit and coupling with dynamic scale anchoring). (c) **8-bit-anchored scale clamp:** At the step a head drops `8→w`, freeze its clean 8-bit row/col scale $s_h^{(8)}$ (available for free only under dynamic lowering) and cap subsequent scales at $s_t \le s_h^{(8)} \cdot \max(1, \|E_t\| / \|E_{\text{pre}}\|)$, breaking self-fed scale expansion.
- **Concrete case (L0h16/17 at 4 bit, steps 239/242):** `X` recomputes scales from quantized `M` every step, giving 4-bit KL `419 nats` (`7.9×` worse than 2 bit) and error `18.8`. Anchoring to the pre-cut 8-bit scale removes `91–92%` of that error (`18.8→1.6`, step 242), and batch-folding cuts re-encodes `8×`.
- **Cost & runtime:** `0` extra peak bytes (`-1.54 MB` while at 8 bit); cuts `77 ms` state-write latency (`72%` of step time, step 2789) by ~4–6× (~`2×` end-to-end decode speedup).
- **Predicted score:** Unknown — measure 16-text replay and Counters `.50` first (~2 GPU-h); neutral to `+2 pp` inside the MATH/ZebraLogic `.50` wall.
- **Retires if / Control:** Retires if replay read error exceeds `X` or Counters `.50` drops `> 1 pp`. Simplest control: `K=0` at 8 bit without batch-folding or scale anchoring.
- **Nearest published method:** **LeapQuant** ([arXiv:2609.38166](https://arxiv.org/abs/2609.38166)) leaps over a fixed window for static 8-bit states and **2610.15139** (`near.md:27`) yokes scales to an oracle FP copy; here, dynamic lowering supplies the clean 8-bit scale anchor at cut time and gates the PW queue by live width.

**Needs the user:** Cross-sequence shared memory pool at `.50` (finished short texts donate their bytes to still-running long texts in the same batch); this lifts the single-text cap scope (`user_words.md` 12-28 10:46, `facts.md:19`), where offline hindsight replay of 8-text pools already shows `+10.4 / +6.5 / +4.9 pp` at N4/N8/N16 (`question.md` step 258); cheapest check is a live 8-text batched `X` run at `.50` (~1.5 GPU-h).
