# c187: one score outside the closeness family

**Bottom line:** I accept the other model's (Codex's) pick, two-draw agreement, but only as a judge of whole falling queues. Outside closeness, no price for a single unit's cut is both affordable and still standing against our records. My honest forecast is about 0.3 answer points.

## 1. Refereeing

**Codex's claim that is wrong by our records.** i46_codex says "Step 235 … Non-gradient scores have worked on severe interventions."
- Step 235 measured entropy at .762. The scores that worked were reverse KL (.952) and replayed KL (.905).
- Both of those are closeness scores computed directly, not through a gradient. The squared gradient price scored .05, and that was post hoc.
- So the only score there outside closeness, entropy, was the worst of the three.

**My claim that I withdraw.** c186_claude says the once-in-9-writes failure "is about endings, which no allocation score is credited for."
- Step 399b found once in 9 costs +3.50 [1.77, 5.27] in content on counters.
- Step 425 still gives +1.6 [0.0, 4.8] on items where all four draws end.
- The J pick goes with this claim. J replays saved texts of verdict items, which is own-text likelihood on forbidden items.

## 2. The pick: agreement at a common deadline

**Quantity.** For a plan π on a set of unlabeled calibration prompts (never verdict items), with a common deadline L and forced close:

R(π) = E_x [ Σ_a p_π(a | x, L)² ]

This is the chance that two independent draws give the same readable answer. Two failures never count as agreement.

**Price of one cut.** Fork from the incumbent's compressed prefix. In one arm unit u drops to width b, in the other it stays. Both continue with the incumbent queue to L.

price(u, b) = [R_keep − R_cut] / bytes freed(u, b)

- **Estimate.** Paired item difference with two draws per arm. The paired standard deviation is about 44 points (step 383's 27 vs 52 one-arm-only successes, Codex's arithmetic).
- **Cost.** One cut moves R by well under 1 point. Whole plans differ by about 2 points once endings are removed (step 425: +1.6, +1.9). Resolving 1 point per unit needs (2.8 × 44 / 1)² ≈ 15,000 items, about 61,000 forked texts.
  - At about 0.002 GPU-h per 3K-token fork (from step 383's 4 GPU-h per 800 8K texts), that is about 120 GPU-h per unit.
  - For 832 units that is about 10⁵ GPU-h, before counting widths.
  - **A per-unit agreement price is ruled out by arithmetic.**

**The lead's candidate, "what a unit still separates", falls on records.**
- The state carries 3.4 to 3.9 % of the fact margin (step 137), so separation prices all 768 state heads as nearly free.
- Yet the choice of state heads moves answers from 81.9 to 14.4 at equal bytes (235). Form breaks after 23 lines when all heads are at 2 bit (268).
- So the state's damage is common-mode, which separation ignores by construction.
- Unit sets chosen by recall do not carry over to other texts: 0.94 worse than X's (274 A).
- It is affordable (about 10 GPU-h of prefill, my estimate), but it is blind where the damage is.

**Search.** The one-at-a-time queue under falling memory stays as it is, with the published GGA+PW head cost and KV price. R judges only a few whole-queue settings, such as the state/KV exchange rate. That is a judge of plans, not a new unit price.

**Why it is not a gradient of KL.** It orders the two pairs that KL gets wrong in the other direction:
- Once in 9 vs every write: own-text distance says once in 9 is closer, −2.05 (423). R puts every write ahead, +11.0 [5.0, 17.0] (425).
- GGA+PW head order vs ours: own-text distance gives +.59, the wrong way. R gives +3.0, the right way.

## 3. Nearest published work

- [TTRL](https://proceedings.neurips.cc/paper_files/paper/2025/hash/be690ea16f005c174f6c4102a5970e67-Abstract-Conference.html) uses consensus as an unlabeled reward.
- [Self-consistency](https://arxiv.org/abs/2203.11171) and [Answer Convergence](https://arxiv.org/abs/2506.02536) use agreement for decoding and stopping.
- [KVTuner](https://arxiv.org/html/2502.04420v5), [QAQ](https://arxiv.org/html/2403.04643v2) and [ZipCache](https://arxiv.org/pdf/2405.14256) choose widths by sensitivity, accuracy or saliency. My search found no agreement-based width selection.

What would be left for us: agreement as the judge of a joint state/KV falling queue on a hybrid model. It is not a per-unit score, so it is a small claim under contribution 1.

## 4. The deciding test after step 426

- **GO.** Step 426 reads R on verdict items, which the score rule forbids.
  - Data: 130 fresh unlabeled maths and puzzle items, outside the 200.
  - Arms: Og and Op at 8K, .50, two draws each, then forced answers at the common deadline as in mk426.py. Cost: 520 × 0.005 + 0.3 ≈ 2.9 GPU-h.
  - Bar: Og − Op in R above 0, and at least half of step 426's point.
  - Kill: point at or below 0.
  - Caveat: the standard error is about 3.9 points, so this is a sign check only.
- **KILLED.** Run nothing. The direction is closed, and contribution 1 is the on-demand joint queue with the published cost.
- **OPEN.** Step 426's own frozen rule: 16K once from saved draws (under 3 GPU-h), then park.

## 5. Forecast

- **Forecast:** about 0.3 answer points against M = 3, with P(≥ 3) about 5 %.
- **Why:**
  - The room at the present menu is ≤ about 4.7 points, with point estimates of 1 to 2 (407, 422).
  - The content part of the KL-wrong pairs is about 2 points (425).
  - New draws on the head-order row give +2.2 [−1.0, 5.4].
- **The number that closes it:** step 426's Oz − Og in right (nothing lowered minus the method), with its upper end below 3. No score over this menu can then buy M.

```
PICK:      R, two-draw agreement at one common deadline, as the judge of whole queues (not of units)
QUANTITY:  R(π) = E_x Σ_a p_π(a | x, L)², calibration prompts only, two failures ≠ agreement
UNIT PRICE: [R_keep − R_cut(u,b)] / bytes; ~15,000 items per unit for 1 pt → ~120 GPU-h/unit, ~1e5 GPU-h for 832: not runnable. Separation price (~10 GPU-h) killed by 137/235/268/274A
SEARCH:    published one-at-a-time queue unchanged; R picks among a few exchange-rate settings of whole queues
TEST:      426 GO → Og vs Op, 130 fresh unlabeled items, 2 draws, 8K .50, common deadline, ~2.9 GPU-h; KILLED → none; OPEN → 16K once, park
BAR:       Og − Op in R > 0 and ≥ half of 426's point
KILL:      point ≤ 0; or 426 Oz − Og (right) upper end < 3 → NONE for this menu
FORECAST:  ~0.3 answer points (M = 3), P(≥3) ≈ 5 %
WITHDRAWN: mine: "once in 9 failure is about endings" (399b +3.50 content; 425 +1.6); J pick with it. Codex's: "non-gradient scores worked in 235" (entropy .762 < KL .905 / reverse KL .952)
```

Sources: [TTRL](https://proceedings.neurips.cc/paper_files/paper/2025/hash/be690ea16f005c174f6c4102a5970e67-Abstract-Conference.html); [Self-consistency](https://arxiv.org/abs/2203.11171); [Answer Convergence](https://arxiv.org/abs/2506.02536); [KVTuner](https://arxiv.org/html/2502.04420v5); [QAQ](https://arxiv.org/html/2403.04643v2); [ZipCache](https://arxiv.org/pdf/2405.14256); [KVComp](https://arxiv.org/pdf/2509.00579); [Latent Self-Consistency](https://ojs.aaai.org/index.php/AAAI/article/view/40536/44497); [PatternKV](https://arxiv.org/html/2510.05176v1)
