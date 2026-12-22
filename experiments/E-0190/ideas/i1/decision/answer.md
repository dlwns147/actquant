# E-0190: choosing the rotated state directions by error lifetime as well as read energy

## 1. Evidence

**Our records** (Qwen3.5-4B, W4, K3 g128, incumbent HX1017 + quad at 6,997,856 B):
- **Where the damage is.** The future reads see a small part of each write's error. Removing the top 8 of 128 directions of the future-read covariance (3.2 % of the error energy) recovers 87 % of the forced KL. Removing the unread directions recovers 0 (`E-0185/results/finding_exp1.md:15-16`, `:113-115`).
- **Fixed calibrated bases** capture 0.795 of future read energy across strata; the oracle captures 0.951 (`E-0185/results/stab2.json:6-23`).
- **Predicting the read covariance falls short.** Calibration plus the last 64 queries gives 53 / 46 % of the full effect. The oracle gives 83 / 79 % (`facts.md:7`). Recent queries alone hurt, and in layers 20-23 they make things worse (`finding_exp1.md:39-41`).
- **Extra bytes do not pay; moved bytes might.** A funded sidecar lost (`facts.md:8`). The bits have to be moved inside the existing budget.
- **Forced KL has not predicted accuracy** (`facts.md:12`).

**Published work, opened:**
- **arXiv 2609.30950** ([html](https://arxiv.org/html/2609.30950)) is the closest method that makes this same decision: widths per state row.
  - Sec. 2 models the delta-rule erase (I − βkkᵀ) and gives the exact observability Gramian Γᵢ, which contains the read energy ρᵢ = E[qᵢ²].
  - The deployed weight (Eq. 3) is cᵢ = Γ̂ᵢR̃ᵢ², with Γ̂ᵢ = 1/expm1(2(ŝᵢ + rᵢ)) and rᵢ = ½E[β(2−β)kᵢ²]. It drops ρᵢ "assuming uniform ρᵢ", uses raw rows, no rotation, and a diagonal erase.
  - Widths: bᵢ = b̄ + ½log₂(cᵢ/GM(c)).
- **AATC** ([2608.14191](https://arxiv.org/html/2608.14191), Sec. V) works on a write-once KV cache:
  - basis = PCA of K (Remark 4);
  - per-channel weight = query second moment in that basis (Eq. 8);
  - widths by weighted reverse water-filling, b = ½log₂(w·σ²/λ).
  - It has no notion of how long an error lives.
- **STEPQuant** ([2609.38169](https://arxiv.org/abs/2609.38169), abstract) uses key-row impact to fit scales, not to choose bits.

## 2. Question, then gap

The question as written compares rotated row-group widths against whole-head widths. That comparison cannot separate two different wins:
- (a) mixed widths inside a head, which 2609.30950 already does on raw rows;
- (b) the rotation itself.

What each answer changes for the project:
- **Raw rows already concentrate read energy** (open item 1, `facts.md:21`): use raw-row widths and drop the rotation.
- **Rotation wins in forced KL but not in accuracy:** the KL-guided direction line stops.
- **Rotation wins in accuracy:** it becomes the state layout, and the per-head allocator runs on top of it.

So a raw-row arm with the same per-head bytes has to sit beside the whole-head arm.

**Cheapest settling measurement (CPU, on the E-0185 calibration and T histories):** the share of future-read energy captured by the best 8 *raw* rows, calibrated the same way as `static_r_cross`. stab2.json has no raw arm.

**Gap.** The question proposes a basis chosen from read energy alone, the AATC weight. On a state that is re-encoded every token, an error injected along direction u is not read once. It persists, contracted each step by the gate and by the erase along the key directions written. 2609.30950 prices this persistence but discards the read weight, which our E-0185 shows carries all of the damage. Neither ranking accounts for both factors.

**Upper bound in goal units:** in forced KL, the headroom from calibrated (53 / 46 %) to oracle (83 / 79 %) is about 0.3 × F ≈ 0.006 nats per step, with F = 0.0205 (`finding_exp1.md:14`). In accuracy: unknown.

## 3. Hypothesis

**Mine.** Calibrated read covariance misses part of the oracle's effect because it ranks directions by read energy ρ_u. The damage actually scales with u ᵀPu, where P solves

  P = Ω + E[a²(I−βkkᵀ) P (I−βkkᵀ)],

the read-weighted observability Gramian of the error recursion Eₜ = aEₜ₋₁(I−βkkᵀ) + nₜ.

Queries and keys share a subspace. So the most-read directions are also the most-erased, and their errors die quickly. Directions that are read moderately but seldom written keep their error for about 1/(1−a²) steps in slow heads.

**Rival.** The shortfall is non-stationarity: each prompt has its own directions. On that account, no calibrated statistic can close it, and lifetime is irrelevant.

**Test.** In the E-0185 forced-removal harness, at equal removed energy (3.2 %, every write, T and S strata), compare three arms:
- XP: top-8 eigenvectors of P, calibrated;
- XΩ: top-8 of calibrated Ω;
- XΩL: Ω estimated on 4× more calibration histories.

**Kill condition for my hypothesis:** XP − XΩ has a 95 % CI including 0 in both strata, or XΩL ≥ XP.

## 4. Idea: lifetime-and-read-weighted widths for rotated row groups

**Decision kept.** One fixed calibrated rotation per key head (exact invariance, LinQuant [2610.39418](https://arxiv.org/abs/2610.39418)), 16 groups of 8 rotated rows, every row kept. Each head's bytes are fixed at its HX1017 width, so no head donates bits to another (unlike the E-0188 sidecar).

**Criterion changed.**
1. Basis U = eigenvectors of P, computed per head from calibration:
   - Ω = E[qqᵀ];
   - K = E[kkᵀ] and the fourth-moment term, with β and a² averaged per head;
   - solved by fixed-point iteration (about 50 matvecs of size 128×128).
2. Group weight c_g = Σ_{u∈g} λ_u(P) · R̃_g², where R̃_g is the state range of the group in the rotated basis, measured on calibration. This range term handles the scale-spreading risk of `facts.md:23`.
3. Group widths: integer water-filling over {2, 3, 4, 6, 8}, solved by exact DP, so that the head's bytes (codes and scales) equal its HX1017 bytes.

**Worked case (needs the CPU numbers first).** Take a head with a² ≈ 0.998 and β(2−β) ≈ 0.75 (illustrative values, not from records).
- Direction A: ρ = 0.10, κ = E[(uᵀk)²] = 0.10, giving P ≈ 0.10 / 0.077 = 1.3.
- Direction B: ρ = 0.02, κ = 0.002, giving P ≈ 0.02 / 0.0035 = 5.7.
- Direction C: unread, κ = 0.001.

How the three rules rank them:
- The read-energy rule widens A.
- 2609.30950 widens C (its weight ≈ 1/0.0028) and B.
- This rule widens B and gives C nothing, because ρ = 0. E-0185 measured 0 damage for unread directions.

**First step:** compute, for all 192 key heads on records, how many of the top-8 directions of P differ from those of Ω. If almost none differ, this is the same method as the read-energy design, and I drop it.

**Cost.**
- Calibration: CPU, minutes.
- Run time: q and k each rotated once per token per head (128×128 matvec); no change to state operations. The basis is a 32 KB fp16 matrix per key head, shared across requests and not stored per sequence.
- The kernel needs a fixed per-head row-group width layout. Its tok/s must be measured beside the unchanged codec (G-97).

**Predictions.**
- Forced KL: XP > XΩ, predicted share of F above 0.53 (T). The size is unknown; measure the test in §3 first.
- Accuracy against the incumbent's 83.8 (`facts.md:2`): unknown. Measure it only if XP passes.

**What retires it:**
- the §3 kill condition; or
- passing forced KL but showing no paired accuracy gain over HX1017 + quad on MATH + Zebra at the same bytes. That would repeat Q9's pattern (`facts.md:11`).

**Simplest control** that gives the same gain if lifetime is not the cause: XΩL (a better-estimated Ω). A second control is raw-row 2609.30950 widths with ρ restored at the same head bytes. That one separates rotation from mixed-width-within-head.

**Nearest published method by decision:** 2609.30950 (row widths from a Gramian). The difference in one sentence: this rule keeps the read weight that 2609.30950 drops, uses the full erase coupling that it makes diagonal, and allocates in the Gramian's eigenbasis instead of raw rows.

**Relation to tried.md.** Not G-0172: that kept a fixed rank and a ring of recent writes. This keeps every row and only redistributes widths inside each head. It also differs from irl1/lup1, which used C_w as a *head* price only: here the Gramian's *directions* set the layout inside a head.
