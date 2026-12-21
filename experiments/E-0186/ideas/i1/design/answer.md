I have no idea to put forward yet. The evidence supports one specific measurement, which I'd add to the E-0186 harness before building anything.

**Closed to this angle:** every existing method and failed attempt picks the bits per head (GGA+PW, PACE, STEP, HX1017, DB7) or the rounding mode (`tried.md:10`, `:37`). E-0185 added a third choice: which subspace of a write's residual to correct (X, V, R).

## 1. Evidence

**Our records (E-0185, Qwen3.5-4B GatedDeltaNet (GDN), W4 + K3 + quad):**
- Removing the residual along the top 8 of 128 future-read directions (3.2 % of its energy) recovers 0.0178 of 0.0205 windowed KL, which is 87 % of removing all of it. Random directions give −0.0013, and directions that are never read give −0.0000 (`E-0185/results/finding_exp1.md:14-23`).
- The guess you can make at write time, the span of the last 64 queries (V), gives nothing: V−R +0.0001. In layers 20-23 it is harmful (−0.0043), and on the struct stratum too (−0.0054) (`:39-41`, `:61-64`).
- Correction is needed at many writes, not just one: X_W−X_1 = +0.0183 (`:31`).
- No price set at write time ranks the E-0184 equal-byte exchanges correctly (`:93-111`).
- Nothing in the records explains why the recent-query span fails.

**Published:**
- **GDN update** ([2412.06464 Eq. 10](https://arxiv.org/html/2412.06464v3)): `S_t = S_{t−1}(α_t(I − β_t k_t k_tᵀ)) + β_t v_t k_tᵀ`.
- **Mamba-2 update** (same paper, §2.1): `S_t = α_t S_{t−1} + v_t k_tᵀ`. The decay is a scalar and nothing is erased along the key.
- **Error flow that follows (my derivation from Eq. 10):** a stored rounding error E becomes `α E (I − β k kᵀ)` at the next write. In GDN, error along recently written keys is erased by a factor (1−β). In Mamba-2, every direction decays at the same rate α.
- **Read vectors in Mamba-2 are shared across heads.** [BASS, 2610.36617 §3](https://arxiv.org/html/2610.36617) says B and C are shared within a group. The configs give:
  - [Nemotron-Nano-9B-v2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/raw/main/config.json): 128 heads, 8 groups, N=128, head_dim 80.
  - [Falcon-H1-7B](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct/raw/main/config.json): 24 heads, 1 group, N=256.
  - So the read subspace belongs to a group of 16 or 24 heads, not to a single head.
- **Mamba-2 state shape.** BASS Table 1 (pure Mamba-2, 130M-2.7B, fp32, WikiText-2) reports a median effective rank per head of 1.16-1.33. The leading direction carries 87-93 % of the energy and lines up with the mean write (|cos| 0.88-0.95). BASS keeps the balanced write×read subspace (Gramians from B_t and C_t), not the top-energy directions. It has not been tested on hybrids or under quantization.
- **GDN head regimes.** [2602.02195](https://arxiv.org/html/2602.02195v1) finds two kinds of heads in Qwen3-Next: high-rank and low-rank. Pruning the low-rank heads collapses NIAH from 93.8 to 46.9 (Table 1). It does not measure which directions the queries read.

## 2. Gap

**Question:** why does the future-read subspace carry the damage while the span of recent reads does not, and is that tied to the delta rule's erase?

**Why it is open:** E-0185 measured the concentration but did not test any cause. No published work measures how read directions concentrate under state quantization, on either architecture.

**Why it matters for the goal sentence:** a "theory-grounded" width cost needs to know whether the read-direction term comes from the update rule or holds for any linear recurrence. If it comes from the update rule, a price derived on GDN does not carry over to Mamba-2, and an estimate built on the erase can be computed at write time. That second point is the missing piece in E-0185.

**Gain:**
- The measured upper bound on GDN is 0.0178 windowed KL, against a random-arm CI half-width of about 0.002 and an engine floor of 0.0066 (`finding_exp1.md:20,25`).
- The gain in accuracy is unknown.
- On Mamba-2 the gain is unknown. Measuring it is what E-0186 is for.

## 3. Hypothesis

**H-erase (mine).** In GDN, rounding error along keys written since the store is erased at each write by (1−β). Error that survives to be read therefore sits in directions that are read later but were not recently written. Recent queries overlap recent keys, which are already being cleaned. So V removes error the recurrence would have erased anyway, and gains nothing.

Predictions:
- **GDN:**
  - The fraction of residual error energy inside the span of the last 64 keys, divided by the same fraction for a random subspace of equal dimension, is clearly below 1 (depletion ratio ρ_k < 0.7).
  - The oracle top-8 directions overlap the recent-key span less than random directions do.
- **Mamba-2:**
  - ρ_k ≈ 1, because nothing is erased.
  - The group's recent-C span (V) recovers at least half of the oracle effect (V−R ≥ 0.5·(X−R)).
  - Within a group, every head has the same rank for 80 % read energy, because the read subspace belongs to the group.

**Rival (generic content switching).** In long reasoning, future reads move to new subspaces whatever the update rule is. That alone makes reads concentrated and makes recent reads a poor predictor. It predicts V fails on Mamba-2 too (V−R ≈ 0), and ρ_k ≈ 1 on GDN.

**Cheapest test that separates them.** Add three things to the E-0186 harness:
1. For each head and each write in the window, ρ_k: the share of residual energy in the span of the last 64 k (GDN) or B (Mamba-2), divided by 64/N.
2. A V arm on each Mamba-2 model, built from the group's last 64 C vectors, energy-matched to X and R as in E-0185.
3. An arm K⊥: the top-8 future-read directions after projecting out the recent-key span. This is still an oracle, but it is the part H-erase says carries the damage.

The GDN reference has to rerun X, R and V in the same simplified harness (bf16, RTN every token), because E-0185 used W4 + K3 + quad.

**What kills H-erase:**
- On GDN, ρ_k ≥ 0.9 with a CI that excludes 0.7; **or**
- On Mamba-2, V−R is within noise of 0 while X−R stays resolved (the rival's pattern); **or**
- On GDN, K⊥ recovers less than 0.7 of X.

Cost: projections and one more energy-matched arm per window on traces the harness already runs, so a few percent on top of E-0186.

This does not explain why V is harmful in layers 20-23. H-erase predicts V does nothing there, not damage. That stays open; the cross term flagged at `finding_exp1.md:46-50` is a candidate.

## 4. Idea

None for now. An idea is allowed only with a concrete case from the records where the existing method chooses x and the new one chooses y. The records do not store keys per write, so I can't build that case.

If the test supports H-erase on GDN, the next step would be a change to what is stored, not to the width. Each head's state would be stored in a basis that tracks the span of recent keys. That span is cheap to store, since the delta rule will erase error there. The bytes saved would go to its complement, at equal bytes per head. The width per head would stay HX1017's.

It is the nearest relative of [BASS](https://arxiv.org/html/2610.36617), which keeps a fixed basis from calibration Gramians. The difference: the basis would follow the erase online, rather than being fixed offline. It would also be close to closed idea G-0172 (fixed key basis plus a ring of recent off-subspace writes; `tried.md:13`). E-0141 found slow heads want permanent rank. What would be new is ranking directions by whether the delta rule erases them, not by how recent they are. Whether the per-step basis update is hardware-friendly (a rank-64 projection per head per token) would need to be measured against D-151's 6,000 tok/s.

Sources:
- [Gated Delta Networks, arXiv 2412.06464 (HTML v3)](https://arxiv.org/html/2412.06464v3)
- [BASS: Balanced State Subspaces for Mamba-2 State Compression, arXiv 2610.36617](https://arxiv.org/html/2610.36617)
- [State Rank Dynamics in Linear Attention LLMs, arXiv 2602.02195](https://arxiv.org/html/2602.02195v1)
- [NVIDIA-Nemotron-Nano-9B-v2 config](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/raw/main/config.json)
- [Falcon-H1-7B-Instruct config](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct/raw/main/config.json)
