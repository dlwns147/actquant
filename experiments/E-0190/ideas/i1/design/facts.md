# Facts for the ideas round (2026-12-22)
Incumbent: HX1017 + quad, Qwen3.5-4B, W4, KV K3 g128, 6,997,856 B: accuracy 83.8 on 634 long-output items, exact state 92.4. One width per 128 x 128 head.
Measured deficit: error that keeps arriving at each state write lengthens Zebra answers (E-0187 6b +1,422 [1,091, 1,743] tokens, 6c +630 [458, 798] when stopped late).
What the direction results say
- E-0185: removing 3.2 % of residual energy in the 8 most-read key-side directions of the next 64 reads recovers 87 % (MATH) / 97 % (JSON) of forced KL; unread directions 0. Needs the future.
- Fixed calibrated bases capture 79-83 % of future read energy, oracle 95 % (E-0185 stab185, rank 8 of 128, isotropic).
- E-0188 stage 1, equal removed energy: predicted read covariance (calibration + last 64 queries) 53 / 46 % of the full effect, oracle 83 / 79 %, last 64 queries alone harmful. These arms keep a dense correction: not a budgeted method.
- E-0188 step 2: a sidecar of 520 B per head paid for by narrower heads lost (gain 0.014, donor damage 0.021 KL). Bytes added on top of a plan do not pay; the bits must be re-placed.
What failed near this
- Discarding directions: E-0134, fixed basis rank 44 of 128, MATH 36.7 vs 80.0 % (web-text calibration, with KV eviction in the setup); short NLL (+0.016) did not predict it.
- Q9 (commit every 9 writes) halved forced KL, accuracy no better. E-0187 M0: writing only the increment on a held grid 1.57 x (nearest) and > 1,000 x (stochastic) read error; dropped.
- Forced KL and read error have not predicted accuracy or length: the verdict is long generation at equal bytes.
Nearest published work
- LinQuant 2610.39418: key-side rotation is an exact GDN invariance; random signed Hadamard + diagonal scale, INT8 state; spreads energy, no bits per row.
- STEPQuant 2609.38169: calibrated importance per RAW key row, used for scales. 2609.30950: diagonal Gramian for bits.
- SPARE 2611.07552: fixed key-side projection per head, rows discarded; QA answers up to 48 tokens. BASS 2610.36617 (Mamba-2, balanced basis, truncation).
- KV cache: KVTC 2511.01815 (PCA + DP bits), AATC 2608.14191 (whitening + reverse water-filling), NOVA-KV 2608.04074 (query second-moment key transform + VQ). All write once; none on a state that is re-encoded every token.
- 2612.02307: shared VALUE basis + residual. 2611.38968: joint KV + state, uniform state widths, error feedback.
So neither the rotation nor transform coding is new; "calibrated read basis + different widths per rotated row group on a rewritten state" was not found in these (several read only in part).
Open and decisive
1. Is read importance already concentrated on a few RAW rows? Then rotation adds nothing to STEPQuant-style rows.
2. Theory: per-write error weighted by the read covariance, source variance per rotated row, Kronecker with value side; orthogonal or not (NOVA-KV: optimal is not orthogonal); how the delta-rule erase and accumulation change the KV answer.
3. Rotation can spread the state energy of peaky rows and worsen 2-bit scales; group scales per rotated row group cost bytes.
4. Kernel: fixed row groups; rotation by 8 Householder reflections (about 4k multiplies, 2 KB per key head, shared by requests) or a full 128 x 128 matrix.
