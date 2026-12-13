# E-0118 — accuracy-vs-cap curve of the existing joint KV x state policies (D-094 baseline at every cap)

- Id: E-0118
- Gap: D-094 asks for KV and state re-optimized online as output grows under a FAMILY of per-sequence caps; every policy contest so far (E-0110 at 100/125/150 MB on 271 items, E-0111 at 144.83 MB only) leaves unknown which policy is best at each cap on one item set, so no method target per cap exists (scouts/261213-19xx-budget-considerations/codex.md item "baselines at every cap").
- Parent: E-0111 (one cap, 1086 pm items; verdict unreviewed, Q-048), E-0110 (3 caps, 271 items, different set), E-0117 (joint online score retired, Q-049: separable scoring on the joint action set stands). This run is the per-cap baseline the D-094 method must beat; it adds no new mechanism.
- Premises: E-0111 per-sequence reservation accounting (code/reservation.json, bytes116.Ledger) — unreviewed (Q-048), re-derived here per cap by the same ledger; E-0115 paired SE ~0.6-0.8 pt at 1086 items x 3 seeds (done, audited by E-0116 review 1); vLLM 0.35 fake quant runner vllm111 / vllm113 (E-0111 / E-0113 smoke: evict-nothing KV3 bit-exact vs E-0111).
- Author: claude (E-0118 even, kit e9e57d9; reviewer codex)
- Gate objections: none (non-gated baseline run)
- Strongest comparator: PM-KVQ-style progressive KV (PK, fp32 state) — E-0111's co-best arm — and SnapKV-D eviction + KIVI-quantized retained KV (BreadthKV-style b3, E-0113 / E-0115 calibration b_cal = 3); both run here at every cap.
- Published reference numbers: none reproduced at these caps (BreadthKV 2610.05685 reports Qwen3-8B MATH500 +17.4 / +11.6 over SnapKV-D at 512 / 1024 entries; dense model, entry budgets, not bytes); superiority over published numbers stays unresolved.
- Gate lines: none
- Suite: v1 long-output MATH at cap 16K output; long input not run here (E-0108: long input insensitive across these cells).
- Estimand: per cap M in {80, 110, 144.83, 200} MB, natural-finish accuracy of each policy on the same 1086 pm items (seed 0), and the pairwise paired differences vs PK.
- Hypothesis: the best policy changes with the cap: at 80 MB (KV binding early) state compression (K2S5) or eviction (b3) beats PK; at 200 MB fp32 state + KV3/KV4 (PK ~ LS) wins; E-0108's static-cell crossover (K2S5 <= 80, K3S5 60-150, fp32 >= 150-200) predicts this ordering.
- Rival mechanism: PK dominates every cap (the progressive KV schedule already reallocates as output grows, and state compression never pays per byte — E-0100); prediction: PK - best other >= 0 at all four caps.
- Code change: small (cap list into the existing reservation derivation + job script; no new kernel; vllm111 / vllm113 arms unchanged)
- Inputs: experiments/E-0111/code/{run111b.py, reservation.json, pm111.py, score111b.py}; experiments/E-0113/code/{vllm113.py, run113.py}; experiments/E-0115/results/calib.json; experiments/E-0116/code/bytes116.py; E-0111 pm item list (pool111_math); E-0111 seed-0 rows at 144.83 MB for PK / LS / K3S5 (reused, not re-run).
- Units: item (MATH pm problem), seed 0; one unit = one generation.
- Units per arm: 1086 per cap
- Pairing: paired (same items, seed, sampler across arms and caps)
- Arms (each at each cap, reservation derived by bytes116.Ledger so that peak <= M for every arm):
  1. PK: fp32 state, progressive KV 16->8->4->2 sized to M
  2. LS: KV3, fp32 state until the reservation binds, then GGA+PW
  3. K3S5: static KV3 + GGA+PW (generation stops at L(M))
  4. K2S5: static KV2 + GGA+PW
  5. EV3: fp32 state, SnapKV-D eviction with KIVI 3-bit retained KV, B_b from E-0115 calibration rule
  - Unbudgeted A0 (seed 0, E-0111 screen rows) reported as the ceiling only.
- Runs on: gs15 RTX PRO 6000 (vLLM fake quant); per_unit rows carry ran_on from torch.cuda.get_device_name.
- Scorer: E-0111 score111b.py (natural-finish MATH equivalence); per_unit rows via scripts/score.py.
- Breakdown: cap, arm, A0 output-length bin (<8K, 8-12K, 12-16K), cap-hit flag.
- Recorded: per unit output token count, cap-hit step, final KV bits / evicted count / state codec switch step, correctness, generated text.
- Sanity test: (a) at 144.83 MB the re-derived reservation equals E-0111 reservation.json within 0.1%, and a 50-item rerun of PK reproduces E-0111 seed-0 rows (exact match >= 98% of items: fake-quant vLLM is deterministic at fixed batch); (b) ledger: measured peak <= M for every arm and cap (E-0116 found eviction arms 0.05-2.15% over R: B_b is reduced until the ledger passes, recorded).
- Sample size: one seed, 1086 items; per-seed discordance 0.17-0.25 (E-0111 / E-0116 review data) -> paired SE of a contrast ~1.3-1.5 pt; smallest detectable difference (95%) ~2.8 pt.
- Test: per cap, paired bootstrap 95% CI (10k resamples) of each arm minus PK; Holm over the 4 arms within a cap. "Ranking changes with cap" = some arm X with CI(X - PK) > 0 at one cap and CI(X - PK) < 0 or X - PK <= 0 point at another.
- Threshold basis: 2.8 pt detectable difference at one seed; differences under that are reported as ties.
- Budget: <= 16 GPU-h (15 new arm x cap runs x ~45 min at ~3.5K tok/s + 50-item sanity + ledger); wall clock ~3 h on 6 gs15 GPUs; Slurm RTXPro6000 lanes may take EV3 runs.
- Where: gs15 GPUs free at launch (not 3, 6); Slurm RTXPro6000 pool, jobs aqrl_E0118_*
- Actions: ranking changes with cap -> the D-094 method target is cap-dependent: a gated batch on an online policy that picks the action family (state codec switch / KV precision / eviction) by remaining budget, scored with a horizon that sees state accumulation (Q-049 caveat); PK dominates every cap -> the per-cap policy space is exhausted; the D1 method must raise per-byte representation quality (O-new-3 gap A0 .963 vs PK .736) and the next batch targets the KV representation under PK's schedule.

```predictions
- {role: win, metric: accuracy, group: best_non_PK_at_80MB, vs: PK, direction: above, threshold: 0.028}
- {role: kill, metric: accuracy, group: every_arm_every_cap, vs: PK, direction: below, threshold: 0.0}
```
