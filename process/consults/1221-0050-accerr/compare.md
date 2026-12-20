# Compare: PI (1221-0050-accerr_pi.md) vs Codex (answer.md), 2026-12-21 01:0x
Agreed
- Accumulation is gradient-free: linear-recurrence noise gain P_t = F P F^T + Q (scalar: sigma^2/(1-a^2), periodic write: 1-a^{2p});
  nearest prior PACE (periodic rounding), STEP (lifetime/row impact). Magnitude alone is not a quality cost (flat 38/63, B1).
- Harm needs a separate forward measurement: restore/width-swap effects or finite differences (eps->0 gives (g.d)^2 = C2/C5).
- Dither: deployed path is quad, so price 2 bit under quad and measure a NEW truth under quad; dither removes coherent bias
  accumulation (m(1-a^n)/(1-a)) but can raise instantaneous MSE. Strongest failure: non-additive head effects in sampled generation.
Differs (taken from Codex)
- PI's first pick (G_h x H_h from group-restore regression) is not identifiable on 768 heads x widths with few masks. First test =
  ~6 fixed equal-byte plans around HX1017+quad (single and combined swaps, chosen where gradient-free candidates and Eq. 8 disagree,
  forecasts frozen), fresh non-benchmark 200 items x 1 seed, cap 16,384, quad only; count missing exit AND required-structure loss
  (JSON prompts with per-request keys); combined arm tests additivity (dY_{A+B} vs dY_A + dY_B). ~3 GPU-h; unresolved -> 512 x 2 seeds (~15).
- Cheap step first: codec residual statistics, quad vs nearest (mean, variance, lag correlation, clipping rate) from packed writeback,
  and noise-gain from stored gates: 0 GPU-h if residuals are stored, else one ~4 GPU-h replay.
Codex corrections accepted: C2 49 vs 47 compares different panels; the 63 pairs share 16 plans (not independent); V7 and BF16 (logged).
Open: whether the noise-gain cost is a candidate or only a diagnostic (Codex: diagnostic/comparator until it predicts the new truth).
