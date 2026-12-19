# Forced-trace check of subtractive dither (written 2026-12-20 01:27, before the first run)
Not a verdict, no benchmark accuracy. Both reviewers (Codex, Claude; blind) asked for this same check.
Inputs: the two captures of E-0169 p1 (4 ZebraLogic development traces `cap_a.pt`; 4 DeepScaleR traces `cap_c24.pt`), plan DB7, 24 layers, T = 512, exact fp32 reference state.
Change: only rounding and reconstruction of width-2 heads. The unchanged fit gives rf, c; levels are -3, -1, 1, 3 (spacing 2 in z): z = clamp(level nearest to U/(rf c) + 2d), decoded = rf c clamp(z - 2d, -3, 3), d in [-1/2, 1/2).
Arms: rtn (d = 0; must equal the fit bit for bit), fixed (d per element, constant in time), weyl (frac(t phi + psi) - 1/2, Gemini's rule), iid (fresh uniform, Codex's repair), quad (frac(t^2 phi + t psi) - 1/2, Claude's repair).
Statistic: squared error of the logical state (tile + queue) over width-2 heads / squared norm of the exact state, at t = 63, 127, 255, 511. Also the mean signed error in units of the step.
Rule: an arm advances when it is >= 20 % below rtn at t = 255 and t = 511 on both captures (Claude's bar; it implies Codex's 10 % at 511). 10-20 % = the reviewers differ, reported as open. Otherwise dithering is closed for this codec.
