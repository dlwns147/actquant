# Decision: areas of the next scout batch (state mixed-precision modeling, G-80/G-81)

Codex picks the areas itself from the frontier (no options given).

New input since the last batch (1218-areas2; batches ChTN and pOCl):
- User G-81: the short-term target is a STATE mixed-precision cost model that beats the latest best published state modeling
  (GGA+PW, PACE, STEP, LoReS); KV model second; joint split after. User D-138: experiments only when the modeling needs them.
- srp1 (replay / re-injection state price): closed, valid but no plan-level divergence from Eq. 8 (E-0139 p4 contrast +1.30e-5, 24/24).
- stb1 (ex-ante low-width blow-up criterion): closing negative. Feature-region intervals 2.8x too wide (E-0143 p1); windowed
  transition-norm bound K_T >= 111 > sqrt(99) on all 6 cells (E-0143 p2); a last cause analysis (process/notes/1218-stb1cause) runs.
- E-0142: fp32 state continuation from 4K +29.9 points over the carried 7 MB DB7 state; a few 2-bit heads blow up (3,824x norm).
- E-0140: backward-free state pricing retired; E-0141: low-rank + ring codec rejected; 16K Eq. 8 retired (-18.75).
- Best state pricing in use: 2K Eq. 8 gradient (the published method's own score); we have no state model of our own that beats it.
- Lines in flight: 1 (the stb1 cause note) vs 8 idle gs15 GPU lanes.
