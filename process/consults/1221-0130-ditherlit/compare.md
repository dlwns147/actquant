# Compare PI vs Codex, 1221-0130-ditherlit (2026-12-21 02:0x)
Agreed: quad may be named ours with a narrow claim = regenerated subtractive dither with a quadratic (write-count) phase + coordinate hash
for a re-encoded 2-bit GDN state, and its measurements. Known parts: subtractive / regenerated dither (Roberts, Schuchman, Gray-Stockham,
UVeQFed), Weyl equidistribution of n^2 a, Weyl dither on recurrent state (2609.39185, nonsubtractive linear). Mechanism: linear phase
-> constant re-encode residual (+-0.382 Delta) -> drift; quad increments rotate -> cancel; iid -> sqrt(N).
New from Codex: subtractive dither in a quantized FEEDBACK CONTROL loop exists (J-STAGE 2016) -> no "first in feedback" claim; LeapQuant
(SR diverged INT8 replay); fixed phase also diverged in replay though the ideal model gives zero residual -> the derivation does not
explain magnitudes (clamps, rescaling); quad's d_0 = -1/2 for all elements -> a first-phase-matched control is needed vs iid;
cheaper/better-founded phase = Kronecker sequence on the INCREMENT (p_t = {p0 + t s0 + beta t(t-1)/2}); blue noise judged on residual
low-frequency energy; error diffusion ~ low-rank residual buffer.
PI CPU check done (experiments/E-0180/code/scalar_drift180.py, unit grid, no clip, a=1, small updates, 20k elements, 4096 writes):
mean signed error per write lin+ +0.373, lin- -0.373 (sign follows slope, as derived); RMS at 4096: quad 10.2, iid 18.4 (= sqrt(N/12)).
Supports the mechanism in the ideal scalar model only; the capture-level sign-flip test (Codex) is still owed.
