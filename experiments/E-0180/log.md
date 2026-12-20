# E-0180 (lab investigation)
- Question: Is subtraction alone enough? Golden-ratio Weyl dither (arXiv 2609.39185 phase) made subtractive vs quad vs nearest at HX1017 widths: accuracy and cap rate on live generation
- Goal line: G-80: per-head state width under the deployed quad/PW codec beats published state methods at equal measured memory
- Budget: 8 GPU-h
- Opened: 2026-12-21 01:05

## Notebook
- 2026-12-21 01:05 review v1 started on plan.md (Codex astra low)
- 2026-12-21 01:06 review v1 answered: 1 taken: E-0175 published Weyl rows (same manifests, seed) are the primary paired control; report weylsd-weyl and weylsd-quad. 2 taken: reuse DM=5 encoder/phase verbatim, change only reconstruction; encoded-index equality vs DM=5 on identical inputs first. 3 taken: replay implements the published phase explicitly (no default-to-iid branch); the E-0170 divergent weyl row is cited as context only. 4 taken: success = weylsd closes most of the quad gap over weyl (challenges the phase explanation); failure supports keeping quad without proving drift; no G-80 width claim. 5 taken: quad reference = E-0178 HX1017 quad PoC rows for MATH 200 where settings match; nearest only if comparability verified, else claim dropped.
- 2026-12-21 01:09 Consult 1221-0130-ditherlit + PI scalar check: linear subtractive phase gives a constant re-encode residual (+0.373/-0.373 per write, sign follows slope; derived 0.382); quad RMS 10.2 vs iid 18.4 at 4096 writes (ideal scalar, no clip). Owed: capture-level +alpha/-alpha sign-flip test and a first-phase-matched quad-vs-iid control (Codex). Claim scope for quad: regenerated subtractive dither with quadratic phase on re-encoded GDN state; subtractive dither in feedback control is prior art.
