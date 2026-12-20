# E-0181 (lab investigation)
- Question: Can the quad dither kernel be made cheap (target <= +10 % state-kernel time over rtn) first bit-identically, then with a cheaper phase that keeps quad's accuracy?
- Goal line: G-97: codec may change if hardware-friendly; D-154 packed engine >= 6k tok/s
- Budget: 6 GPU-h
- Opened: 2026-12-21 01:05

## Notebook
- 2026-12-21 01:05 review v1 started on plan.md (Codex astra low)
- 2026-12-21 01:06 review v1 answered: 1 taken: psi-reuse variant dropped; rebase on E-0171 retained kernel (gdn126s_final). 2 taken: hoist per row (TT+r), mixed-counter rows in equality tests. 3 taken: first investigate E-0171 psi-table output discrepancy; if made bit-identical, no accuracy rerun; else replay gate + PoC. 4 taken: equality gate = full outputs, codes, aux, queue digests + synthetic inputs. 5 taken: baseline = E-0171 warm sustained rtn/quad 4,679/3,795 tok/s; report kernel target and 6k tok/s deployment gate separately, with bytes (table 100.7 MB global) and ops. 6 taken: Step B rule frozen: on E-0178 200 MATH seed 162001 paired vs quad rows, reject if loss lower bound < -2.5 pp or point < -2 pp; accept as quality-preserving if 95% CI within [-2.5, +inf).
- 2026-12-21 01:08 2026-12-20 16:08 executor start: gs15 GPU 1 (all 8 GPUs idle at start). Plan: copy E-0171 tree to /SSD/actquant_rloop/E-0181 (paths sed), hypothesis for psi-table 1-ulp: table load changes the layout/order of tl.sum(k*x) reductions; check ttgir layouts.
