# E-0145 — K3 native exchange margin M_K1 for L1 h25 / L12 h6 (2↔3 bit), C-0174 deciding measurement

status: done (probe p1)

## Answer
**Not decided: M_K1's 95 % interval spans 0 on both draws, so C-0174 stays PARK** (the brief's "in between" branch; no further run). The point estimates are positive (s0 +0.094, s1 +0.669, Eq. 8 units) but the paired SE is 0.139 (s0) and 0.526 (s1), against 0.00107 / 0.00139 needed to call a ±gap. The cause is the quantity itself: with real K3 writes open, any injection (even 1e-3 of the residual) flips codes and gives a finite response about 100× the linear OP price, with heavy tails.

## Against the Prediction
| Item | Predicted | Measured | |
|---|---|---|---|
| Rival (Eq. 8 holds at K3): M_K1 > 0 both draws, T not reversing | M_K1 ≈ +0.0021 / +0.0028 | +0.094 ± 0.139 / +0.669 ± 0.526; interval spans 0 (s1 window-bootstrap [+0.024, +1.805] excludes 0, normal interval does not) | sign same, size 40–240× larger, **not resolved** |
| Candidate K2: M_K1 < 0 on a draw, interval excluding 0 | M_K1 < 0 | not observed | **differs from K2** (but not excluded at this SE) |
| SE ≤ 0.00107 / 0.00139 | needed | 0.139 / 0.526 | **missed** (130× / 380×) |

## Per draw
| | s0 | s1 |
|---|---|---|
| M_K1 ± SE | +0.0940 ± 0.1391 | +0.6689 ± 0.5257 |
| M_OP stored (E-0144) | 0.0021308 | 0.0027723 |
| T = M_OP − M_K1 | −0.092 ± 0.139 | −0.666 ± 0.526 |
| median window M_K1 | −0.022 | +0.057 |
| top-3 windows' share of Σ|M| | 56 % | 83 % |

## Checks
- A2: kvk3's rule j < 128⌊(p−128)/128⌋ equals the engine decode path (`kv_fq` mode 0 before attention; group `s//128−2` coded at `s%128==0`). CHARTER 3b's "until the group completes" is shorthand; the engine codes one group later. The `Stop if` does not apply. Prompt-chunk reads (raw bf16 in the engine) are not modeled, as in E-0144.
- Null: zero injection gives dL = 0 exactly and repeated runs are bit-equal. With K3 off the response is linear in ε (ratio 1.03 at ε = 1), so the harness is right; with K3 on it is not (|dL| ≈ 0.09 at ε = 1e-3).
- A3 (CPU): S = 0 (donor residual = snapshot residual); Σσ O = −0.004 ± 0.005 / +0.012 ± 0.008; Σσ N = +0.100 ± 0.140 / +0.646 ± 0.513. The finite K3 response is essentially the whole gap to OP; the diagonal-vs-scalar mismatch is small.
- BF16 model runs were unusable (rounding noise alone gives |dL| ~ 0.3–3); results use an fp32 model with bf16 KV storage.

## Limits
Two heads, two draws, 48 snapshots × 32 windows each; the signed M_K1 is a heavy-tailed mean (L1 cells: median |dL| 0.23, 99th percentile 8). It does not measure deployment accuracy. A5 (two-head residual) was not run.

## p2 (records-only check)
**Absent.** The saved p1 rows hold `win, t, layer, head, width, dL, lin, op, eta2, do2` only: paired dL and OP linear responses exist for every window and cell (including top-3 windows s0: 31, 22, 7; s1: 25, 30, 26), but no K3-read clamp flag, code-flip count or decoded-payload hash exists anywhere. No certified bound of the K3 correction against 0.002131 / 0.002772 can be computed, so the exchange stays PARK (C-0174). Details (Korean): `results/probes/p2.md`.

## Calls
- 2026-12-18 p1 (Sonnet): `code/`, `results/`, `jobs.jsonl`, `report.md`; about 2.1 GPU-h. Details (Korean): `results/probes/p1.md`.
- 2026-12-18 p2 (Sonnet): records-only, CPU; `results/probes/p2.md`, this section.
