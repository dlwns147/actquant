# Result of the forced-trace dither check (2026-12-20 01:33; rule in FROZEN.md, code dith.py)
Relative squared error of the logical state, 2-bit heads (491), DB7, 24 layers, T = 512. No accuracy was read.

| arm | ZebraLogic 63 / 127 / 255 / 511 | DeepScaleR 63 / 127 / 255 / 511 |
|---|---|---|
| rtn (codec as deployed) | 0.316 / 0.428 / 0.518 / 0.568 | 0.315 / 0.447 / 0.515 / 0.616 |
| fixed in time | diverges | diverges |
| weyl (Gemini's rule) | 2.87 / 6.54 / 684 / 2e8 | 2.46 / 5.53 / 1589 / 2e10 |
| iid (Codex's repair) | 0.369 / 0.402 / 0.423 / 0.425 | 0.373 / 0.427 / 0.438 / 0.463 |
| quad (Claude's repair) | 0.318 / 0.366 / 0.391 / 0.403 | 0.331 / 0.386 / 0.405 / 0.434 |

rtn reproduces E-0169 p1's DB7 row exactly (0.568, 0.616).
Against rtn at 255 / 511: quad -24.5 / -29.1 % (Zebra), -21.3 / -29.6 % (DeepScaleR): **passes the frozen bar (>= 20 % at both, both captures)**. iid -18.3 / -25.2 %, -15.0 / -24.9 %: misses 20 % at 255 (between the two reviewers' bars: open). weyl and fixed: closed.
For scale, the dropped rank-1 carry at 511: -8 % and -17 %, at +52 % step time.

Not in the frozen rule, added after the result (DeepScaleR, T = 2,048, layers split by index mod 3; `long?.json`), at 511 / 1023 / 2047:
- layers 0,3,..: rtn 0.515 / 0.554 / 0.605, iid 0.445 / 0.466 / 0.495, quad 0.417 / 0.433 / 0.470
- layers 1,4,..: rtn 0.866 / 5.13 / 27,318, iid 0.472 / 0.493 / 0.519, quad 0.443 / 0.461 / 0.493
- layers 2,5,..: rtn 0.531 / 0.582 / 0.637, iid 0.484 / 0.494 / 0.532, quad 0.454 / 0.460 / 0.507
The rtn blow-up in the second group is a run-away of some head under forced inputs (as the norm drift of E-0157/E-0158/E-0168, where bounding the norm did not raise accuracy).

Limits: forced inputs (the model's own inputs do not react); width-2 heads only; a lower state error has not always meant higher accuracy here (E-0168). The unchanged fit gives the scales; dither only moves rounding and reconstruction. Self-check of the rounding formula against the kernel: 2, 6 and 9 values differ over the sampled steps (ties at a level boundary in fp32), the rtn arm uses the kernel itself. The phase uses a stored random psi in this check; a kernel would compute it from a hash of the coordinates. Throughput not measured.
Cost: 2 runs x 1 min + 3 x 2 min on gs15 GPU 2 (the 2,048-step run shared the GPU with a selector run, which measures no speed).
