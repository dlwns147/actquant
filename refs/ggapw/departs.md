# GGA + PW (2610.39931v1) -> arm G (static), state of A, H, I, codec of N
No code released; the StateQuant library (E-0054, methods_ext/gga.py) is written from the paper by others, the engine kernel gdn126s.py by us: ours, not verified against an original.
| difference | who chose it | user knows |
|---|---|---|
| prompt state rounded every 128 tokens (paper B.4: base path, once at the end) | inherited | told 12-31; repaired |
| no 32 FP16 pivot heads | follows the user's 8-bit ceiling | told 12-31 |
| impact factors and gradient from BF16 weights, run on W4 | inherited | told 12-31 |
| menu 2 3 4 6 8 (paper 2 4 6 8) | user 12-2x ("왜 3비트가 없지") | yes |
| mean 6: not recalibrated on a PW trajectory | inherited | told 12-31 20:1x |
| our arm G: matrix rounded once in 9 writes, rivals at every write as published | ours | yes, question 4 |
