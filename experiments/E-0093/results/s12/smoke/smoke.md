# E-0093 step 12 smoke (engine93sp3 + fake93k3, knap7 = knap5.155)

The setup is the same in all three tries: GPU 5 (RTX PRO 6000), 160 forced tokens, B 1 / 24, 8 test prompts of 70 / 86 / 118 / 348 / 929 / 1350 / 2287 / 3070 tokens. The first three prompts are single MATH-500 problems as they are, at ≤ 128 tokens.

## Unit checks
- **`unit_cpu.json` / `unit_gpu.json`.** Random codes for d ∈ {128, 112, 96, 80, 64, 48, 32, 16} × b ∈ {2, 3, 4, 8}, packed with the bit planes and with the 10-per-word layout, then unpacked.
  - Expected: codes equal to the input, tolerance 0.
  - Actual: all_ok True on CPU and GPU.
  - 3-bit words: K 12 per 128 tokens. V 12 / 11 / 9 / 8 / 6 / 5 / 3 / 2 for d = 128 … 16.

## Tries
1. **E-0093-s12lane:** FAIL (`check_knap_try1.md`). Two bugs in the check, not the engine:
   - The codes-vs-sp2 compare covered whole buffers, and the two engines had different Tmax.
   - The storage compare ran after 160 decode steps of two separate runs. Their decode K / V differ, because the attention arithmetic differs.
   - Fixed: the fake rule is now applied to the same raw K / V the packed run received, and the codes compare is sliced to the quantized region.
2. **E-0093-s12lane2:** FAIL (`check_knap_try2.md`) on one row only. The V exact fraction printed as 0.99999994 while max |diff| = 0.0. That value is a float32 mean over 1.4-3.2 M values. The checker now gates on max |diff| = 0. Re-checked on the same output: PASS. The engine and measurement code did not change.
3. **E-0093-s12lane3:** the full lane re-runs this smoke on the current code before the acceptance (`check_knap.md`).

## Expected vs actual (try 2 output, `knap5.155_summary.json`)

| check | expected | actual | tolerance |
|---|---|---|---|
| masks fake93k3 == engine93sp3 (288 layer-prompts) | equal | equal | exact |
| masks == old rule, prompts > 128 | equal | equal | exact |
| stored K, packed vs fake rule on the same raw K / V, [0, ke) | max abs diff 0 | 0.0 | 0 |
| stored V, packed vs fake rule on the same raw K / V, [0, N-128) | max abs diff 0 | 0.0 | 0 |
| short prompts (deferred mask): layer-prompts with pruning | > 0 | 102 | — |
| codes / scales vs the engine93sp2 10-per-word layout after prefill (180 layer-prompts: K3 140, V3 10) | equal | equal | exact |
| measured packed B/token vs kvlayout sp3 | equal | 19,596 = 19,596 | exact |
| measured sp2 B/token vs kvlayout sp2 | equal | 20,260 = 20,260 | exact |
| raw sink / ring bytes per row vs kvlayout | equal | 38,928,384 = 38,928,384 | exact |
| sp3 / formula (19,480) | ≤ 1.01 | 1.00595 | — |
| B1 vs B24, forced logits | bitwise | bitwise on 8 × 160 steps | exact |
| NaN steps | 0 | 0 | — |
| deferred decisions | 3 at B 1 (one per short test) | 3 at B 1; 23 at B 24 (short tests + short fillers) | — |

## Known-answer contrast
- **The two layouts differ by a known number of bytes.**
  - By kvlayout's breakdown, the bit planes remove the 3-bit word padding: knap7 K 600 B + V 64 B = **664 B / token**.
  - Measured: sp2 20,260 − sp3 19,596 = **664 B / token**. The sign and size match.
  - The ratio to the formula moves from 1.0400 to 1.0060. The remaining 116 B are the partial V scale groups.

## Logits (B 1, forced, 160 steps; packed vs fake, before / from the row's 128th token)
- Max gap 1.5-3.75. Median 0.31-0.63.
- Short prompts before row 128 (no quantization yet; the BF16 kernels differ): max 0.50-0.68.
- Argmax agreement 0.969-1.0. Disagreements are at fake top-1 margins of 0.0-0.5.
- Example (test 0, 70 tokens): "If $a$ and $b$ are the solutions to … $(a - 1)(b - 1)$?" The fake output begins "<think>\nOkay, so I need to find the value of (a - 1)(b - 1) where a and b are the solutions …". Argmax agreement 1.0, max gap 2.50.

## Code hash
- `find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum`
- try 2: `33aa504a…`
- current (check93sp3 gate fixed): `f275ede584569b3ae1ee976660524b80c2a818f9adf534287391a1fc7101c22c`
