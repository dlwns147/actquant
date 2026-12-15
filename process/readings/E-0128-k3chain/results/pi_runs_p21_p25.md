# PI runs after p18 (numbers only; MATH p12 items fresh120_p12, 120 items, paired per item over seeds; W4 AWQ model; uncapped memory, gen cap 16384)
Arms: D = K3 KV (KIVI g128) + per-head DP state (E-0118 gradient Eq.8 cost); G = K3 KV + GGA+PW rule state (E-0136; G20 = local extension beyond paper range); PKG = PM-KVQ progressive KV + G state; MX = mixed per-layer K/V widths (KV-only DP on p9 chunked-JSD costs, same KV bytes as K3: L0V2 L3K4 L4K4 L5V2, rest 3) with the D state plan; DK12/DK15 = K3 + DP state at G12/G15 bytes.
| comparison | seeds | acc A vs B (%) | diff pt ± paired SE |
|---|---|---|---|
| D82 − PKG82 | 4 | 75.8 vs 69.8 | +6.0 ± 1.7 |
| D93 − PKG93 | 4 | 78.8 vs 69.4 | +9.4 ± 2.0 |
| MX93 − D93 (same state plan, same KV bytes) | 4 | 77.7 vs 78.8 | −1.0 ± 1.6 |
| MX82 − D82 (same state plan, same KV bytes) | 4 | 76.9 vs 75.8 | +1.0 ± 1.6 |
| uniform-K3 via MIX path − D93 | 2 | 78.8 vs 78.8 | 0.0 (bitwise) |
| DK12 − G12 | 4 | 77.3 vs 77.1 | +0.2 ± 1.5 |
| DK15 − G15 | 4 | 75.8 vs 76.2 | −0.4 ± 1.9 |
State-bytes curve at K3, 4 seeds: G 72.3 / 77.1 / 76.2 / 74.2 and D 75.8 / 77.3 / 75.8 / 78.8 at state 9 / 12 / 15 / 20 MB. K4 + 7 MB state 42.1 vs K3 + 7 MB 39.4 (+2.7 ± 1.9); K3 + 20 MB state vs K4 + 7 MB state at equal memory: +36.7 ± 3.4.
p25 (unit JSD costs, chunked-128, original bf16 teacher, 40 traces): harness deterministic (base-vs-base 0.0). Student W16 (bf16) vs W4: paired SE of unit costs 4-8x smaller with W16 (state 8-bit group 7.7e-7 vs 4.3e-6); W4-student state units at 16/8/6 bit mostly within 2 SE, many negative; Spearman(W16, W4) over 36 units = 0.82 (bin 0-2K).
Note: the p12 joint plans (J) used KV chunked-JSD costs + state gradient costs x fitted alpha 4.6e-4.
