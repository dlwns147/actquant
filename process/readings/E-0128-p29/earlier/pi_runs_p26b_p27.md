# E-0128 p26 Part B and p27 (numbers only; PI runs and analysis)
Deployment: Qwen3.5-4B W4 AWQ, MATH p12 dev items (120), paired over items (seed-mean per item, SE over 120 items), accuracy %.
Arms (state 96 groups of 8 heads unless "per head"; K3 = uniform KIVI g128 3-bit KV):
- D82: K3 + state DP from gradient (Eq. 8) costs PER HEAD (768 units), 9.08 MB. DW82: K3 + state DP from one-score W16 teacher-forced JSD unit costs, 96 groups, 9.08 MB. DG82: K3 + state DP from gradient costs POOLED to the same 96 groups (sum of 8 heads), 9.08 MB.
- J72 / JW72 / JG72: same KV plan (one-score JSD joint plan), state 9.16 MB from per-head gradient / 96-group JSD / 96-group pooled gradient.
## Part B: whole-plan JSD vs original bf16 teacher (per-item mean per-token JSD, paired)
Teacher-forced on 120 cost traces: JW72 − J72 −1.20e-5±2.1e-6 (W16 student; J72 1.11e-3), −8.0e-6±4.7e-6 (W4 student); DW82 − D82 −1.25e-5±1.5e-6 (W16; D82 4.63e-4), −1.34e-5±4.5e-6 (W4). Same sign in all length bins 0-2K/2-4K/4-8K/8-16K (W16 DW82−D82: −4.4e-6±2.0e-6, −9.1e-6±2.6e-6, −1.9e-5±2.3e-6, −2.2e-5±2.6e-6).
On-policy (each plan's own W4 generations on 30 fresh items, then teacher-forced on that text; texts differ between plans): DW82 − D82 +2.3e-4±1.5e-4 (W4), +1.7e-5±1.4e-5 (W16); JW72 − J72 +9e-6±1.4e-4 (W4), −3e-6±3.5e-5 (W16).
## Accuracy
| contrast | seeds | A | B | A−B |
|---|---|---|---|---|
| DW82 − D82 | 6 | 73.6 | 77.5 | −3.9±1.5 |
| JW72 − J72 | 6 | 67.5 | 71.5 | −4.0±1.6 |
| DG82 − DW82 | 6 | 79.3 | 73.6 | +5.7±1.4 |
| DG82 − D82 | 6 | 79.3 | 77.5 | +1.8±1.3 (seeds 0-3: +4.6±1.8; seeds 4,5: −3.8±2.4) |
| JG72 − JW72 | 6 | 74.9 | 67.5 | +7.4±1.7 |
| JG72 − J72 | 6 | 74.9 | 71.5 | +3.3±1.5 |
| DG82 − JW82 (joint JSD plan K3x15+V2, 10.2 MB state) | 6 | 79.3 | 78.6 | +0.7±1.3 |
| DG82 − D93 (93 MB) | 6 vs 4 | 79.3 | 78.8 | +0.6±1.4 |
| DG82 − G82 (GGA+PW rule) | 6 vs 4 | 79.3 | 72.3 | +7.0±1.7 |
Plan diff (exec_p26 step 5): ~230/768 heads differ per JSD-vs-gradient pair; JSD plans narrow 92-97 heads the gradient rates sensitive (GDN layers 0, 2, 4) and widen 135-138; group-rank Spearman of the two cost tables 0.87-0.94 at 2-4 bits, 0.14-0.44 at 8-16 bits.
