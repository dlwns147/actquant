# E-0091 rev 6 plan (timing only; written 2026-12-10T14:08:47.088234 UTC)

used so far (smoke + lanes) = 0.87 GPU-h; budget for the rest B = 0.9 x (15 - 0.87) = 12.72 GPU-h
P_full (all remaining items, all arms) = 33.47 GPU-h (loads 0.023); f = 0.380

| model | cell | items | timing | rest available N | rest n | sec/item per arm |
|---|---|---|---|---|---|---|
| dense | A | 52 | 8 | 44 | 16 | fp16 21.2, w4kv4 44.6, w4kv2 45.5, knap5.155 45.5, grid5.155 45.5 |
| dense | B | 200 | 8 | 192 | 72 | fp16 46.5, w4kv4 97.6, w4kv2 88.1, knap5.155 97.6, grid5.155 97.6 |
| hybrid | A | 42 | 8 | 34 | 12 | fp 27.8, kv4 35.3, kv2 35.6 |
| hybrid | B | 200 | 8 | 192 | 72 | fp 37.5, kv4 49.9, kv2 48.5 |

projected rest at n = 12.52 GPU-h; unit timeouts (s): {'dense:fp16': 6447, 'dense:w4kv4': 12528, 'dense:w4kv2': 11523, 'dense:knap5.155': 12551, 'dense:grid5.155': 12551, 'hybrid:fp': 5451, 'hybrid:kv4': 6939, 'hybrid:kv2': 6797}
missing timing (filled with the slowest arm): []
assumed (not measured in rev 6): [('dense', 'A', 'knap5.155', 'max(w4kv4,w4kv2)'), ('dense', 'A', 'grid5.155', 'max(w4kv4,w4kv2)'), ('dense', 'B', 'knap5.155', 'max(w4kv4,w4kv2)'), ('dense', 'B', 'grid5.155', 'max(w4kv4,w4kv2)'), ('hybrid', 'A', 'fp', 'r5 discarded timing'), ('hybrid', 'B', 'fp', 'r5 discarded timing'), ('hybrid', 'A', 'kv2', 'r5 discarded timing'), ('hybrid', 'B', 'kv2', 'r5 discarded timing'), ('hybrid', 'A', 'kv4', 'r5 discarded timing'), ('hybrid', 'B', 'kv4', 'r5 discarded timing')]
