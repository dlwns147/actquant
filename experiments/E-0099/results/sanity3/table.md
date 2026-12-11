| model | GPU | arm | attn | max-B | B1 = max-B | Tmax 4,096 = 34,816 | B1 = B8 (34,816) | Tmax 34,816 = long-input Tmax | B1 = B8 | items ended before 1,024 | peak GiB | min | stored K/V vs oracle (2 items) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | a100 | fp | sdpa | 13 | 8/8 | 8/8 | 8/8 | TL40960: 8/8 | 8/8 | 0 | 77.5 | 10 | - |
| dense | a100 | kv2 | sdpa | 64 | 8/8 | 8/8 | 8/8 | TL40960: 8/8 | 8/8 | 0 | 63.5 | 7 | K maxabs 0.0, V maxabs 0.1015625 (V exact min 0.999712), masks equal True |
| dense | a100 | kv3 | sdpa | 32 | 8/8 | 8/8 | 8/8 | TL40960: 8/8 | 8/8 | 0 | 63.4 | 7 | - |
| dense | a100 | kv4 | sdpa | 32 | 8/8 | 8/8 | 8/8 | OOM at TL40960 | 8/8 | 0 | 78.2 | 6 | K maxabs 0.0, V maxabs 0.19921875 (V exact min 0.999712), masks equal True |
| hybrid | rtx | fp | sdpa | 64 | 8/8 | 8/8 | 8/8 | TL65536: 8/8 | 8/8 | 0 | 79.2 | 6 | - |
| hybrid | rtx | kv2 | sdpa | 128 | 8/8 | 8/8 | 8/8 | TL65536: 8/8 | 8/8 | 0 | 35.2 | 12 | K/V rows differing: 0/0 (2 items x 8 attn layers) |
| hybrid | rtx | kv3 | sdpa | 128 | 8/8 | 8/8 | 8/8 | TL65536: 8/8 | 8/8 | 0 | 43.7 | 24 | - |
| hybrid | rtx | kv4 | sdpa | 128 | 8/8 | 8/8 | 8/8 | TL65536: 8/8 | 8/8 | 0 | 52.2 | 14 | K/V rows differing: 0/0 (2 items x 8 attn layers) |
