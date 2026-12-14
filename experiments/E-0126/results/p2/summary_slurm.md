## 2026-12-14T23:27:58+09:00 helper126p2: E-0126-p2-s2hp:1782111 E-0126-p2-knownhp:1781995
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|
| known_sbe/K2S5 | 3048 | codes 908/1464860672, aux 1167/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 484 / 24969216, 3.1e-05 | 393002 / 3062890496, 3275 / 186944, 2 | 0 / 0, 0 (0) |
| known_sbe/K3S20 | 3048 | codes 1514/868720640, aux 778/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 231 / 13524992, 6.1e-05 | 259316 / 1739522048, 1636 / 106172, 1 | 20797052 / 79069184, 4.77e-07 (2.57) |
| known_sbe/S20 | 3048 | codes 1514/868720640, aux 778/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 231 / 13524992, 6.1e-05 | 259316 / 1739522048, 1636 / 106172, 1 | 20797052 / 79069184, 4.77e-07 (2.57) |
| known_smax/K2S5 | 3048 | codes 1593/1464860672, aux 1438/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 1274 / 24969216, 6.1e-05 | 431933 / 3062890496, 3873 / 186944, 2 | 0 / 0, 0 (0) |
| known_smax/S20 | 3048 | codes 2892/868720640, aux 1096/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 371 / 13524992, 0.00012 | 319786 / 1739522048, 2990 / 106172, 1 | 20331348 / 79069184, 4.77e-07 (2.57) |
