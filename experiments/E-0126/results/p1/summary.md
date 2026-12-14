## 2026-12-15T00:13:24+09:00 helper126: E-0126-p1-k2rtx:1781684 E-0126-p1-k3rtx:1781722 E-0126-p1-known:1781710 E-0126-p1-knownhp:1781729 E-0126-p1-b-K2S5-fqfd:1781711 E-0126-p1-b-K2S5-base:1781712 E-0126-p1-b-S20-fqfd:1781713 E-0126-p1-b-K3S20-fqfd:1781714
### results/p1/p1
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|
| known/K2S5 | 3048 | codes 1/1464860672, aux 47/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 0 / 24969216, 0 | 387476 / 3062890496, 3085 / 186944, 2 | 0 / 0, 0 (0) |
| known/K3S20 | 3048 | codes 0/868720640, aux 1/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 0 / 13524992, 0 | 210158 / 1739522048, 1173 / 106172, 1.3 | 20368950 / 79069184, 4.77e-07 (2.57) |
| known/S20 | 3048 | codes 0/868720640, aux 1/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 0 / 13524992, 0 | 210158 / 1739522048, 1173 / 106172, 1.3 | 20368950 / 79069184, 4.77e-07 (2.57) |
| known/S30 | 3048 | codes 0/139411456, aux 0/520452096, qp 0/24969216, qps 0/780288, qv 0/24969216, qvs 0/780288 | 0 / 3121152, 0 | 39248 / 495222784, 238 / 30226, 0.999 | 177948836 / 657522688, 9.54e-07 (7.73) |
| known/S5 | 3048 | codes 1/1464860672, aux 47/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 0 / 24969216, 0 | 387476 / 3062890496, 3085 / 186944, 2 | 0 / 0, 0 (0) |
| known_fq/K2S5 | 3048 | codes 141/1464860672, aux 343/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 1218 / 24969216, 0.00012 | 393309 / 3062890496, 3149 / 186944, 2 | 0 / 0, 0 (0) |
| known_fqfd/K2S5 | 3048 | codes 981/1464860672, aux 744/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 1185 / 24969216, 6.1e-05 | 406734 / 3062890496, 3674 / 186944, 2 | 0 / 0, 0 (0) |
### results/p1/p1h
#### tok/s (512 MATH items, cap 16,384, 600-s window, bar 6,000)
| run | MF | peak GiB | first 3 intervals >= 95 % live (tok/s) | ms / step | window tok/s | prefill s | GPU | conf y |
|---|---|---|---|---|---|---|---|---|

#### codec oracle (test126 known: 2 items x 128 tokens, MF 128)
| dir / arm | GDN calls | bitwise vs engine98x cls1: bytes differing (of) | o differing / max abs | quantized heads: values differing / heads differing / max code steps | fp32 heads: values differing / max abs (ref max) |
|---|---|---|---|---|---|
| known/K2S5 | 3048 | codes 0/1464860672, aux 0/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 0 / 24969216, 0 | 395620 / 3062890496, 3222 / 186944, 2 | 0 / 0, 0 (0) |
| known/K3S20 | 3048 | codes 0/868720640, aux 0/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 0 / 13524992, 0 | 209642 / 1739522048, 1184 / 106172, 2 | 20636815 / 79069184, 4.77e-07 (2.57) |
| known/S20 | 3048 | codes 0/868720640, aux 0/1431893504, qp 0/108199936, qps 0/3381248, qv 0/108199936, qvs 0/3381248 | 0 / 13524992, 0 | 209642 / 1739522048, 1184 / 106172, 2 | 20636815 / 79069184, 4.77e-07 (2.57) |
| known/S30 | 3048 | codes 0/139411456, aux 0/520452096, qp 0/24969216, qps 0/780288, qv 0/24969216, qvs 0/780288 | 0 / 3121152, 0 | 48812 / 495222784, 264 / 30226, 0.999 | 179166015 / 657522688, 1.43e-06 (7.73) |
| known/S5 | 3048 | codes 0/1464860672, aux 0/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 0 / 24969216, 0 | 395620 / 3062890496, 3222 / 186944, 2 | 0 / 0, 0 (0) |
| known_fq/K2S5 | 3048 | codes 0/1464860672, aux 0/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 1198 / 24969216, 0.00012 | 383557 / 3062890496, 3148 / 186944, 2 | 0 / 0, 0 (0) |
| known_fqfd/K2S5 | 3048 | codes 862/1464860672, aux 280/431499264, qp 0/199753728, qps 0/6242304, qv 0/199753728, qvs 0/6242304 | 1186 / 24969216, 6.1e-05 | 429950 / 3062890496, 3727 / 186944, 2 | 0 / 0, 0 (0) |
### kernel benches
#### bench126_NVIDIARTXPRO6000BlackwellServerEdition.json (NVIDIA RTX PRO 6000 Blackwell Server Edition)
eq {"fused_nw4": {"o1": 0, "o2": 0, "o3": 0, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "fused_nw2": {"o1": 192, "o2": 11776, "o3": 22272, "codes": 4928, "aux": 5632, "qp": 3200, "qps": 22848, "qv": 0, "qvs": 0}, "fused_nw8": {"o1": 0, "o2": 0, "o3": 320, "codes": 5632, "aux": 4672, "qp": 0, "qps": 12736, "qv": 0, "qvs": 0}}
ms {"128": {"cls1": 0.6836, "fused_nw2": 0.8571, "fused_nw4": 0.8051, "fused_nw8": 0.9786, "cls2_cls1": 0.1485, "cls2_fused": 0.1677, "cls4_cls1": 0.0427, "cls4_fused": 0.0606, "cls6_cls1": 0.1785, "cls6_fused": 0.1877, "cls8_cls1": 0.1816, "cls8_fused": 0.2242, "cls16_cls1": 0.0343, "cls16_fused": 0.0306}, "416": {"cls1": 2.0713, "fused_nw2": 2.1285, "fused_nw4": 2.1057, "fused_nw8": 2.9438, "cls2_cls1": 0.4555, "cls2_fused": 0.5157, "cls4_cls1": 0.1028, "cls4_fused": 0.1302, "cls6_cls1": 0.5225, "cls6_fused": 0.4712, "cls8_cls1": 0.8202, "cls8_fused": 0.7339, "cls16_cls1": 0.0947, "cls16_fused": 0.078}, "512": {"cls1": 2.5561, "fused_nw2": 2.5209, "fused_nw4": 2.5175, "fused_nw8": 3.5524, "cls2_cls1": 0.5603, "cls2_fused": 0.6191, "cls4_cls1": 0.1212, "cls4_fused": 0.1461, "cls6_cls1": 0.6553, "cls6_fused": 0.5805, "cls8_cls1": 1.015, "cls8_fused": 0.8893, "cls16_cls1": 0.116, "cls16_fused": 0.0907}}
plans {"S5": {"fused": 68.505, "cls1": 71.265}, "S20": {"fused": 50.787}, "S30": {"fused": 33.306}, "J128L16": {"fused": 70.611, "cls1": 78.391}, "J96L8": {"fused": 68.763, "cls1": 77.157}}
best_nw {}
cls {}

#### bench126b_rtx.json (NVIDIA RTX PRO 6000 Blackwell Server Edition)
eq {"base": {"o1": 0, "o1_maxabs": 0.0, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 0, "o3_maxabs": 0.0, "o3_refmax": 0.404296875, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "fq": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 64, "o3_maxabs": 7.275957614183426e-12, "o3_refmax": 0.404296875, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "fd": {"o1": 0, "o1_maxabs": 0.0, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 320, "o3_maxabs": 1.9073486328125e-06, "o3_refmax": 0.404296875, "codes": 5568, "aux": 1088, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "fqfd": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 384, "o3_maxabs": 1.9073486328125e-06, "o3_refmax": 0.404296875, "codes": 5632, "aux": 1088, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}}
ms {"128": {"cls1": 0.675, "base": 0.7447, "fq": 0.6512, "fd": 0.6504, "fqfd": 0.5563}, "512": {"cls1": 2.5561, "base": 2.3492, "fq": 2.0988, "fd": 2.0791, "fqfd": 1.8565}}
plans {"S5": {"base": 67.685, "fq": 58.081, "fd": 60.791, "fqfd": 52.123}, "S20": {"base": 46.011, "fq": 43.201, "fd": 41.82, "fqfd": 39.275}, "S30": {"base": 29.537, "fq": 28.897, "fd": 28.109, "fqfd": 27.517}, "J128L16": {"base": 68.165, "fq": 60.891, "fd": 62.189, "fqfd": 55.655}}
best_nw {}
cls {}

#### bench126c_rtx.json (NVIDIA RTX PRO 6000 Blackwell Server Edition)
eq {"base": {"o1": 0, "o1_maxabs": 0.0, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 0, "o3_maxabs": 0.0, "o3_refmax": 0.404296875, "codes": 0, "aux": 0, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "fqfd": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 384, "o3_maxabs": 1.9073486328125e-06, "o3_refmax": 0.404296875, "codes": 5632, "aux": 1088, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "one": {"o1": 0, "o1_maxabs": 0.0, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 0, "o3_maxabs": 0.0, "o3_refmax": 0.404296875, "codes": 0, "aux": 2816, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}, "one_fqfd": {"o1": 192, "o1_maxabs": 3.814697265625e-06, "o1_refmax": 0.40234375, "o2": 0, "o2_maxabs": 0.0, "o2_refmax": 0.40234375, "o3": 384, "o3_maxabs": 1.9073486328125e-06, "o3_refmax": 0.404296875, "codes": 5632, "aux": 3904, "qp": 0, "qps": 0, "qv": 0, "qvs": 0}}
ms {"128": {"cls1": 0.6743, "base": 0.7451, "fqfd": 0.5567, "one": 0.6771, "one_fqfd": 0.4365}, "512": {"cls1": 2.5154, "base": 2.2792, "fqfd": 1.812, "one": 2.4842, "one_fqfd": 1.5847}}
plans {"S5": {"base": 67.616, "fqfd": 52.061, "one": 73.26, "one_fqfd": 46.827}, "S20": {"base": 46.03, "fqfd": 39.281, "one": 46.149, "one_fqfd": 35.122}, "J96L8": {"base": 66.199, "fqfd": 54.91, "one": 70.099, "one_fqfd": 48.588}}
best_nw {}
cls {}
