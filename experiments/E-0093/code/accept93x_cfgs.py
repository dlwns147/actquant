"""E-0093 step 6: per-layer K / V bit lists (36 layers, group 128) of the test configs."""
CFGS = dict(mixA=([4, 2, 8, 4, 2, 4] * 6, [2, 4, 2, 8, 4, 2] * 6), mixB=([3, 4, 2, 3, 8, 3] * 6, [3, 2, 4, 3, 3, 8] * 6),
            w4kv2=([2] * 36, [2] * 36), w4kv4=([4] * 36, [4] * 36), w4kv3=([3] * 36, [3] * 36))
