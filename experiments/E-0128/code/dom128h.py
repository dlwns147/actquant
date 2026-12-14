import numpy as np
SCR = 2162688; CONV = 1179648; FP32 = 50331648; DD = 128; QPH = 8 * (DD + DD + 8)
def hb(b): return 4 * DD * DD if b == 32 else 2 * DD * DD if b == 16 else b * DD * DD // 8 + 2 * DD + (2 * DD * DD // 32 if b == 2 else 2 * DD)
def f23(p):
    W = np.array(p['W']); f2 = int((32 * W + 8).sum()); sb = np.array(p['state_bits']).reshape(-1)
    f3 = FP32 + CONV if (sb == 32).all() else int(sum(hb(int(b)) for b in sb) + 24 * 32 * QPH + 4 * 24 + SCR + CONV); return f2, f3
