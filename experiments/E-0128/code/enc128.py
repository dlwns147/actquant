"""E-0128 p1 enc128: the joint KV x state encoding of prereg.md and its byte ledger (numpy only; runs on the login node and in the container).
x = 112 integers:  x[0:16]   KV: attention layer l (0..7), K (x[2l]) and V (x[2l+1]) bits index into KVB = (4, 3, 2) (all 4 KV heads of a layer share it;
                              16 bit is not offered: the static KIVI map of vllm121 / sched121 has {2, 3, 4} only)
                   x[16:112] state: GDN layer j (0..23), head group g (0..3) at x[16 + 4 j + g] = index into SWL = (32, 16, 8, 6, 4, 2).
                              Group g of layer j = heads ranked g*8 .. g*8+7 by calib118 sensitivity (cost at 2 bit, descending: group 0 = most sensitive).
Objectives: f2 = KV bytes per token = sum_u (32 w_u + 8) (u = 64 units); f3 = state bytes per request = sum_h head_bytes(w_h) + PW queue + codec scratch + conv
(plan124's rule: queue counted for all 768 heads; all-fp32 plan = FP32 state + conv, no queue / scratch).  KV bytes at L tokens = RING + up128(L) * f2;
total(L) = f3 + RING + up128(L) f2 + QRING + STAGE   (= plan124 'total' without slack).
usage: python3 enc128.py <calib128.npz> self-test (random encodings, ledger identities)"""
import json, sys
import numpy as np
NL, NKV, NG, NH, G, HG = 8, 4, 24, 32, 4, 8          # attention layers, KV heads, GDN layers, heads / layer, groups / layer, heads / group
KVB = (4, 3, 2); SWL = (32, 16, 8, 6, 4, 2)
NX = 2 * NL + NG * G
D = 128; QUEUE_PER_HEAD = 8 * (D + D + 8)
FP32, CONV, SCR = 50331648, 1179648, 2162688
QRING, STAGE = 2 * 1024 * 1024, 1024 * 1024
RING = None                                          # filled from reservation.json (set_ring) = 256 * TOK_BF16


def set_ring(res_json):
    global RING
    RING = int(json.load(open(res_json))['model']['ring']); return RING


def up(x, g=128): return (x + g - 1) // g * g
def head_bytes(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
HB = np.array([head_bytes(b) for b in SWL], dtype=np.int64)


def load_rank(calib128):
    """rank[j, r] = head index of the r-th most sensitive head of GDN layer j (cost at width 2 descending, ties by head index)."""
    z = np.load(calib128); cost = z['cost']; assert cost.shape == (NG * NH, 6)
    c2 = cost[:, 0].reshape(NG, NH)
    return np.stack([np.lexsort((np.arange(NH), -c2[j])) for j in range(NG)])


def kv_widths(x):
    """-> W [8][4][2] (static map, vllm121 / kv_J*.json format) of encoding x."""
    return [[[KVB[int(x[2 * l + k])] for k in range(2)] for _ in range(NKV)] for l in range(NL)]


def state_bits(x, rank):
    """-> bits [24, 32] (width of every head) of encoding x."""
    bits = np.zeros((NG, NH), dtype=np.int64)
    for j in range(NG):
        for g in range(G):
            bits[j, rank[j, g * HG:(g + 1) * HG]] = SWL[int(x[2 * NL + G * j + g])]
    return bits


def f2(x): return int(sum(32 * w + 8 for l in range(NL) for k in range(2) for w in [KVB[int(x[2 * l + k])]] * NKV))


def state_bytes_bits(bits):
    if (bits == 32).all(): return FP32 + CONV
    return int(sum(head_bytes(int(b)) for b in bits.ravel())) + NG * NH * QUEUE_PER_HEAD + 4 * NG + SCR + CONV


def f3(x):
    """state bytes without needing the rank: every group has 8 heads of one width."""
    lv = np.asarray(x[2 * NL:], dtype=np.int64)
    if (lv == 0).all(): return FP32 + CONV
    return int(HG * HB[lv].sum()) + NG * NH * QUEUE_PER_HEAD + 4 * NG + SCR + CONV


def kv_bytes(x, L): return RING + up(L) * f2(x)
def total(x, L): return f3(x) + kv_bytes(x, L) + QRING + STAGE


def plan_json(x, rank):
    return dict(x=[int(v) for v in x], W=kv_widths(x), state_bits=state_bits(x, rank).tolist(), f2=f2(x), f3=f3(x))


def bounds():
    lo = np.zeros(NX, dtype=int); hi = np.array([2] * (2 * NL) + [5] * (NG * G), dtype=int); return lo, hi


if __name__ == '__main__':
    rank = load_rank(sys.argv[1]); set_ring(sys.argv[2]); rng = np.random.default_rng(0); lo, hi = bounds()
    for _ in range(200):
        x = rng.integers(lo, hi + 1)
        assert f3(x) == state_bytes_bits(state_bits(x, rank)), x
    print('self-test ok; RING', RING, 'corner f2/f3:', f2(np.zeros(NX, int)), f3(np.zeros(NX, int)), f2(hi), f3(hi))
