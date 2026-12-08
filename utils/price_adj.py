"""Calibrated-price search value J_r (PROJECT.md 11-22 'CALIBRATED-PRICE SEARCH', G1'): J_r(x) = J(x) + sum_m (r_g(m) - 1) d_m(b_m).
d_m(b) = the per-module JSD marginal table on the search protocol (search_mckp.py iter_mckp.stats; reference all 4-bit, d_ref =
module at 16); r_g = the per-cell (axis x depth third) benchmark / J exchange rate from the one-time axis-alone task map
(tests/analysis/jr_g1p.py writes it). KV options ((b, gs), p) split as r_kc d((b, gs), 0) + r_kp d((4, 128), p) + 1 x remainder."""
import json

GRP = {'self_attn.q_proj': 'qk2', 'self_attn.k_proj': 'qk2', 'self_attn.v_proj': 'vo2', 'self_attn.o_proj': 'vo2',
       'mlp.gate_proj': 'mlp2', 'mlp.up_proj': 'mlp2', 'mlp.down_proj': 'mlp2'}


class PriceAdj:
    def __init__(self, spec):
        sp = json.load(open(spec)); self.r = sp['rates']
        st = json.load(open(sp['table']))
        self.W = {(x['loc'][0], x['loc'][1]): x for x in st['marginals'][0]['modules']}
        self.K = {(x['kind'], x['loc']): x for x in st['marginals'][1]['modules']}
        L = 1 + max(l for _, l in self.W); self.L = L
        self.th = {l: ('E' if l < L // 3 else 'M' if l < 2 * L // 3 else 'L') for l in range(L)}

    def dw(self, mod, l, b):
        x = self.W[mod, l]
        return 0.0 if b == x['ref'] else (x['d_ref'] if b == 16 else x['d'][x['options'].index(b)])

    def dkv(self, kind, l, bg, p):
        x = self.K[kind, l]; o = [list(bg), p]
        if o == x['ref']: return 0.0
        if bg[0] == 16: return x['d_ref']
        return x['d'][x['options'].index(o)]

    def __call__(self, a):
        r, s = self.r, 0.0
        for mod, g in GRP.items():
            for l in range(self.L): s += (r[f'{g}_{self.th[l]}'] - 1) * self.dw(mod, l, a['q']['w'][mod][l])
        for kind, kk, c1, c2 in (('ke', 'k', 'kc2', 'kp64'), ('ve', 'v', 'vc2', 'vp64')):
            for l in range(self.L):
                bg, p = a['q'][kk][l], a['p'][kk][l]; t = self.th[l]
                tot = self.dkv(kind, l, bg, p); db = self.dkv(kind, l, bg, 0) if p else tot; dp = self.dkv(kind, l, [4, 128], p) if p else 0.0
                s += (r[f'{c1}_{t}'] - 1) * db + (r[f'{c2}_{t}'] - 1) * dp
        return s
