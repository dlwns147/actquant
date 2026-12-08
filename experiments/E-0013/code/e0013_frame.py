"""E-0013 (rloop iter 26, S7): sampling frame + exact uniform sampler by counting (no torch needed).
Frame = the stage-2 search's legal per-layer choices (tests/elite_search.py W_ORDER / KV_BITS_GS / PRUNE; tests/dbs_search.py KV_OPTS):
  per layer l (36): 7 weight linears x {2,3,4} bits; K: (bits, group) in KV_BITS_GS x ThinK prune in {0,16,32,48,64}; V: same.
Memory = utils/func.py compute_memory (the search's `memory` objective, the byte formula every arm is judged by; C-0037), at
n_token 16384, residual 128, sink 8, w group 128. It is additive over the 36 x 9 independent components plus a constant, so the
feasible set {memory <= floor(b * 2^30)} is counted exactly by DP over integerized component costs (cost / gcd).
Canonical map: identity. In the evaluated (fake-quant) path every legal choice yields a distinct deployed tensor: W bits change codes,
K/V bits change codes, the group size changes the 128-channel partition (pruned channels are zero-filled, the head keeps 128 dims),
and the prune count changes the zero mask. No two legal choices alias, so each distinct deployment is counted once."""
import json, math, os, hashlib
import numpy as np

L = 36
W_ORDER = [2, 3, 4]
KV_BITS_GS = [(2, 32), (2, 64), (2, 128), (3, 32), (3, 64), (3, 128), (4, 128)]
PRUNE = [64, 48, 32, 16, 0]
NTOK, RES, SINK, THINK_R, WGS = 16384, 128, 8, 32, 128
HERE = os.path.dirname(os.path.abspath(__file__))


def load_cfg():
    return json.load(open(os.path.join(HERE, '..', '..', 'config', 'qwen3.json')))['Qwen3-8B']


def w_cost(cfg, lin, bits):                      # compute_memory, weight part, one linear of one layer
    o, i = map(int, cfg['linear_shape'][lin])
    return o * i * bits // 8 + (i // WGS) * o * 4


def kv_cost(cfg, tg, bits, gs, p):                # compute_memory, cache part, one layer of K or V (exact integer)
    H = int(cfg['head_dim']); nh = int(cfg['linear_shape'][cfg[f'{tg}_linear']][0]) // H
    n = NTOK; r = min(RES, n); s = min(SINK, n); t = min(THINK_R, n) if p > 0 else n
    c = {('fp', 'full'): 0, ('fp', 'pru'): 0, ('q', 'full'): 0, ('q', 'pru'): 0}
    bps = sorted({0, s, n - r, n - t, n})
    for a, b in zip(bps, bps[1:]):
        if b <= a: continue
        c[('fp' if (a < s or a >= n - r) else 'q', 'full' if (a < s or a >= n - t) else 'pru')] += b - a
    full, pru = nh * H, nh * (H - p)
    def q(dim):                                   # dim*bits/8 + dim/gs*4, exact in eighths -> keep as Fraction-free int check
        num = dim * bits; assert num % 8 == 0 and (dim * 4) % gs == 0, (dim, bits, gs)
        return num // 8 + dim * 4 // gs
    return c[('fp', 'full')] * full * 2 + c[('fp', 'pru')] * pru * 2 + c[('q', 'full')] * q(full) + c[('q', 'pru')] * q(pru)


def const_bytes(cfg):
    return (int(cfg['vocab_size']) * int(cfg['hidden_size']) * (2 if cfg.get('tie_word_embeddings') else 4)
            + int(cfg['n_norm']) * int(cfg['hidden_size']) * 2 + int(cfg['max_position_embeddings']) * int(cfg['head_dim']) * 2)


def components(cfg):
    """list of (name, layer, options, costs); options are the stored values in the arch json"""
    comps = []
    for l in range(L):
        for lin in cfg['linear']:
            comps.append((('w', lin), l, list(W_ORDER), [w_cost(cfg, lin, b) for b in W_ORDER]))
        for tg in ('k', 'v'):
            opts = [(b, g, p) for (b, g) in KV_BITS_GS for p in PRUNE]
            comps.append(((tg,), l, opts, [kv_cost(cfg, tg, b, g, p) for (b, g, p) in opts]))
    return comps


def memory(cfg, a):
    m = const_bytes(cfg)
    for lin in cfg['linear']:
        m += sum(w_cost(cfg, lin, b) for b in a['q']['w'][lin])
    for tg in ('k', 'v'):
        m += sum(kv_cost(cfg, tg, b, g, p) for (b, g), p in zip(a['q'][tg], a['p'][tg]))
    return m


def budget_bytes(b):
    return int(math.floor(float(b) * 2 ** 30))


class Frame:
    """Exact uniform sampler over F_b = {arch in frame : memory(arch) <= budget}.
    Step 1 (integerize): reduced cost of option k of component j = floor((cost - min_j) / u) (floor) or ceil (ceil).
    Step 2 (count): cnt[j][r] = # completions of components j.. whose reduced cost sum <= r, by DP over components (float64; the
    whole product space is ~1e231 < 1.8e308, relative error ~1e-13). The floor DP counts a SUPERSET S_b of F_b (floor costs never
    exceed true costs), the ceil DP a SUBSET; so N_ceil <= N_b <= N_floor.
    Step 3 (sample): draw from S_b component by component with probability proportional to completion counts (uniform on S_b).
    Step 4 (exactness): reject the draw if its exact integer byte count exceeds the budget. Uniform on S_b conditioned on F_b is
    uniform on F_b. The acceptance rate times N_floor estimates N_b."""
    def __init__(self, comps, const, budget, unit=16384, mode='floor'):
        self.comps = comps; self.const = const; self.budget = budget; self.unit = unit
        mins = [min(c[3]) for c in comps]
        self.base = const + sum(mins)
        slack = budget - self.base
        self.R = -1 if slack < 0 else slack // unit
        rnd = (lambda x: x // unit) if mode == 'floor' else (lambda x: -((-x) // unit))
        self.red = [[rnd(x - m) for x in c[3]] for c, m in zip(comps, mins)]
        J = len(comps); R = max(self.R, 0)
        cnt = np.zeros((J + 1, R + 1)); cnt[J] = 1.0
        for j in range(J - 1, -1, -1):
            row = cnt[j]
            for d in self.red[j]:
                if d <= R: row[d:] += cnt[j + 1][:R + 1 - d]
        self.cnt = cnt
        self.N = float(cnt[0][self.R]) if self.R >= 0 else 0.0

    def draw_superset(self, rng):
        r = self.R; out = []
        for j, ds in enumerate(self.red):
            nxt = self.cnt[j + 1]
            w = np.array([nxt[r - d] if d <= r else 0.0 for d in ds])
            k = int(rng.choice(len(ds), p=w / w.sum())); out.append(k); r -= ds[k]
        return out

    def true_bytes(self, idx):
        return self.const + sum(c[3][k] for c, k in zip(self.comps, idx))

    def draw(self, rng, stats=None):
        while True:
            idx = self.draw_superset(rng)
            ok = self.true_bytes(idx) <= self.budget
            if stats is not None: stats['proposed'] = stats.get('proposed', 0) + 1; stats['accepted'] = stats.get('accepted', 0) + int(ok)
            if ok: return idx


def to_arch(cfg, comps, idx):
    a = {'p': {'k': [0] * L, 'v': [0] * L}, 'q': {'k': [None] * L, 'v': [None] * L, 'w': {lin: [None] * L for lin in cfg['linear']}}}
    for (name, l, opts, _), k in zip(comps, idx):
        if name[0] == 'w': a['q']['w'][name[1]][l] = opts[k]
        else:
            b, g, p = opts[k]; a['q'][name[0]][l] = [b, g]; a['p'][name[0]][l] = p
    return a


def arch_key(a):
    return hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest()
