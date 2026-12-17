"""E-0143 p2: windowed transition-product bound for stb1 (review_3 open[0]). A_t = a_t (I - beta_t k_t k_t^T), a_t = exp(g_t), on the captured
L21 trace-0 inputs, heads 1 and 29, T = 4096 tokens after the prompt. CPU, fp64.
rho_w = max over windows of ||A_{t+w} ... A_{t+1}||_2 (exact SVD); 'stride' = windows every w/2 (as planned), 'all' = every start.
K_T(w) = e0/s_min + (J_max/s_min) G_w,  G_w = sum_{n<T} rho_w^floor(n/w) = w (1 - rho^m)/(1 - rho) + r rho^m,  m = T//w, r = T - m w.
usage: python win143.py <inputs.npz> <results dir>"""
import sys, json
from multiprocessing import Pool
import numpy as np

T, HEADS, WS, WIDTHS = 4096, [1, 29], [64, 128, 256, 512], [2, 3, 4]
z = dict(np.load(sys.argv[1])); cells = np.load(f'{sys.argv[2]}/p5_cells.npz')
I = np.eye(128)


def inputs(h):
    g = z['g'][:, h].astype(np.float64)
    return np.exp(g), z['b'][:, h].astype(np.float64), z['k'][:, h // 2].astype(np.float64)


def step(P, a, b, k):
    """P [n,128,128] <- A P, one (a, b, k) per batch row."""
    return a[:, None, None] * (P - b[:, None, None] * k[:, :, None] * (k[:, None, :] @ P))


def products(a, b, k, starts, w):
    P = np.repeat(I[None], len(starts), 0)
    for j in range(w):
        i = starts + j
        P = step(P, a[i], b[i], k[i])
    return P


def norms(P):
    return np.concatenate([np.linalg.norm(P[i:i + 256], 2, axis=(1, 2)) for i in range(0, len(P), 256)])


def G(rho, w):
    m, r = divmod(T, w)
    if rho >= 1.0: return float(T)
    return float(w * (1 - rho ** m) / (1 - rho) + r * rho ** m)


def job(key):
    h, w, name = key
    a, b, k = inputs(h)
    starts = np.arange(0, T - w + 1, w // 2 if name == 'stride' else 1)
    nr = np.concatenate([norms(products(a, b, k, starts[i:i + 512], w)) for i in range(0, len(starts), 512)])
    return key, dict(n=len(starts), max=float(nr.max()), median=float(np.median(nr)), min=float(nr.min()))


with Pool(16) as pool:
    RHO = dict(pool.map(job, [(h, w, n) for h in HEADS for w in WS for n in ('stride', 'all')], chunksize=1))
res = dict(T=T, setup={}, rho={}, cells={})
for hi, h in enumerate(HEADS):
    a, b, k = inputs(h)
    # setup check: explicit product on a random vector vs the fp32 recurrence with J = 0 (v = 0), first 64 tokens
    x = np.random.default_rng(0).standard_normal(128)
    P = products(a, b, k, np.array([0]), 64)[0]
    y = x.astype(np.float32)
    for t in range(64):
        at, bt, kt = np.exp(z['g'][t, h]), z['b'][t, h], z['k'][t, h // 2]
        y = at * (y - (bt * kt) * np.dot(kt, y))
    err = float(np.linalg.norm(P @ x - y) / np.linalg.norm(y))
    # input mapping check: recurrence with the captured v from the prompt-end state vs the vLLM state snapshot
    n = int(z['vt'][0]); S = z['S0'][h].T.copy()                                   # [K, V]
    for t in range(n):
        at, bt, kt = np.exp(z['g'][t, h]), z['b'][t, h], z['k'][t, h // 2]
        S = at * (S - np.outer(bt * kt, kt @ S)) + np.outer(bt * kt, z['v'][t, h])
    snap = z['vs'][0][h].T
    map_err = float(np.linalg.norm(S - snap) / np.linalg.norm(snap))
    res['setup'][h] = dict(product_vs_recurrence_64=err, recurrence_vs_vllm=map_err, tokens=n, knorm_dev=float(np.abs((k[:T] ** 2).sum(-1) - 1).max()),
                           a_max=float(a[:T].max()), a_min=float(a[:T].min()), beta_mean=float(b[:T].mean()), beta_median=float(np.median(b[:T])))
    print(h, res['setup'][h], flush=True)
    assert err < 1e-5
    for w in WS:
        out = {name: RHO[(h, w, name)] for name in ('stride', 'all')}
        print(h, w, out, flush=True)
        res['rho'][f'{h}_{w}'] = out
    for bi, width in enumerate(WIDTHS):
        e0, J, s = float(cells['e0'][bi, hi]), float(cells['Jmax'][bi, hi]), float(cells['smin'][bi, hi])
        c = dict(e0=e0, Jmax=J, smin=s, G_needed=(np.sqrt(99) - e0 / s) / (J / s))
        for w in WS:
            for name in ('stride', 'all'):
                rho = res['rho'][f'{h}_{w}'][name]['max']
                c[f'K_{name}_{w}'] = e0 / s + J / s * G(rho, w); c[f'G_{name}_{w}'] = G(rho, w)
        res['cells'][f'{h}_{width}'] = c
        print(h, width, {x: round(float(v), 3) for x, v in c.items()}, flush=True)
json.dump(res, open(f'{sys.argv[2]}/p6_win.json', 'w'), indent=1, default=float)
