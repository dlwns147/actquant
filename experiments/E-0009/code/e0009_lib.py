"""E-0009 shared library (pure numpy, no torch): memory accounting, inventory generation, compatible permutations,
threshold (hinge) model discovery with leave-one-configuration-out (LOO) error, held-out scoring and bootstrap.
Prereg: rloop/experiments/E-0009/prereg.md (hash-locked)."""
import itertools, json, numpy as np

CFG = json.load(open('/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json'))['Qwen3-8B']
LIN = CFG['linear']; NL = CFG['n_block']; HD = int(CFG['head_dim']); THINK_RES = 32
N_TOK, RES, SINK = 16384, 128, 8
BUDGETS = [4.548, 4.750, 4.953, 5.155, 5.357, 5.560, 5.762, 5.964, 6.166, 6.368]
WB = [2, 3, 4]; KVB = [2, 3, 4]; GS_OK = {2: [32, 64, 128], 3: [32, 64, 128], 4: [128]}; PRUNE = [0, 16, 32, 48, 64]
CUTS = [3]             # interior cutoffs (audit round 0): a candidate cutoff c needs configurations below (w < c), at (w = c) and
                       # above (w > c) it in BOTH splits; with admissible widths {2, 3, 4} only c = 3 can qualify (c = 4 has no
                       # width above it, and its shortfall 4 - w is just the raw width).
CUTS_ALIAS = [3, 4]    # columns used by the design-time aliasing check (c = 4 column = raw width up to sign/shift)


def memory_bytes(arch):
    """Pure-python copy of utils.func.compute_memory (n_token=16384, residual 128, sink 8, think residual 32)."""
    wm = 0
    for l in LIN:
        o, i = map(int, CFG['linear_shape'][l])
        for b in arch['q']['w'][l]:
            wm += o * i * b // 8
            if b < 16: wm += (i // 128) * o * 4
    wm += int(CFG['vocab_size']) * int(CFG['hidden_size']) * (2 if CFG.get('tie_word_embeddings') else 4)
    wm += int(CFG['n_norm']) * int(CFG['hidden_size']) * 2 + int(CFG['max_position_embeddings']) * HD * 2
    cm = 0
    for t in ['k', 'v']:
        kvd = int(CFG['linear_shape'][CFG[f'{t}_linear']][0]); nh = kvd // HD
        for (bits, gs), pd in zip(arch['q'][t], arch['p'][t]):
            n = N_TOK; r = min(RES, n); s = min(SINK, n); tt = min(THINK_RES, n) if pd > 0 else n
            c = {('fp', 'full'): 0, ('fp', 'pru'): 0, ('q', 'full'): 0, ('q', 'pru'): 0}
            bps = sorted({0, s, n - r, n - tt, n})
            for a, b in zip(bps, bps[1:]):
                if b <= a: continue
                c[('fp' if (a < s or a >= n - r) else 'q', 'full' if (a < s or a >= n - tt) else 'pru')] += b - a
            fd, pdim = nh * HD, nh * (HD - pd)
            qm = lambda d: d * bits / 8 + ((d / gs) * 4 if bits < 16 else 0)
            cm += c[('fp', 'full')] * fd * 2 + c[('fp', 'pru')] * pdim * 2 + c[('q', 'full')] * qm(fd) + c[('q', 'pru')] * qm(pdim)
    return wm + cm


gib = lambda arch: memory_bytes(arch) / 2 ** 30

# ---------------- modules ----------------
MODULES = [('w', l, i) for l in LIN for i in range(NL)] + [('k', None, i) for i in range(NL)] + [('v', None, i) for i in range(NL)]
mname = lambda m: f'W.{m[1]}.L{m[2]:02d}' if m[0] == 'w' else f'{m[0].upper()}.L{m[2]:02d}'


def widths(arch):
    """Vector of widths (bits) over MODULES."""
    return np.array([arch['q']['w'][m[1]][m[2]] if m[0] == 'w' else arch['q'][m[0]][m[2]][0] for m in MODULES], int)


def classes(arch):
    """Shape-, role- and storage-compatible exchange classes: W = same projection (same shape and role);
    K / V = same cache type with the same (group size, pruned channels), so a bit exchange keeps deployed bytes."""
    cl = {}
    for j, m in enumerate(MODULES):
        if m[0] == 'w': key = ('w', m[1])
        else: key = (m[0], arch['q'][m[0]][m[2]][1], arch['p'][m[0]][m[2]])
        cl.setdefault(key, []).append(j)
    return cl


def apply_widths(arch, w):
    a = json.loads(json.dumps(arch))
    for j, m in enumerate(MODULES):
        if m[0] == 'w': a['q']['w'][m[1]][m[2]] = int(w[j])
        else: a['q'][m[0]][m[2]][0] = int(w[j])
    return a


def gen_inventory(seed, budget, tol=0.01, max_iter=200000):
    """Random feasible inventory, independent of every baseline: per-inventory Dirichlet mixing weights over admissible
    widths / pruning, iid per module, K/V group size 128 for every layer (admissible for every width, so bits can move
    freely inside a class), then a random repair walk to memory in [budget - tol, budget] GiB (strict ceiling)."""
    r = np.random.default_rng(seed)
    pw = r.dirichlet([1, 1, 1]); pk = r.dirichlet([1, 1, 1]); pv = r.dirichlet([1, 1, 1]); pp = r.dirichlet([1] * len(PRUNE))
    a = {'q': {'w': {l: [int(x) for x in r.choice(WB, NL, p=pw)] for l in LIN},
               'k': [[int(x), 128] for x in r.choice(KVB, NL, p=pk)], 'v': [[int(x), 128] for x in r.choice(KVB, NL, p=pv)]},
         'p': {'k': [int(x) for x in r.choice(PRUNE, NL, p=pp)], 'v': [int(x) for x in r.choice(PRUNE, NL, p=pp)]}}
    w = widths(a); m = gib(a); it = 0
    while not (budget - tol <= m <= budget) and it < max_iter:
        it += 1
        j = int(r.integers(len(MODULES)))
        if m > budget and w[j] > 2: w[j] -= 1
        elif m < budget - tol and w[j] < 4: w[j] += 1
        else: continue
        a = apply_widths(a, w); m = gib(a)
    assert budget - tol <= m <= budget, (seed, budget, m)
    return a, dict(seed=seed, budget=budget, mem_gib=m, mix_w=pw.tolist(), mix_k=pk.tolist(), mix_v=pv.tolist(), mix_p=pp.tolist(), repair_steps=it)


def permutations(arch, seed, n=16):
    """n distinct non-identity allocations: each draws an independent uniform permutation inside every exchange class."""
    r = np.random.default_rng(seed); w0 = widths(arch); cl = classes(arch); out, seen = [], {w0.tobytes()}
    while len(out) < n:
        w = w0.copy()
        for idx in cl.values():
            idx = np.array(idx); w[idx] = w0[idx][r.permutation(len(idx))]
        if w.tobytes() in seen: continue
        seen.add(w.tobytes()); out.append(w)
    return np.array(out)


# ---------------- design matrices ----------------
def hinge(Wm, c): return np.maximum(0, c - Wm).astype(float)


def supported(W, j, c):
    """Below-, at- and above-cutoff support for candidate (module j, cutoff c) in one split."""
    col = W[:, j]
    return bool((col < c).any() and (col == c).any() and (col > c).any())


def candidates(Wd, Wh, cuts=None):
    """Eligible (module, cutoff) candidates: below-, at- and above-cutoff support in BOTH splits (response-free)."""
    cuts = CUTS if cuts is None else cuts
    return [(int(j), int(c)) for j in range(Wd.shape[1]) for c in cuts if supported(Wd, j, c) and supported(Wh, j, c)]


def eligible(Wd, Wh):
    """Modules with at least one eligible candidate cutoff (with CUTS = [3]: modules that take widths 2, 3 and 4 in both splits)."""
    return np.array(sorted({j for j, _ in candidates(Wd, Wh)}), dtype=int)


def aliased(W, elig, cuts=None):
    """Pairs of eligible modules whose hinge or raw design columns are collinear (identical up to centering / sign)."""
    cuts = CUTS_ALIAS if cuts is None else cuts
    F = []
    for j in elig:
        for c in cuts: F.append((j, c, hinge(W[:, j], c)))
    bad = []
    for (j1, c1, f1), (j2, c2, f2) in itertools.combinations(F, 2):
        if j1 == j2: continue
        a, b = f1 - f1.mean(), f2 - f2.mean()
        if np.linalg.norm(a) < 1e-9 or np.linalg.norm(b) < 1e-9: bad.append((int(j1), int(j2))); continue
        if abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)) > 1 - 1e-9: bad.append((int(j1), int(j2)))
    return bad


def _centered_cols(W, elig, cuts):
    keys, cols = [], []
    for j in elig:
        for c in cuts:
            h = hinge(W[:, j], c); keys.append((int(j), c)); cols.append(h - h.mean())
    return keys, np.array(cols).T


def alias_pairs_fast(W, elig, cuts=None):
    """Vectorised aliasing check: (module, cutoff) columns of different eligible modules with |corr| = 1."""
    keys, F = _centered_cols(W, elig, CUTS_ALIAS if cuts is None else cuts); nrm = np.linalg.norm(F, axis=0); bad0 = nrm < 1e-9
    Fn = F / np.where(bad0, 1, nrm); C = np.abs(Fn.T @ Fn); mod = np.array([k[0] for k in keys])
    i, j = np.where(np.triu(C > 1 - 1e-9, 1) & (mod[:, None] != mod[None, :]))
    return sorted({(int(mod[x]), int(mod[y])) for x, y in zip(i, j)} | {(int(mod[x]), int(mod[x])) for x in np.where(bad0)[0]})


def dealias(arch, W, elig_fn, seed, max_steps=20000):
    """Regenerate aliased design matrices before any response exists: repeatedly pick a module of an aliased pair and,
    in a random configuration, swap its width with a random member of the same exchange class holding a different width
    (class multisets and deployed bytes unchanged); keep all rows distinct and non-identity."""
    r = np.random.default_rng(seed); W = W.copy(); cl = classes(arch); cls_of = {j: idx for idx in cl.values() for j in idx}
    w0 = widths(arch).tobytes(); steps = 0
    while steps < max_steps:
        bad = alias_pairs_fast(W, elig_fn(W))
        if not bad: return W, steps, []
        j = bad[int(r.integers(len(bad)))][int(r.integers(2))]; c = int(r.integers(len(W))); idx = cls_of[j]
        others = [k for k in idx if W[c, k] != W[c, j]]
        steps += 1
        if not others: continue
        k = others[int(r.integers(len(others)))]; Wn = W.copy(); Wn[c, [j, k]] = Wn[c, [k, j]]
        if Wn[c].tobytes() == w0 or len({x.tobytes() for x in Wn}) < len(Wn): continue
        W = Wn
    return W, steps, alias_pairs_fast(W, elig_fn(W))


# ---------------- registered predictor: largest positive shortfall, one nonnegative coefficient ----------------
def max_shortfall(W, modules, cutoffs):
    """x_c = max over the selected (module j, cutoff c_j) of max(0, c_j - w_cj): the LARGEST positive shortfall (prereg
    Metrics), not a sum. Zero modules -> all-zero feature."""
    if not modules: return np.zeros(W.shape[0])
    return np.max(np.stack([hinge(W[:, j], c) for j, c in zip(modules, cutoffs)], 1), axis=1)


def fit_nonneg(x, y):
    """Intercept + one coefficient constrained >= 0, fitted by least squares (closed form for one regressor):
    beta = max(0, Sxy / Sxx) on centered data; beta = 0 when x is constant. Returns (intercept, beta)."""
    xb, yb = x.mean(), y.mean(); cxx = ((x - xb) ** 2).sum(); cxy = ((x - xb) * (y - yb)).sum()
    beta = max(0.0, cxy / cxx) if cxx > 1e-12 else 0.0
    return yb - beta * xb, beta


def loo_explicit(x, y):
    """Reference implementation: leave-one-configuration-out squared error with centering (intercept) and the
    constrained coefficient refitted inside every training fold. x = None -> empty (training-fold mean) model."""
    n = len(y); sse = 0.0
    for i in range(n):
        t = np.arange(n) != i
        if x is None: p = y[t].mean()
        else: a0, b = fit_nonneg(x[t], y[t]); p = a0 + b * x[i]
        sse += (y[i] - p) ** 2
    return float(sse)


def loo_fast(X, y):
    """Vectorised, algebraically identical to loo_explicit for a batch of features. X: B x n, y: n (raw, uncentered).
    For each fold i the training sums are the full sums minus observation i; centering uses the training-fold means and
    the coefficient is clipped at 0 inside each fold. Returns LOO SSE (B,)."""
    B, n = X.shape; m = n - 1
    Sx, Sxx, Sxy, Sy = X.sum(1, keepdims=True), (X * X).sum(1, keepdims=True), (X * y[None]).sum(1, keepdims=True), y.sum()
    sx, sxx, sxy, sy = Sx - X, Sxx - X * X, Sxy - X * y[None], Sy - y[None]        # training-fold sums (B x n)
    xb, yb = sx / m, sy / m
    cxx = sxx - m * xb * xb; cxy = sxy - m * xb * yb
    with np.errstate(divide='ignore', invalid='ignore'):
        beta = np.where(cxx > 1e-12, np.maximum(0.0, cxy / np.where(cxx > 1e-12, cxx, 1.0)), 0.0)
    pred = yb + beta * (X - xb)
    return ((y[None] - pred) ** 2).sum(1)


def discover(W, y, cands, kmax=3, chunk=200000):
    """Exhaustive search over up to kmax eligible candidates on distinct modules (each with its own cutoff). Model:
    prediction = a + beta * max_shortfall, beta >= 0. Criterion: leave-one-configuration-out squared error with centering
    and the constrained coefficient refitted in every training fold (loo_fast). Admissible nonempty models need a strictly
    positive full-fit beta (beta = 0 is the empty model). Ties (within 1e-9 relative): fewer modules, then lexical
    (module index, cutoff) order of the sorted candidate list."""
    y = np.asarray(y, float); n = len(y); cands = sorted((int(j), int(c)) for j, c in cands)
    H = np.array([hinge(W[:, j], c) for j, c in cands])                    # F x n (uncentered shortfalls)
    mod_of = np.array([j for j, _ in cands])
    best = (loo_explicit(None, y), 0, ())
    tol = 1e-9 * max(1.0, float((y - y.mean()) @ (y - y.mean())))
    for k in range(1, kmax + 1):                  # increasing k + strict improvement => ties go to fewer modules
        combos = (cmb for cmb in itertools.combinations(range(len(cands)), k) if len(set(mod_of[list(cmb)])) == k)
        while True:
            blk = list(itertools.islice(combos, chunk))
            if not blk: break
            C = np.array(blk); X = H[C].max(1)                             # B x n largest shortfall
            sse = loo_fast(X, y)
            xc = X - X.mean(1, keepdims=True); full = (xc * (y - y.mean())[None]).sum(1)
            sse[~(full > 1e-12)] = np.inf                                  # full-fit beta must be > 0
            i = int(np.argmin(sse))                                        # first minimum = lexical order
            if np.isfinite(sse[i]) and sse[i] < best[0] - tol:
                best = (float(sse[i]), k, tuple(int(x) for x in C[i]))
    s, k, combo = best
    sel = [cands[c] for c in combo]; mods = [j for j, _ in sel]; cuts = [c for _, c in sel]
    a0, b = fit_nonneg(max_shortfall(W, mods, cuts), y) if sel else (float(y.mean()), 0.0)
    return dict(loo_sse=s, k=k, modules=mods, cutoffs=cuts, coef=float(b), intercept=float(a0), predictor='max_shortfall')


def fit_raw(Wd, y, mods):
    """Linear control on raw widths of the same modules (centered, unconstrained OLS)."""
    if not mods: return []
    X = Wd[:, mods].astype(float); X = X - X.mean(0); y = y - y.mean()
    return np.linalg.lstsq(X, y, rcond=None)[0].tolist()


def predict(Wh, model, kind):
    """Centered held-out predictions. kind: 'hinge' (coef * largest shortfall) | 'raw' | 'mean' (predicts zero after centering)."""
    n = Wh.shape[0]
    if kind == 'mean' or not model['modules']: return np.zeros(n)
    if kind == 'hinge':
        x = max_shortfall(Wh, model['modules'], model['cutoffs']); return model['coef'] * (x - x.mean())
    X = Wh[:, model['modules']].astype(float); X = X - X.mean(0); return X @ np.array(model['raw_coef'])


def gains(Wh, yh, model):
    """Held-out MSE(control) - MSE(hinge) in squared response units, responses recentered within the inventory."""
    y = yh - yh.mean(); e = {k: float(np.mean((y - predict(Wh, model, k)) ** 2)) for k in ('hinge', 'raw', 'mean')}
    return e['mean'] - e['hinge'], e['raw'] - e['hinge'], e


def damage_matrix(wrong, wrong_fp):
    """wrong: configs x episodes x queries (0/1), wrong_fp: episodes x queries. Returns configs x episodes damage in pp
    (query-averaged within episode)."""
    return 100.0 * ((wrong - wrong_fp[None]).mean(2))


def boot_gains(Wh, Dh, model, B=2000, seed=0):
    """Bootstrap: resample held-out configurations and whole shared episodes (all queries and FP16 pairs move together),
    recenter each replicate. Dh = configs x episodes damage (pp). Returns B x 2 (gain over mean, gain over raw)."""
    r = np.random.default_rng(seed); n, E = Dh.shape; out = np.empty((B, 2))
    for b in range(B):
        ci = r.integers(n, size=n); ei = r.integers(E, size=E)
        y = Dh[np.ix_(ci, ei)].mean(1); W = Wh[ci]
        if len(set(map(bytes, W))) < 2: out[b] = np.nan; continue
        g1, g2, _ = gains(W, y, model); out[b] = (g1, g2)
    return out


Q_LB = 0.05 / 8      # one-sided lower quantile of a two-sided 95 % Bonferroni-simultaneous interval over the four gains


def decision(Wh, Dh, model, B=500, seed=0):
    """Full per-budget decision: point gains + simultaneous lower bounds from boot_gains; win = lower bound > 0."""
    g1, g2, e = gains(Wh, Dh.mean(1), model); bs = boot_gains(Wh, Dh, model, B=B, seed=seed)
    lb = np.nanquantile(bs, Q_LB, axis=0)
    return dict(gain_mean=g1, gain_raw=g2, mse=e, lb_mean=float(lb[0]), lb_raw=float(lb[1]),
                lb_mean_pos=bool(lb[0] > 0), lb_raw_pos=bool(lb[1] > 0), both_lb_pos=bool(lb[0] > 0 and lb[1] > 0))


# ---------------- strict probe-output readers (fit / eval) ----------------
def load_runs(files, split, manifest_sha, names):
    """Rep-0 probe records for exactly the expected configuration names: duplicates, missing names, a foreign manifest or
    split, and mixed scorer versions are errors."""
    R, scorer = {}, set()
    for f in files:
        for x in map(json.loads, open(f)):
            assert x['split'] == split and x['manifest_sha'] == manifest_sha, (f, x.get('name'))
            if x['rep'] != 0: continue
            assert x['name'] not in R, f'duplicate record for {x["name"]}'
            R[x['name']] = x; scorer.add(x.get('src'))
    assert set(names) <= set(R), f'missing configurations: {sorted(set(names) - set(R))}'
    assert len(scorer) == 1, f'mixed scorer versions: {scorer}'
    return R


def resp_mat(x, key, n_ep=32, n_q=8, gold=None):
    """Episode x query matrix of `key`; every (episode, query) must appear exactly once; optional gold-label match."""
    M = np.full((n_ep, n_q), np.nan); seen = set()
    for r in x['recs']:
        k = (r['ep'], r['q']); assert k not in seen, (x['name'], k); seen.add(k); M[k] = r[key]
        if gold is not None: assert r['gold'] == gold[k], (x['name'], k)
    assert len(seen) == n_ep * n_q and not np.isnan(M).any(), (x['name'], len(seen))
    return M


def gold_map(x):
    return {(r['ep'], r['q']): r['gold'] for r in x['recs']}
