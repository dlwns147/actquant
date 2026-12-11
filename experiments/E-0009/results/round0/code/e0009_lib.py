"""E-0009 shared library (pure numpy, no torch): memory accounting, inventory generation, compatible permutations,
threshold (hinge) model discovery with leave-one-configuration-out (LOO) error, held-out scoring and bootstrap.
Prereg: rloop/experiments/E-0009/prereg.md (hash-locked)."""
import itertools, json, numpy as np

CFG = json.load(open('/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json'))['Qwen3-8B']
LIN = CFG['linear']; NL = CFG['n_block']; HD = int(CFG['head_dim']); THINK_RES = 32
N_TOK, RES, SINK = 16384, 128, 8
BUDGETS = [4.548, 4.750, 4.953, 5.155, 5.357, 5.560, 5.762, 5.964, 6.166, 6.368]
WB = [2, 3, 4]; KVB = [2, 3, 4]; GS_OK = {2: [32, 64, 128], 3: [32, 64, 128], 4: [128]}; PRUNE = [0, 16, 32, 48, 64]
CUTS = [3, 4]          # interior cutoffs: shortfall max(0, c - w) is nonzero for some admissible width and not identical for all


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


def eligible(Wd, Wh):
    """Modules whose widths cover below-, at- and above-cutoff (2, 3 and 4) in BOTH splits."""
    ok = lambda W: np.array([set(W[:, j]) >= {2, 3, 4} for j in range(W.shape[1])])
    return np.where(ok(Wd) & ok(Wh))[0]


def aliased(W, elig):
    """Pairs of eligible modules whose hinge or raw design columns are collinear (identical up to centering / sign)."""
    F = []
    for j in elig:
        for c in CUTS: F.append((j, c, hinge(W[:, j], c)))
    bad = []
    for (j1, c1, f1), (j2, c2, f2) in itertools.combinations(F, 2):
        if j1 == j2: continue
        a, b = f1 - f1.mean(), f2 - f2.mean()
        if np.linalg.norm(a) < 1e-9 or np.linalg.norm(b) < 1e-9: bad.append((int(j1), int(j2))); continue
        if abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)) > 1 - 1e-9: bad.append((int(j1), int(j2)))
    return bad


def alias_pairs_fast(W, elig):
    """Vectorised aliasing check: (module, cutoff) columns of different eligible modules with |corr| = 1."""
    keys, F = feats(W, elig); nrm = np.linalg.norm(F, axis=0); bad0 = nrm < 1e-9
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


def feats(W, elig):
    """Centered feature columns: (module j, cutoff c) -> shortfall max(0, c - w), centered within the inventory."""
    keys, cols = [], []
    for j in elig:
        for c in CUTS:
            h = hinge(W[:, j], c); keys.append((int(j), c)); cols.append(h - h.mean())
    return keys, np.array(cols).T     # n x F


def _loo_batch(X, y):
    """X: B x n x p (centered), y: n (centered). Returns LOO SSE (B,), coefs (B,p), ok (B,) for invertible systems."""
    G = np.einsum('bni,bnj->bij', X, X); B, n, p = X.shape
    det = np.linalg.det(G); ok = np.abs(det) > 1e-9
    G[~ok] = np.eye(p)
    Gi = np.linalg.inv(G); beta = np.einsum('bij,bnj,n->bi', Gi, X, y)
    h = np.einsum('bni,bij,bnj->bn', X, Gi, X); res = y[None] - np.einsum('bni,bi->bn', X, beta)
    with np.errstate(divide='ignore', invalid='ignore'):
        loo = np.where(h < 1 - 1e-9, res / (1 - h), np.inf)
    sse = (loo ** 2).sum(1); sse[~ok] = np.inf
    return sse, beta, ok


def discover(W, y, elig, kmax=3, chunk=400000):
    """Exhaustive search over up to kmax distinct eligible modules, each with one cutoff in CUTS. Criterion: LOO squared
    error on the discovery configurations (responses and features centered within the inventory); every fitted hinge
    coefficient must be >= 0 (models with a negative coefficient are inadmissible: their constrained fit equals a smaller
    model already in the search). Ties (within 1e-12): fewer modules, then lexical (module index, cutoff) order."""
    keys, F = feats(W, elig); y = y - y.mean(); n = len(y)
    # null model (zero modules = constant-mean prediction): LOO error of the mean of the other n-1 is y_i * n/(n-1)
    best = (float((y ** 2).sum() * (n / (n - 1)) ** 2), 0, (), np.zeros(0))
    nf = F.shape[1]; mod_of = np.array([k[0] for k in keys])
    for k in range(1, kmax + 1):                      # increasing k + strict improvement = ties go to fewer modules
        combos = (c for c in itertools.combinations(range(nf), k) if len(set(mod_of[list(c)])) == k)
        while True:
            blk = list(itertools.islice(combos, chunk))
            if not blk: break
            C = np.array(blk); X = np.stack([F[:, C[:, t]] for t in range(k)], 2).transpose(1, 0, 2)
            sse, beta, ok = _loo_batch(X, y)
            sse[(beta < 0).any(1)] = np.inf
            i = int(np.argmin(sse))                   # first minimum = lexical order (combinations are lexical)
            if np.isfinite(sse[i]) and sse[i] < best[0] - 1e-12:
                best = (float(sse[i]), k, tuple(int(x) for x in C[i]), beta[i])
    s, k, combo, beta = best
    sel = [keys[c] for c in combo]
    return dict(loo_sse=s, k=k, modules=[int(m) for m, _ in sel], cutoffs=[int(c) for _, c in sel], coef=[float(b) for b in beta])


def fit_raw(Wd, y, mods):
    """Linear control on raw widths of the same modules (centered, unconstrained OLS)."""
    if not mods: return []
    X = Wd[:, mods].astype(float); X = X - X.mean(0); y = y - y.mean()
    return np.linalg.lstsq(X, y, rcond=None)[0].tolist()


def predict(Wh, model, kind):
    """Centered held-out predictions. kind: 'hinge' | 'raw' | 'mean' (mean-bit control predicts zero after centering)."""
    n = Wh.shape[0]
    if kind == 'mean' or not model['modules']: return np.zeros(n)
    if kind == 'hinge':
        X = np.stack([hinge(Wh[:, j], c) for j, c in zip(model['modules'], model['cutoffs'])], 1); b = np.array(model['coef'])
    else:
        X = Wh[:, model['modules']].astype(float); b = np.array(model['raw_coef'])
    X = X - X.mean(0); return X @ b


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
