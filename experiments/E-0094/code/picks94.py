"""E-0094 exec_3 step 3 (tiers) + step 4 (picks), CPU. cwd = search_tf5.
Memory (prereg revision 'hybrid formula' + Q-032 + D-056):
  deployed(arch, B) = const + W formula bytes (e0013_frame: const_bytes, w_cost; packed W incl. scales)
                      + B * RES * KV layout bytes per token (E-0093 kvlayout.py, layout sp3, per layer and part)
                      + overhead(B) (tier94: measured non-weight peak on engine93sp3 minus B * RES * KV layout bytes, mean of the 3 configs)
  RES = 17,216 (P 832 + 16,384). A pick fits a tier iff deployed <= 1.01 * tier (D-056).
Tiers (prereg definitions, configs as p1: cheapest = W2 K2 V2, W4 + KV2, W4 + KV4; g128, no pruning):
  T1 = 0.85 * deployed(W4+KV2, 1); T24a = mid(deployed(W4+KV2, 24), deployed(W4+KV4, 24)); T24c = mid(deployed(cheapest, 24), deployed(W4+KV2, 24)).
Space (E-0089 + D-060): W {2, 3, 4} per (layer, linear); K, V per layer: (bits, group) in KV_OPTS x prune {0, 16, 32, 48, 64}.
Arms:
  1 uniform: one option for every W linear / every K / every V layer; frozen rule: highest deployed memory that fits, ties -> more
    W bits, then less K pruning (E-0089 tie rule).
  2 knap: DP-MCKP minimising the sum of J marginals (j94 --mode marg, search_mckp's rule: clamped at 0, the reference option = 0).
  3 grid: split grid (search_mckp JOINT product front, as the project's split-grid rule): W-axis front (KV at the reference) and KV-axis
    front (W at the reference) from the same marginals at NW / NKV budget points; per tier, for each W point the most expensive KV point
    that fits; those pairs are measured by real J (j94 --mode arch) and the lowest J that fits is the pick (hard-cap rule of E-0021).
    --grid_out writes the pairs to measure; --grid_J reads their J.
  4 knap_long / 5 knap_short: DP-MCKP minimising the sum of per-component dNLL_long / dNLL_short (score94b rows, mean over traces).
  6 progressive KV: not built here (needs the E-0089 arm 6 schedule on engine93sp3; listed as missing).
The DP rounds every module cost UP to units of --unit bytes, so a DP solution never exceeds the cap in exact bytes; exact bytes are
recomputed for every pick.
  python picks94.py --tiers <tier94.json> --out <dir> [--jmarg <dir>] [--scores <dir>] [--grid_out f] [--grid_J f] [--selftest]"""
import argparse, glob, json, math, os, sys
import numpy as np
sys.path.insert(0, 'tests/rloop'); sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0093/code')
import e0013_frame as F
import kvlayout as KL
ap = argparse.ArgumentParser(); ap.add_argument('--tiers', default=''); ap.add_argument('--out', required=True)
ap.add_argument('--jmarg', default=''); ap.add_argument('--scores', default=''); ap.add_argument('--grid_out', default=''); ap.add_argument('--grid_J', default='')
ap.add_argument('--unit', type=int, default=2 ** 18); ap.add_argument('--NW', type=int, default=24); ap.add_argument('--NKV', type=int, default=64)
ap.add_argument('--selftest', action='store_true'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
L, RES, TOL = 36, 17216, 1.01; GiB = 2 ** 30
KV_OPTS = [(2, 32), (2, 64), (2, 128), (3, 32), (3, 64), (3, 128), (4, 128), (8, 128)]; PRUNE = [0, 16, 32, 48, 64]
KVO = [(b, g, p) for b, g in KV_OPTS for p in PRUNE]; REFKV = (8, 128, 0)
cfg = F.load_cfg(); LIN = cfg['linear']; CONST = F.const_bytes(cfg)
WB = {(lin, b): F.w_cost(cfg, lin, b) for lin in LIN for b in (2, 3, 4)}


def kv_tok(part, b, g, p):
    """layout sp3 bytes per token of one layer's K or V (8 heads)."""
    k, v = KL.layer_bytes(b, b, g, g, 128 - p, 128 - p, 'sp3')
    return k if part == 'k' else v


def arch_of(w, k, v):
    """w: {lin: [bits]*L}; k, v: [(b, g, p)]*L"""
    return dict(q=dict(w={l: list(w[l]) for l in LIN}, k=[[b, g] for b, g, _ in k], v=[[b, g] for b, g, _ in v]), p=dict(k=[p for *_, p in k], v=[p for *_, p in v]))


def parts(arch):
    k = [(b, g, p) for (b, g), p in zip(arch['q']['k'], arch['p']['k'])]; v = [(b, g, p) for (b, g), p in zip(arch['q']['v'], arch['p']['v'])]
    return k, v


def wbytes(arch): return sum(WB[lin, b] for lin in LIN for b in arch['q']['w'][lin])
def kvtok(arch):
    k, v = parts(arch); return sum(kv_tok('k', *o) for o in k) + sum(kv_tok('v', *o) for o in v)
def kvlayout_check(arch):
    k, v = parts(arch); c = dict(kb=[o[0] for o in k], vb=[o[0] for o in v], kg=[o[1] for o in k], vg=[o[1] for o in v], kp=[o[2] for o in k], vp=[o[2] for o in v], think=True)
    return KL.kv_bytes_per_token(c, 'sp3')


def uni(w, ko, vo): return arch_of({l: [w] * L for l in LIN}, [ko] * L, [vo] * L)


# ---------------------------------------------------------------- tiers
def overheads(T):
    """Q-036: overhead = KV-independent part c. Fit non_weight = c + slope * kvlayout bytes/token over the probe rows (6 rows, 3 configs x B 1/24).
    Free-slope least squares (the engine's slope is 2 x 32 x Tmax, not the 32 x RES assumed in Q-036, see report exec_5); c is the same for every B."""
    xs, ys = [], []
    for r in T:
        a_ = uni(*{'cheapest': (2, (2, 128, 0), (2, 128, 0)), 'w4kv2': (4, (2, 128, 0), (2, 128, 0)), 'w4kv4': (4, (4, 128, 0), (4, 128, 0))}[r['cfg']])
        xs.append(kvtok(a_)); ys.append(r['non_weight'])
    A = np.array([[1.0, x] for x in xs]); sol, *_ = np.linalg.lstsq(A, np.array(ys, float), rcond=None); c = float(sol[0])
    global FIT; FIT = dict(c=c, slope=float(sol[1]), resid=[float(y - c - sol[1] * x) for x, y in zip(xs, ys)], x=xs, y=ys)
    return {B: (c, c, c) for B in sorted({r['B'] for r in T})}


def deployed(arch, B, OV): return CONST + wbytes(arch) + B * RES * kvtok(arch) + OV[B][0]


# ---------------------------------------------------------------- DP-MCKP over modules [(name, [(option, cost_bytes, value)])]
def mckp(mods, budget, unit):
    U = int(budget // unit)
    if U < 0: return None
    INF = 1e30; best = np.zeros(U + 1); choice = []
    for name, opts in mods:
        new = np.full(U + 1, INF); ch = np.zeros(U + 1, np.int16)
        for i, (o, c, val) in enumerate(opts):
            cu = int(math.ceil(c / unit))
            if cu > U: continue
            cand = np.full(U + 1, INF); cand[cu:] = best[:U + 1 - cu] + val
            m = cand < new; new[m] = cand[m]; ch[m] = i
        best = new; choice.append(ch)
    u = int(np.argmin(best))
    if best[u] >= INF / 2: return None
    sel = {}; val = best[u]
    for (name, opts), ch in zip(reversed(mods), reversed(choice)):
        i = int(ch[u]); sel[name] = opts[i][0]; u -= int(math.ceil(opts[i][1] / unit))
    return sel, float(val)


def modules(B, cost_w, cost_kv):
    """cost_w[(l, lin, b)], cost_kv[(l, part, b, g, p)] -> MCKP modules with byte costs at batch B."""
    M = []
    for l in range(L):
        for lin in LIN: M.append((('w', l, lin), [(b, WB[lin, b], cost_w[l, lin, b]) for b in (2, 3, 4)]))
        for part in 'kv': M.append(((part, l), [(o, B * RES * kv_tok(part, *o), cost_kv[(l, part) + o]) for o in KVO]))
    return M


def sel_arch(sel):
    w = {lin: [sel['w', l, lin] for l in range(L)] for lin in LIN}
    return arch_of(w, [sel['k', l] for l in range(L)], [sel['v', l] for l in range(L)])


def solve(B, cap, OV, cost_w, cost_kv, unit):
    r = mckp(modules(B, cost_w, cost_kv), int(cap - CONST - OV[B][0]), unit)
    if r is None: return None
    arch = sel_arch(r[0]); return dict(arch=arch, objective=r[1], deployed=deployed(arch, B, OV))


# ---------------------------------------------------------------- costs
def load_jmarg(d):
    cw, ck = {}, {}
    for f in sorted(glob.glob(f'{d}/L*.jsonl')):
        for ln in open(f):
            r = json.loads(ln)
            if r['part'] == 'w': cw[r['layer'], r['linear'], r['bits']] = max(r['marg'], 0.)
            elif r['part'] in ('k', 'v'): ck[r['layer'], r['part'], r['bits'], r['group'], r['prune']] = max(r['marg'], 0.)
    for l in range(L):
        for lin in LIN: cw[l, lin, 4] = 0.
        for part in 'kv': ck[(l, part) + REFKV] = 0.
    return cw, ck


def load_scores(d, key):
    sw, sk = {}, {}
    for f in sorted(glob.glob(f'{d}/L*.jsonl')):
        for ln in open(f):
            r = json.loads(ln)
            if r['part'] == 'w': sw.setdefault((r['layer'], r['linear'], r['bits']), []).append(r[key])
            else: sk.setdefault((r['layer'], r['part'], r['bits'], r['group'], r['prune']), []).append(r[key])
    m = lambda D: {k: float(np.mean(v)) for k, v in D.items()}
    return m(sw), m(sk), {k: len(v) for k, v in list(sw.items())[:1] + list(sk.items())[:1]}


def complete(cw, ck):
    return all((l, lin, b) in cw for l in range(L) for lin in LIN for b in (2, 3, 4)) and all((l, p) + o in ck for l in range(L) for p in 'kv' for o in KVO)


# ---------------------------------------------------------------- uniform (arm 1)
def uniform(B, cap, OV):
    c = []
    for w in (2, 3, 4):
        for ko in KVO:
            for vo in KVO:
                ar = uni(w, ko, vo); m = deployed(ar, B, OV)
                if m <= cap: c.append((m, w, -ko[2], ko, vo, ar))
    if not c: return None
    c.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True); m, w, _, ko, vo, ar = c[0]
    ties = [(t[1], t[3], t[4]) for t in c if t[0] == m]
    return dict(arch=ar, deployed=m, rule=f'W{w} K{ko} V{vo}', ties=ties)


# ---------------------------------------------------------------- split grid (arm 3)
def axis_front(B, cw, ck, axis, npts, unit):
    """search_mckp per-axis DP front at npts budgets spanning the axis' cost range; the other axis at the reference."""
    if axis == 'w':
        mods = [(('w', l, lin), [(b, WB[lin, b], cw[l, lin, b]) for b in (2, 3, 4)]) for l in range(L) for lin in LIN]
    else:
        mods = [((part, l), [(o, RES * kv_tok(part, *o), ck[(l, part) + o]) for o in KVO]) for l in range(L) for part in 'kv']
    lo = sum(min(c for _, c, _ in o) for _, o in mods); hi = sum(max(c for _, c, _ in o) for _, o in mods); out = []
    for t in np.linspace(lo, hi, npts):
        r = mckp(mods, int(t) + unit * len(mods), unit)
        if r: out.append(r[0])
    uniq = {json.dumps(sorted((str(k), v) for k, v in s.items())): s for s in out}
    return list(uniq.values())


def grid_pairs(tiers, OV, cw, ck, unit):
    WF = axis_front(1, cw, ck, 'w', a.NW, unit); KF = axis_front(1, cw, ck, 'kv', a.NKV, unit // 64); pairs = {}
    for t, (B, cap) in tiers.items():
        for i, sw in enumerate(WF):
            best = None
            for j, sk in enumerate(KF):
                ar = sel_arch({**sw, **sk}); m = deployed(ar, B, OV)
                if m <= cap and (best is None or m > best[0]): best = (m, j, ar)
            if best: pairs[f'g_w{i}_kv{best[1]}'] = dict(arch=best[2], tiers=pairs.get(f'g_w{i}_kv{best[1]}', {}).get('tiers', []) + [t])
    return pairs


# ---------------------------------------------------------------- self-test (synthetic costs)
if a.selftest:
    OV = {1: (0.2 * GiB, 0, 0), 24: (0.8 * GiB, 0, 0)}; rng = np.random.default_rng(0)
    cw = {(l, lin, b): (4 - b) * rng.random() * 1e-3 for l in range(L) for lin in LIN for b in (2, 3, 4)}
    ck = {(l, p) + o: (8 - o[0]) * 1e-4 * rng.random() + o[2] * 1e-5 for l in range(L) for p in 'kv' for o in KVO}
    cap = deployed(uni(3, (4, 128, 0), (4, 128, 0)), 24, OV); r = solve(24, cap, OV, cw, ck, a.unit)
    u = uniform(24, cap, OV); ex = kvlayout_check(r['arch']) == kvtok(r['arch'])
    obj = sum(cw[l, lin, b] for lin in LIN for l, b in enumerate(r['arch']['q']['w'][lin])) + sum(ck[(l, p) + o] for p, os_ in zip('kv', parts(r['arch'])) for l, o in enumerate(os_))
    # brute check of the DP on a tiny instance (3 modules)
    tiny = [(('m', i), [(j, int(c), float(v)) for j, (c, v) in enumerate(zip(rng.integers(1, 9, 4) * a.unit, rng.random(4)))]) for i in range(3)]
    import itertools
    bud = 12 * a.unit; bf = min((sum(o[2] for o in comb), comb) for comb in itertools.product(*[o for _, o in tiny]) if sum(o[1] for o in comb) <= bud)
    dp = mckp(tiny, bud, a.unit)
    print(json.dumps(dict(dp_fits=r['deployed'] <= cap, dp_obj_matches=abs(obj - r['objective']) < 1e-9, uniform=u['rule'], uniform_fits=u['deployed'] <= cap,
                          dp_beats_uniform_obj=r['objective'] <= sum(cw[l, lin, int(u['rule'][1])] for l in range(L) for lin in LIN) + 72 * 0, kvlayout_exact=ex,
                          tiny_dp=dp[1], tiny_brute=bf[0], tiny_ok=abs(dp[1] - bf[0]) < 1e-12)))
    sys.exit(0)

# ---------------------------------------------------------------- main
TJ = json.load(open(a.tiers)); OV = overheads(TJ)
D = lambda n, B: deployed(uni(*{'cheapest': (2, (2, 128, 0), (2, 128, 0)), 'w4kv2': (4, (2, 128, 0), (2, 128, 0)), 'w4kv4': (4, (4, 128, 0), (4, 128, 0))}[n]), B, OV)
TIERS = dict(T1=(1, 0.85 * D('w4kv2', 1)), T24a=(24, (D('w4kv2', 24) + D('w4kv4', 24)) / 2), T24c=(24, (D('cheapest', 24) + D('w4kv2', 24)) / 2))
CAP = {t: (B, TOL * c) for t, (B, c) in TIERS.items()}
res = dict(fit=FIT, overhead_gib={B: [x / GiB for x in v] for B, v in OV.items()}, tiers={t: dict(B=B, tier_gib=c / GiB, cap_gib=TOL * c / GiB) for t, (B, c) in TIERS.items()},
           frozen_p1={'T1': 5.387, 'T24a': 18.49, 'T24c': 14.13}, deployed_defining={n: {B: D(n, B) / GiB for B in (1, 24)} for n in ('cheapest', 'w4kv2', 'w4kv4')}, picks={}, missing=[])
for t, (B, cap) in CAP.items():
    u = uniform(B, cap, OV); res['picks'][f'{t}/uniform'] = u
    if a.jmarg:
        cw, ck = load_jmarg(a.jmarg)
        if complete(cw, ck): res['picks'][f'{t}/knap'] = solve(B, cap, OV, cw, ck, a.unit)
        else: res['missing'].append(f'{t}/knap (marginals incomplete)')
    if a.scores:
        for arm, key in (('knap_long', 'dnll_long'), ('knap_short', 'dnll_short')):
            sw, sk, _ = load_scores(a.scores, key)
            if complete(sw, sk): res['picks'][f'{t}/{arm}'] = solve(B, cap, OV, sw, sk, a.unit)
            else: res['missing'].append(f'{t}/{arm} (scores incomplete)')
    if t != 'T1': res['missing'].append(f'{t}/prog (arm 6 not built on engine93sp3)')
if a.jmarg and complete(*load_jmarg(a.jmarg)):
    cw, ck = load_jmarg(a.jmarg)
    if a.grid_out:
        gp = grid_pairs(CAP, OV, cw, ck, a.unit); json.dump([dict(name=k, arch=v['arch'], tiers=v['tiers']) for k, v in gp.items()], open(a.grid_out, 'w'))
        res['grid_pairs'] = {k: v['tiers'] for k, v in gp.items()}
    if a.grid_J:
        GJ = {r['name']: r['J'] for r in json.load(open(a.grid_J))}; GP = {r['name']: r for r in json.load(open(a.grid_out))}
        for t, (B, cap) in CAP.items():
            c = [(GJ[n], n) for n, r in GP.items() if n in GJ and deployed(r['arch'], B, OV) <= cap]
            if c: j, n = min(c); res['picks'][f'{t}/grid'] = dict(arch=GP[n]['arch'], J=j, name=n, deployed=deployed(GP[n]['arch'], B, OV), n_candidates=len(c))
for k, v in res['picks'].items():
    if v is None: continue
    t = k.split('/')[0]; B, cap = CAP[t]; v['deployed_gib'] = v['deployed'] / GiB; v['over_tier_pct'] = 100 * (v['deployed'] / TIERS[t][1] - 1); v['kvlayout_exact'] = kvlayout_check(v['arch']) == kvtok(v['arch'])
    json.dump(dict(tier=t, B=B, **v), open(f"{a.out}/{k.replace('/', '_')}.json", 'w'))
json.dump({k: ({kk: vv for kk, vv in v.items() if kk != 'arch'} if isinstance(v, dict) else v) if k == 'picks' else v for k, v in res.items()} | {'picks': {k: None if v is None else {kk: vv for kk, vv in v.items() if kk != 'arch'} for k, v in res['picks'].items()}},
          open(f'{a.out}/picks.json', 'w'), indent=1, default=str)
print(json.dumps(dict(tiers=res['tiers'], picks={k: None if v is None else (round(v['deployed_gib'], 4), v.get('rule', v.get('objective'))) for k, v in res['picks'].items()}, missing=res['missing']), default=str))
