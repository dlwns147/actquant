"""E-0153 p2: accuracy gap = cap gap + W gap; length/hazard as signal. CPU, stored rows only.
usage: ana_p2.py arms2.json  (from plans_p2.py)  -> results/p2_*.csv/json"""
import json, sys, collections, itertools, numpy as np, csv
S = json.load(open(sys.argv[1])); NB = 32; BIN = 512; CAP = 16384
p1 = json.load(open('results/p1_pairs.json')); p1sc = json.load(open('results/p1_scores.json'))['plans']
eqbyte = {frozenset((r['A'], r['B'])) for r in p1}
name = {pid: v['name'] for pid, v in p1sc.items()}
rng = np.random.default_rng(0)
# ---------- cells per (plan, contest)
plans = collections.OrderedDict(); armrows = {}
for a in S:
    if a['pid'] is None or a['cap'] != CAP: continue
    for r in a['rows']:
        ct = 'zebra' if r[0].startswith('zebra') else 'math'
        p = plans.setdefault((a['pid'], ct), dict(pid=a['pid'], ct=ct, W=a['W'], bits=a['bits'], cells={}, files=set()))
        p['files'].add(a['key']); key = (r[0], r[1], r[2])
        if key in p['cells']: continue
        # r = id,k,seed,value,cap,n_gen,onset,finish,hitcap-consistent,exact
        p['cells'][key] = dict(v=r[3], cap=r[4], ng=r[5], on=r[6], f=a['key'], ex=r[9])
for (pid, ct), p in plans.items():
    p['name'] = name.get(pid) or sorted(p['files'])[0].split('/')[1]
    p['fp32'] = bool(p['bits']) and all(b == 32 for b in p['bits'])
def arrs(p, keys):
    c = [p['cells'][k] for k in keys]
    v = np.array([x['v'] for x in c]); cap = np.array([x['cap'] for x in c], float); ng = np.array([x['ng'] for x in c], float)
    return v, cap, ng, c
# ---------- step 1: counts. capped-correct, capped-wrong, finished-wrong, finished-correct (math: value 0/1; zebra: cell_acc fractional -> use exact==1 as R)
rows1 = []
tot = collections.Counter()
for (pid, ct), p in plans.items():
    by = collections.defaultdict(collections.Counter)
    for k, x in p['cells'].items():
        R = (x['v'] == 1.0) if ct == 'math' else (x['ex'] == 1.0)
        kind = ('CC' if R else 'CW') if x['cap'] else ('FC' if R else 'FW')
        for g in (('all',), (k[1],)): by[g][kind] += 1
        tot[(ct, kind)] += 1
        if x['cap'] and x['v'] > 0: tot[(ct, 'cap_with_positive_value')] += 1
    for g, c in by.items():
        n = sum(c.values()); rows1.append([p['name'], pid, ct, g[0], n, c['CC'], c['CW'], c['FW'], c['FC'], round(100 * c['FC'] / n, 2), round(100 * (c['CC'] + c['CW']) / n, 2), round(100 * c['FW'] / n, 2)])
with open('results/p2_counts.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['plan', 'pid', 'contest', 'seed_k', 'n', 'capped_correct', 'capped_wrong', 'finished_wrong', 'finished_correct', 'acc_pct', 'cap_pct', 'W_pct']); w.writerows(rows1)
json.dump({f'{k[0]}:{k[1]}': v for k, v in tot.items()}, open('results/p2_totals.json', 'w'), indent=1)
print('totals', dict(tot))
# ---------- pair statistics
def cl(d, ids):
    u, inv = np.unique(ids, return_inverse=True); Sg = np.bincount(inv, d); Ng = np.bincount(inv).astype(float); G = len(u); m = d.mean()
    se = np.sqrt(G / max(G - 1, 1) * ((Sg - m * Ng) ** 2).sum()) / len(d); return m, se
def re_pool(est, se):
    est, se = np.array(est), np.array(se)
    if len(est) == 1: return est[0], se[0], 0.0
    w = 1 / se ** 2; fe = (w * est).sum() / w.sum(); Q = (w * (est - fe) ** 2).sum(); k = len(est)
    tau2 = max(0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); wr = 1 / (se ** 2 + tau2)
    return (wr * est).sum() / wr.sum(), np.sqrt(1 / wr.sum()), np.sqrt(tau2)
def hz(ng, cap):
    b = np.minimum((ng.astype(int) - 1) // BIN, NB - 1); y = (np.arange(NB)[None, :] <= b[:, None]).astype(float)
    y[cap > 0] = 1.0; d = np.zeros((len(ng), NB)); fin = cap == 0; d[np.where(fin)[0], b[fin]] = 1; return d, y
def mh_loghr(dA, yA, dB, yB):
    num = (dA * yB / np.maximum(yA + yB, 1e-9)).sum(-1); den = (dB * yA / np.maximum(yA + yB, 1e-9)).sum(-1); return np.log(np.maximum(num, 1e-9) / np.maximum(den, 1e-9))
def pair(pa, pb, minc=100):
    keys = sorted(set(pa['cells']) & set(pb['cells']))
    if len(keys) < minc: return None
    va, ca, ga, xa = arrs(pa, keys); vb, cb, gb, xb = arrs(pb, keys); ids = np.array([k[0] for k in keys])
    fa = np.array([x['f'] for x in xa]); fb = np.array([x['f'] for x in xb])
    Wa = (1 - ca) * (1 - va); Wb = (1 - cb) * (1 - vb)        # finished-and-not-correct mass (zebra: fractional)
    Fa = ca * (1 - va); Fb = cb * (1 - vb)                      # capped and scored wrong (= cap rate when capped rows score 0)
    met = {'acc': va - vb, 'cap': Fb - Fa, 'W': Wb - Wa}       # >0 : A better
    out = dict(n=len(keys), items=len(set(ids)))
    for m, d in met.items(): mu, se = cl(d, ids); out[m] = mu * 100; out[m + '_se'] = se * 100
    # bundles = (file A, file B): random-effects tau for each metric
    bund = collections.defaultdict(list)
    for i in range(len(keys)): bund[(fa[i], fb[i])].append(i)
    out['n_bundles'] = len(bund)
    for m, d in met.items():
        est, se = [], []
        for ix in bund.values():
            ix = np.array(ix)
            if len(set(ids[ix])) < 20: continue
            mu, s = cl(d[ix], ids[ix]); est.append(mu * 100); se.append(max(s * 100, 1e-6))
        if est: r, s_, t = re_pool(est, se); out[m + '_re'] = r; out[m + '_re_se'] = s_; out[m + '_tau'] = t
        else: out[m + '_re'] = out[m]; out[m + '_re_se'] = out[m + '_se']; out[m + '_tau'] = 0.0
    out['capA'] = ca.mean() * 100; out['capB'] = cb.mean() * 100; out['WA'] = Wa.mean() * 100; out['WB'] = Wb.mean() * 100
    out['accA'] = va.mean() * 100; out['accB'] = vb.mean() * 100
    # length: restricted mean (tokens, capped rows = 16384), A shorter = better sign +
    rm = np.minimum(gb, CAP) - np.minimum(ga, CAP); mu, se = cl(rm, ids); out['rmst'] = mu; out['rmst_se'] = se; out['lenA'] = np.minimum(ga, CAP).mean(); out['lenB'] = np.minimum(gb, CAP).mean()
    # hazard: Mantel-Haenszel log hazard ratio of finishing, A over B, item-cluster bootstrap
    dA, yA = hz(ga, ca); dB, yB = hz(gb, cb); u, inv = np.unique(ids, return_inverse=True); G = len(u)
    agg = lambda M: np.array([np.bincount(inv, M[:, j], minlength=G) for j in range(NB)]).T
    DA, YA, DB, YB = agg(dA), agg(yA), agg(dB), agg(yB); ix = rng.integers(0, G, (600, G))
    lh = mh_loghr(DA.sum(0), YA.sum(0), DB.sum(0), YB.sum(0)); bs = mh_loghr(DA[ix].sum(1), YA[ix].sum(1), DB[ix].sum(1), YB[ix].sum(1))
    out['loghr'] = float(lh); out['loghr_se'] = float(bs.std(ddof=1))
    out['_cells'] = (keys, ca, cb, xa, xb)
    return out
def label(pa, pb):
    if pa['ct'] != pb['ct']: return None
    if pa['fp32'] and not pb['fp32'] and pa['W'] == pb['W']: return ('fp32 state vs plan', pb, pa)     # (set, better-candidate-first ordering irrelevant)
    if pb['fp32'] and not pa['fp32'] and pa['W'] == pb['W']: return ('fp32 state vs plan', pa, pb)
    if pa['W'] == pb['W'] and frozenset((pa['pid'], pb['pid'])) in eqbyte: return ('equal-byte plan pair', pa, pb)
    if pa['bits'] == pb['bits'] and pa['W'] != pb['W']: return ('KV contrast (same state)', pa, pb)
    return None
L = list(plans.values()); res = []
for pa, pb in itertools.combinations(L, 2):
    lb = label(pa, pb)
    if not lb: continue
    r = pair(lb[1], lb[2])
    if r is None: continue
    r.update(kind=lb[0], contest=pa['ct'], A=lb[1]['name'], B=lb[2]['name'], pidA=lb[1]['pid'], pidB=lb[2]['pid'], fp32A=lb[1]['fp32'], fp32B=lb[2]['fp32'])
    res.append(r)
print(len(res), 'pairs', collections.Counter(r['kind'] + '/' + r['contest'] for r in res))
# ---------- E-0142: QQ vs FF (conditioned on open-at-4096 units, a selected set)
arm = {a['key']: a for a in S}
if 'E0142/QQ' in arm:
    def cellsof(a): return {(r[0], r[1], r[2]): dict(v=r[3], cap=r[4], ng=r[5], on=r[6], f=a['key'], ex=r[9]) for r in a['rows']}
    q = dict(pid='QQ', ct='math', name='E0142 QQ (7MB carried state)', cells=cellsof(arm['E0142/QQ']), fp32=False, W=None, bits=None)
    f = dict(pid='FF', ct='math', name='E0142 FF (fp32 state from t0)', cells=cellsof(arm['E0142/FF']), fp32=True, W=None, bits=None)
    r = pair(f, q, minc=50)
    r.update(kind='E-0142 large contrast', contest='math', A=f['name'], B=q['name'], pidA='FF', pidB='QQ', fp32A=True, fp32B=False); res.append(r)
# ---------- write
cols = ['kind', 'contest', 'A', 'B', 'pidA', 'pidB', 'n', 'items', 'n_bundles', 'accA', 'accB', 'capA', 'capB', 'WA', 'WB', 'acc', 'acc_se', 'acc_re', 'acc_re_se', 'acc_tau', 'cap', 'cap_se', 'cap_re', 'cap_re_se', 'cap_tau', 'W', 'W_se', 'W_re', 'W_re_se', 'W_tau',
        'loghr', 'loghr_se', 'rmst', 'rmst_se', 'lenA', 'lenB']
with open('results/p2_pairs.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(cols)
    for r in res: w.writerow([round(r[c], 4) if isinstance(r[c], float) else r[c] for c in cols])
import pickle; pickle.dump(res, open(sys.argv[2], 'wb'))
