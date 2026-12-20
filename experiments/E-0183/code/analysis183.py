"""E-0183 analysis: reads /SSD/actquant_rloop/E-0183/score/pu_<arm>_<panel>.jsonl; item-paired bootstrap (4000, seed 183, percentile 95%); writes results/analysis183.json + prints tables and the frozen-rule outcomes.
usage: analysis183.py [outjson]"""
import json, sys, os, numpy as np
S = '/SSD/actquant_rloop/E-0183/score'; rng_seed = 183; NB = 4000
def load(arm, panel):
    f = f'{S}/pu_{arm}_{panel}.jsonl'
    if not os.path.exists(f): return None
    return {r['id']: r for r in map(json.loads, open(f)) if True}
def vec(d, ids, key):
    return np.array([float(d[i][key]) for i in ids])
def boot(a, b, ids_n):
    rng = np.random.default_rng(rng_seed); d = a - b; ix = rng.integers(0, ids_n, (NB, ids_n)); m = d[ix].mean(1) * 100
    return float(d.mean() * 100), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def stats(d, task):
    ids = sorted(d); v = vec(d, ids, 'value'); cap = vec(d, ids, 'hit_cap'); fin = cap == 0
    o = dict(n=len(ids), acc=100 * v.mean(), cap=100 * cap.mean(), fin_n=int(fin.sum()), fin_acc=100 * v[fin].mean() if fin.any() else None)
    if task == 'zebra':
        p = vec(d, ids, 'parsed'); o['ret_all'] = 100 * p.mean(); o['ret_fin'] = 100 * p[fin].mean() if fin.any() else None
    return o
def paired(d1, d2, key):
    ids = sorted(set(d1) & set(d2)); assert len(ids) == len(d1) == len(d2), (len(ids), len(d1), len(d2)); return boot(vec(d1, ids, key), vec(d2, ids, key), len(ids))
res = dict(arms={}, contrasts={})
B = ['HX1017', 'B2T', 'B2old', 'H0_5', 'H6_11', 'H12_17', 'H18_23', 'CTRL']; C = ['HX1017', 'C5q', 'DB7T', 'B2cT']
data = {}
for panel, task, arms in (('math200', 'math', B + ['C5q', 'DB7T', 'B2cT']), ('zebra546', 'zebra', B), ('zebra150', 'zebra', C)):
    for a in arms:
        d = load(a, panel)
        if d is None: continue
        data[(a, panel)] = d; res['arms'][f'{a}|{panel}'] = stats(d, task)
def con(a, b, panel, task):
    if (a, panel) not in data or (b, panel) not in data: return None
    o = dict(acc=paired(data[(a, panel)], data[(b, panel)], 'value'), cap=paired(data[(a, panel)], data[(b, panel)], 'hit_cap'))
    if task == 'zebra': o['ret_all'] = paired(data[(a, panel)], data[(b, panel)], 'parsed')
    return o
for panel, task, pairs in (('math200', 'math', [(a, 'HX1017') for a in B[1:] + ['C5q', 'DB7T', 'B2cT']] + [(a, 'B2T') for a in B[3:] + ['B2cT']] + [('C5q', 'DB7T'), ('C5q', 'B2cT'), ('B2cT', 'DB7T'), ('B2old', 'B2T'), ('CTRL', 'B2T')] + [(a, 'CTRL') for a in B[3:7]]),
                           ('zebra546', 'zebra', [(a, 'HX1017') for a in B[1:]] + [(a, 'B2T') for a in B[3:]] + [(a, 'CTRL') for a in B[3:7]] + [('B2old', 'B2T')]),
                           ('zebra150', 'zebra', [('C5q', 'HX1017'), ('C5q', 'DB7T'), ('DB7T', 'HX1017'), ('B2cT', 'HX1017'), ('C5q', 'B2cT')])):
    for a, b in pairs:
        c = con(a, b, panel, task)
        if c: res['contrasts'][f'{a}-{b}|{panel}'] = c
def tf(x): return 'None' if x is None else f'{x:.1f}'
for k, v in res['arms'].items(): print(k, {a: (round(b, 1) if isinstance(b, float) else b) for a, b in v.items()})
for k, v in res['contrasts'].items(): print(k, {a: [round(x, 1) for x in b] for a, b in v.items()})
# ---- frozen rules
rules = {}
A_ = res['arms']; Cn = res['contrasts']
def has(k): return k in Cn
for blk in ('H0_5', 'H6_11', 'H12_17', 'H18_23'):
    kz = f'{blk}|zebra546'
    if kz not in A_ or f'HX1017|zebra546' not in A_: continue
    hx = A_['HX1017|zebra546']; h = A_[kz]; r = {}
    r['a_ret_vs_B2T'] = Cn.get(f'{blk}-B2T|zebra546', {}).get('ret_all'); r['a'] = bool(r['a_ret_vs_B2T'] and r['a_ret_vs_B2T'][1] > 0)
    r['b_ret_vs_CTRL'] = Cn.get(f'{blk}-CTRL|zebra546', {}).get('ret_all'); r['b'] = bool(r['b_ret_vs_CTRL'] and r['b_ret_vs_CTRL'][1] > 0)
    r['c'] = bool(h['ret_fin'] is not None and h['ret_fin'] >= 0.95 * hx['ret_fin'] and h['ret_all'] >= 0.95 * hx['ret_all'])
    cc = Cn.get(f'{blk}-HX1017|zebra546', {}).get('cap'); r['d_cap_vs_HX'] = cc; r['d'] = bool(cc and not (cc[1] > 0))
    mm = Cn.get(f'{blk}-HX1017|math200', {}).get('acc'); r['e_math_vs_HX'] = mm; r['e'] = bool(mm and mm[1] > 0)
    gap = hx['ret_all'] - A_['B2T|zebra546']['ret_all'] if 'B2T|zebra546' in A_ else None
    r['closure_ret_all'] = None if not gap else (h['ret_all'] - A_['B2T|zebra546']['ret_all']) / gap
    r['verdict'] = 'restores retention' + (' + MATH' if r['e'] else ' (no MATH gain)') if (r['a'] and r['b'] and r['c'] and r['d']) else 'not restored'
    rules[blk] = r
if 'C5q|math200' in A_:
    r = {}
    m1 = Cn.get('C5q-DB7T|math200', {}).get('acc'); m2 = Cn.get('C5q-HX1017|math200', {}).get('acc'); z = Cn.get('C5q-HX1017|zebra150', {}); zd = Cn.get('C5q-DB7T|zebra150', {})
    r['math_vs_DB7T'] = m1; r['math_vs_HX1017'] = m2
    def nz(z):
        if not z: return None
        return dict(acc=z['acc'], acc_ok=bool(z['acc'][1] > -3), ret=z['ret_all'], ret_ok=bool(not (z['ret_all'][2] < 0)), cap=z['cap'], cap_ok=bool(not (z['cap'][1] > 0)))
    r['zebra_vs_HX1017'] = nz(z); r['zebra_vs_DB7T'] = nz(zd)
    zl = r['zebra_vs_HX1017']; no_loss = bool(zl and zl['acc_ok'] and zl['ret_ok'] and zl['cap_ok'])
    adv = bool(m1 and m2 and m1[1] > 0 and m2[1] > 0 and no_loss); lose = bool((m1 and m1[2] < 0) or (m2 and m2[2] < 0)); r['no_zebra_loss_vs_HX1017'] = no_loss
    r['verdict'] = 'advances' if adv else ('loses' if lose else 'unresolved'); rules['C5q'] = r
print(json.dumps(rules, indent=1))
res['rules'] = rules; json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else '/SSD/actquant_rloop/E-0183/analysis183.json', 'w'), indent=1)
