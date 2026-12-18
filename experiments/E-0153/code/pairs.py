"""E-0153 p1 steps 1-3: equal-byte equal-KV pairs, paired accuracy diff with item-cluster SE and between-job (bundle) variation."""
import json, hashlib, collections, itertools, sys, numpy as np
inv = json.load(open(sys.argv[1]))
ITEMS = '31f580'
plans = collections.OrderedDict()
for k, a in inv.items():
    if a['bits'] is None or a['W'] is None or a['cap'] != 16384: continue
    ids = sorted(set(r['id'] for r in a['rows']))
    iset = hashlib.md5(json.dumps(ids).encode()).hexdigest()[:6]
    if iset != ITEMS: continue
    pid = hashlib.md5((json.dumps(a['W']) + json.dumps(a['bits'])).encode()).hexdigest()[:6]
    p = plans.setdefault(pid, dict(pid=pid, bits=a['bits'], W=a['W'], bytes=a['state_bytes'], files={}))
    p['files'][k] = a
# cells per plan: (id, seed) -> (value, cap, rep64, n_gen, file); keep first file in sorted order if duplicate cell
for pid, p in plans.items():
    cells = {}; dup = 0
    for fk in sorted(p['files']):
        for r in p['files'][fk]['rows']:
            key = (r['id'], r['seed'])
            if key in cells: dup += 1; continue
            cells[key] = dict(v=r['value'], cap=r['cap'], rep=r['rep64'], ng=r['n_gen'], f=fk)
    p['cells'] = cells; p['dup'] = dup
    p['name'] = sorted(p['files'])[0].split('/')[1]
def diff(pa, pb):
    """bundle = (file of A, file of B) share cells; item-cluster SE per bundle; random-effects over bundles."""
    common = set(pa['cells']) & set(pb['cells'])
    if not common: return None
    bund = collections.defaultdict(lambda: collections.defaultdict(list))
    for key in common:
        a, b = pa['cells'][key], pb['cells'][key]
        bund[(a['f'], b['f'])][key[0]].append(a['v'] - b['v'])
    rows = []
    for bk, d in bund.items():
        items = np.array([np.mean(v) for v in d.values()])
        if len(items) < 20: continue
        rows.append((bk, len(items), sum(len(v) for v in d.values()), items.mean() * 100, items.std(ddof=1) / np.sqrt(len(items)) * 100))
    if not rows: return None
    # per-item overall (cluster over items across all cells)
    byitem = collections.defaultdict(list)
    for key in common:
        byitem[key[0]].append(pa['cells'][key]['v'] - pb['cells'][key]['v'])
    it = np.array([np.mean(v) for v in byitem.values()])
    d_all = it.mean() * 100; se_all = it.std(ddof=1) / np.sqrt(len(it)) * 100
    est = np.array([r[3] for r in rows]); se = np.array([r[4] for r in rows])
    out = dict(n_cells=len(common), n_bundles=len(rows), d_all=d_all, se_all=se_all, bundles=[(r[0][0].split('/')[1], r[0][1].split('/')[1], r[1], r[2], round(r[3], 2), round(r[4], 2)) for r in rows])
    if len(rows) > 1:
        w = 1 / se**2; fe = (w * est).sum() / w.sum(); Q = (w * (est - fe)**2).sum(); k = len(rows)
        tau2 = max(0, (Q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
        wr = 1 / (se**2 + tau2); re = (wr * est).sum() / wr.sum(); se_re = np.sqrt(1 / wr.sum())
        out.update(d_re=re, se_re=se_re, Q=Q, tau=np.sqrt(tau2))
    else: out.update(d_re=est[0], se_re=se[0], Q=0, tau=0)
    ca = np.mean([pa['cells'][k_]['cap'] for k_ in common]); cb = np.mean([pb['cells'][k_]['cap'] for k_ in common])
    ra = np.mean([pa['cells'][k_]['rep'] for k_ in common]); rb = np.mean([pb['cells'][k_]['rep'] for k_ in common])
    la = np.mean([pa['cells'][k_]['ng'] for k_ in common]); lb = np.mean([pb['cells'][k_]['ng'] for k_ in common])
    out.update(cap=(ca * 100, cb * 100), rep=(ra * 100, rb * 100), ng=(la, lb))
    return out
pairs = []
L = list(plans.values())
for a, b in itertools.combinations(L, 2):
    if a['W'] != b['W']: continue
    if abs(a['bytes'] - b['bytes']) / max(a['bytes'], b['bytes']) > 0.002: continue
    d = diff(a, b)
    if d is None: continue
    pairs.append(dict(A=a['pid'], B=b['pid'], nameA=a['name'], nameB=b['name'], bytesA=a['bytes'], bytesB=b['bytes'], **d))
print(len(L), 'plans on items', ITEMS, ';', len(pairs), 'pairs with cells')
pl = {p['pid']: dict(name=p['name'], bytes=p['bytes'], W=p['W'], bits=p['bits'], files=sorted(p['files']), n_cells=len(p['cells']), dup=p['dup'], seeds=sorted(set(k[1] for k in p['cells']))[:3] + ['..'],
        acc=float(np.mean([c['v'] for c in p['cells'].values()]) * 100)) for p in plans.values()}
json.dump(dict(plans=pl, pairs=pairs), open(sys.argv[2], 'w'), default=float)
