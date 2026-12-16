"""p39 step 1 (run in gs15 container, cwd E-0132): compare rerun pm.jsonl against original pm files by (id,k).
usage: python3 p39_div.py <rerun_tag> <orig_tag>[,<orig_tag>...]  -> JSON on stdout"""
import sys, json, statistics as st
def load(t):
    d = {}
    for l in open(f'acc12/{t}_pm.jsonl'):
        r = json.loads(l); d[(r['id'], r['k'])] = r
    return d
new = load(sys.argv[1]); old = {}
for t in sys.argv[2].split(','): old.update(load(t))
out = dict(n_new=len(new), n_matched=0, identical=0, per_k={}, first_div=[]); 
for key, r in new.items():
    o = old.get(key)
    if o is None: continue
    out['n_matched'] += 1; a, b = r['gen_ids'], o['gen_ids']; k = key[1]
    pk = out['per_k'].setdefault(k, dict(n=0, ident=0, cap_new=0, cap_old=0)); pk['n'] += 1
    pk['cap_new'] += bool(r['hit_cap']); pk['cap_old'] += bool(o['hit_cap'])
    if a == b: out['identical'] += 1; pk['ident'] += 1; continue
    n = min(len(a), len(b)); d = next((i for i in range(n) if a[i] != b[i]), n); out['first_div'].append(d)
fd = out.pop('first_div'); out['n_differ'] = len(fd)
if fd: out['first_div_median'] = st.median(fd); out['first_div_q'] = [sorted(fd)[int(q * (len(fd) - 1))] for q in (0, .25, .5, .75, 1)]
out['frac_identical'] = out['identical'] / max(out['n_matched'], 1)
print(json.dumps(out))
