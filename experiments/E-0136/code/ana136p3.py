"""E-0136 p3 analysis. usage: ana136p3.py <acc3 dir with pu_*.jsonl> > tables_p3.md
Rows: pu_{math|zebra}_{A|G}{budget}_unc_k{seed}.jsonl. Pair by item (mean over available seeds), SE over items. Bins by item mean n_gen over both arms (<4K, 4-8K, 8-16K, capped = any row hit cap)."""
import json, glob, sys, re, collections
import numpy as np
D = sys.argv[1]
R = collections.defaultdict(dict)  # (bench,budget,arm) -> {(id,k): row}
for f in glob.glob(f'{D}/pu_*_unc_k*.jsonl'):
    m = re.search(r'pu_(math|zebra)_([AG])(\w+?)_unc_k(\d+)\.jsonl', f)
    if not m: continue
    b, a, bud, k = m.groups()
    for l in open(f):
        r = json.loads(l); R[(b, bud, a)][(r['id'], int(k))] = r
lab = lambda t: t.replace('p088096', '.09')
metric = {'math': [('acc', 'value')], 'zebra': [('exact', 'exact'), ('cell', 'cell_acc')]}
def items(d, key, seeds):
    it = collections.defaultdict(list)
    for (i, k), r in d.items():
        if k in seeds: it[i].append(r)
    return it
def se(x): x = np.array(x); return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float('nan'))
out = []
for (b, bud) in sorted({(k[0], k[1]) for k in R}, key=lambda t: (t[0], float(t[1].replace('p', '.')))):
    A, G = R.get((b, bud, 'A'), {}), R.get((b, bud, 'G'), {})
    if not A or not G: continue
    seeds_all = sorted({k for _, k in A} & {k for _, k in G})
    out.append(f'\n### {b} {lab(bud)} MB (seeds {seeds_all}, A rows {len(A)}, G rows {len(G)})\n')
    for sub in [seeds_all] + ([[s] for s in seeds_all] if len(seeds_all) > 1 else []):
        ia, ig = items(A, 0, set(sub)), items(G, 0, set(sub)); ids = sorted(set(ia) & set(ig))
        if len(ids) < 2: continue
        for name, key in metric[b]:
            va = np.array([np.mean([r[key] for r in ia[i]]) for i in ids]); vg = np.array([np.mean([r[key] for r in ig[i]]) for i in ids])
            m, s = se(va - vg)
            capA = np.mean([r['hit_cap'] for i in ids for r in ia[i]]); capG = np.mean([r['hit_cap'] for i in ids for r in ig[i]])
            out.append(f'- seeds {sub} {name}: A {100*va.mean():.1f} (cap-hit {100*capA:.1f} %) | G {100*vg.mean():.1f} ({100*capG:.1f} %) | **A − G {100*m:+.1f} ± {100*s:.1f} pt** ({len(ids)} items, {m/s if s==s and s>0 else float("nan"):+.1f} SE)')
    ia, ig = items(A, 0, set(seeds_all)), items(G, 0, set(seeds_all)); ids = sorted(set(ia) & set(ig))
    ng = {i: np.mean([r['n_gen'] for r in ia[i] + ig[i]]) for i in ids}; cap = {i: any(r['hit_cap'] for r in ia[i] + ig[i]) for i in ids}
    def bn(i): return 'capped' if cap[i] else ('<4K' if ng[i] < 4096 else '4-8K' if ng[i] < 8192 else '8-16K')
    key = metric[b][0][1]
    out.append(f'\n| n_gen bin | items | A | G | A − G (pt ± SE) |\n|---|---|---|---|---|')
    for bb in ('<4K', '4-8K', '8-16K', 'capped'):
        s = [i for i in ids if bn(i) == bb]
        if not s: continue
        va = np.array([np.mean([r[key] for r in ia[i]]) for i in s]); vg = np.array([np.mean([r[key] for r in ig[i]]) for i in s]); m, e = se(va - vg)
        out.append(f'| {bb} | {len(s)} | {100*va.mean():.1f} | {100*vg.mean():.1f} | {100*m:+.1f} ± {100*e:.1f} |')
print('## E-0136 p3 accuracy A (DP) vs G (GGA+PW rule), bf16 KV, uncapped, cap 16,384\n' + '\n'.join(out))
