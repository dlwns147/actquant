"""E-0153 p2 steps 3 (z comparison) and 4 (what the extra capped rows look like). usage: sum4_p2.py res2.pkl arms2.json"""
import pickle, json, sys, collections, numpy as np
from scipy.stats import wilcoxon, binomtest
res = pickle.load(open(sys.argv[1], 'rb')); S = json.load(open(sys.argv[2])); out = []
def P(*a): print(*a); out.append(' '.join(str(x) for x in a))
# ---- step 3: head-to-head of z's, sign-oriented
for kind in ['equal-byte plan pair', 'fp32 state vs plan']:
    R = [r for r in res if r['kind'] == kind and r['contest'] == 'math']
    for thr in (0, 2):
        z = []
        for r in R:
            sg = np.sign(r['acc']) or 1
            za = abs(r['acc'] / r['acc_se']); 
            if za < max(thr, 1e-9): continue
            z.append((za, r['cap'] * sg / r['cap_se'], r['loghr'] * sg / r['loghr_se'], r['rmst'] * sg / r['rmst_se']))
        z = np.array(z)
        if len(z) < 5: continue
        s = f'{kind}: pairs with |z_acc|>{thr}: n={len(z)}; median z (oriented to acc sign) acc {np.median(z[:,0]):.2f} cap {np.median(z[:,1]):.2f} hazard {np.median(z[:,2]):.2f} rmst {np.median(z[:,3]):.2f}'
        for j, nm in ((1, 'cap'), (2, 'hazard'), (3, 'rmst')):
            win = (z[:, j] > z[:, 0]).sum(); bt = binomtest(int(win), len(z), .5).pvalue
            s += f' | {nm}>acc in {win}/{len(z)} (sign test p={bt:.3f}); median ratio {np.median(z[:, j] / z[:, 0]):.2f}'
        P(s)
# pairs near zero acc effect: do hazard/rmst find an effect where acc doesn't (true zero would give noise)? count |z|>2 among |z_acc|<1
R = [r for r in res if r['kind'] == 'equal-byte plan pair' and r['contest'] == 'math']
z0 = [(abs(r['acc'] / r['acc_se']), abs(r['cap'] / r['cap_se']), abs(r['loghr'] / r['loghr_se']), abs(r['rmst'] / r['rmst_se'])) for r in R if abs(r['acc'] / r['acc_se']) < 1]
z0 = np.array(z0); P(f'pairs with |z_acc|<1: {len(z0)}; of these |z|>2: cap {(z0[:,1]>2).sum()} hazard {(z0[:,2]>2).sum()} rmst {(z0[:,3]>2).sum()}')
# ---- cells by plan for step 4
cap_all = collections.defaultdict(list)   # (id,k,seed) -> capped flags over distinct math plans at cap 16384
fp = collections.defaultdict(dict)        # pid -> cells
seen = set()
for a in S:
    if a['pid'] is None or a['cap'] != 16384: continue
    for r in a['rows']:
        if r[0].startswith('zebra'): continue
        key = (r[0], r[1], r[2])
        if (a['pid'], key) in seen: continue
        seen.add((a['pid'], key)); cap_all[key].append(bool(r[4]))
        if a['bits'] and all(b == 32 for b in a['bits']): fp[(a['pid'], a['kv'])][key] = r
fp32cells = collections.defaultdict(list)
for (pid, kv), cells in fp.items():
    for k, r in cells.items(): fp32cells[k].append(bool(r[4]))
def classify(kind, only_math=True):
    cat = collections.Counter(); rep = collections.defaultdict(list); onset = collections.defaultdict(list); extra_ctx = collections.Counter(); share_oth = []
    for r in res:
        if r['kind'] != kind or r['contest'] != 'math' or abs(r['acc'] / r['acc_se']) < 2: continue
        keys, ca, cb, xa, xb = r['_cells']; wA = r['acc'] < 0   # A worse if oriented acc <0
        for i, k in enumerate(keys):
            cw, cbt = (ca[i], cb[i]) if wA else (cb[i], ca[i]); xw, xbt = (xa[i], xb[i]) if wA else (xb[i], xa[i])
            c = 'both capped' if (cw and cbt) else 'worse arm only' if cw else 'better arm only' if cbt else 'neither'
            cat[c] += 1
            if c == 'worse arm only':
                rep['worse(capped)'].append(xw['on'] is not None); rep['better(finished, same cell)'].append(xbt['on'] is not None)
                if xw['on'] is not None: onset['worse(capped)'].append(xw['on'])
                if xbt['on'] is not None: onset['better(finished)'].append(xbt['on'])
                oc = cap_all[k]; share_oth.append(np.mean(oc)); f = fp32cells.get(k)
                extra_ctx['fp32 arm also capped' if f and np.mean(f) >= .5 else 'fp32 arm finished' if f else 'no fp32 arm on cell'] += 1
            if c == 'both capped':
                rep['both-capped: worse'].append(xw['on'] is not None); rep['both-capped: better'].append(xbt['on'] is not None)
                if xw['on'] is not None: onset['both-capped: worse'].append(xw['on'])
            if c == 'neither': rep['neither: worse'].append(xw['on'] is not None)
    return cat, rep, onset, extra_ctx, share_oth
for kind in ['equal-byte plan pair', 'fp32 state vs plan', 'E-0142 large contrast', 'KV contrast (same state)']:
    cat, rep, onset, ctx, so = classify(kind)
    if not cat: continue
    P(f'\n[{kind}, decisive pairs (|z_acc|>2) pooled; (pair, cell) counts, not unique cells]'); P('  cell categories:', dict(cat))
    for k, v in rep.items(): P(f'  rep64 share, {k}: {np.mean(v) * 100:.1f}% of {len(v)}')
    for k, v in onset.items(): P(f'  rep64 onset token, {k}: median {np.median(v):.0f}, IQR {np.percentile(v, 25):.0f}-{np.percentile(v, 75):.0f} (n={len(v)})')
    if ctx: P('  extra-capped cells vs fp32 arm on the same cell:', dict(ctx)); P(f'  extra-capped cells: mean share of ALL math plans that capped the same cell: {np.mean(so):.2f}; share of cells capped by <20% of plans: {np.mean(np.array(so) < .2):.2f}, by >=50%: {np.mean(np.array(so) >= .5):.2f}')
# ---- base rates over all math cells: how many plans cap each cell
fr = np.array([np.mean(v) for v in cap_all.values() if len(v) >= 20]); P(f'\nall math cells with >=20 plans: {len(fr)}; capped by 0 plans {np.mean(fr == 0) * 100:.1f}%; by <20% {np.mean(fr < .2) * 100:.1f}%; by >=80% {np.mean(fr >= .8) * 100:.1f}%; by all {np.mean(fr == 1) * 100:.1f}%')
# wrong early stop: length of finished-wrong vs finished-correct rows
fw = []; fc = []
for a in S:
    if a['cap'] != 16384: continue
    for r in a['rows']:
        if r[0].startswith('zebra') or r[4]: continue
        (fc if r[3] == 1 else fw).append(r[5])
P(f'finished-correct rows n={len(fc)}, median length {np.median(fc):.0f}; finished-wrong rows n={len(fw)}, median length {np.median(fw):.0f} (share of W under 4096 tokens: {np.mean(np.array(fw) < 4096):.2f}; of R: {np.mean(np.array(fc) < 4096):.2f})')
open('results/p2_summary4.txt', 'w').write('\n'.join(out) + '\n')
