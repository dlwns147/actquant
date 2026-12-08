# 11-29 DOES THE POOL-TRAINED PER-MODEL PRICE (M_pool of mad_al.py) TRANSFER TO THE VERDICT? Trained ONLY on the Qwen3 calibration pool
# (255 random equal-memory pairs, RULER 4 families + LBE 4 tasks); verdict data only judge. Configs with features from one run (job 1620003
# sgapcand rows): per budget the plain-J pick s0le, the knapsack-FP16 final and every archive candidate. Judge: sign agreement of M_pool and of
# J with (arm - s0le) 8-family verdict macro for the benchmarked arms (knapsack, S pick) -- and M_pool's own pick per budget (lowest predicted
# loss among candidates with memory <= b), reported for the end-to-end test (needs verdict rows if it differs from benchmarked configs).
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
ma = open('tests/analysis/mad_al.py').read(); exec(ma[:ma.index("mr = open('tests/analysis/mad_read.py')")])
sd = pdX.std(0) + 1e-9; Zp = pdX / sd
def fit(Z, y, lam): return np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ y)
rng = np.random.default_rng(0); idx = rng.permutation(len(pdY)); F = np.array_split(idx, 5)
lam = min(np.logspace(-2, 4, 13), key=lambda l: sum(((Zp[f] @ fit(Zp[np.setdiff1d(idx, f)], pdY[np.setdiff1d(idx, f)], l) - pdY[f]) ** 2).sum() for f in F)); w = fit(Zp, pdY, lam)
print(f'== {m}: M_pool ridge lambda {lam:g}; weights (per sd): ' + ' '.join(f'{v:+.2f}' for v in w))
from utils.func import get_net_info
key = lambda a: json.dumps(a, sort_keys=True); mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
vl = open('tests/analysis/verdict_len.py').read(); exec(vl[vl.index('FAM = {'):vl.index('P = []')])
C = f'save/awq_table/2611270330_{m}_{T}_sgapcand'; R = {r['idx']: r for r in csv.DictReader(open(C + '/archs.csv'))}
SG = {str(x['idx']): x for x in map(json.loads, open(f'save/multimetric/{m}_sgapcand.jsonl'))}
def fx(k):
    g = SG[k]['src']['chat:gov_report']; a = json.loads(R[k]['arch_json'])
    return np.array([np.log(np.mean(g['jsd'])), np.log(np.mean(g['kl_qp'])), np.mean(g['dH'])] + comp(a, cfg)), a
score = lambda x: (x / sd) @ w            # predicted macro (higher = better); pair difference = score(a) - score(b)
def vmac(D, i):
    I = items(D, i)
    return None if I is None else np.mean([np.mean([np.mean([v[0] for v in I[t].values()]) for t in ts]) for ts in FAM.values()])
S0R = list(csv.DictReader(open(S0[0] + '/archs.csv'))); agreeM, agreeJ, out = [], [], []
for b in range(10):
    s0k = key(json.loads(S0R[b]['arch_json'])); kb = float(S0R[b]['budget'])
    cands = [k for k, r in R.items() if r['who'] == f'cand_b{b}' and k in SG and mem(json.loads(r['arch_json'])) <= kb]
    s0 = [k for k in cands if key(json.loads(R[k]['arch_json'])) == s0k]; kn = [k for k, r in R.items() if r['who'] == f'knap_b{b}' and k in SG]
    if not s0: continue
    x0, _ = fx(s0[0]); v0 = vmac(S0[0], b); pk = max(cands, key=lambda k: score(fx(k)[0])); xp, ap = fx(pk)
    line = f'  b {kb:.3f}: M_pool pick {"= s0le" if key(ap) == s0k else "differs"} (pred {score(xp) - score(x0):+.2f}, lnJ {xp[0] - x0[0]:+.3f}, attW {comp(ap, cfg)[0] - x0[3]:+.2f}, mlpW {comp(ap, cfg)[1] - x0[4]:+.2f}, K {comp(ap, cfg)[2] - x0[5]:+.2f}, V {comp(ap, cfg)[3] - x0[6]:+.2f})'
    for nm, (D, f) in (('knapsack', A['knapsack']), ('sgap', ('save/awq_table/' + f'2611270330_{m}_{T}_sgappick', lambda i: i))):
        kk = kn[0] if nm == 'knapsack' and kn else None
        if nm == 'sgap':
            r_ = [x for x in csv.DictReader(open(D + '/archs.csv')) if int(x['idx']) == b]
            if r_ and r_[0].get('same_as_s0le') != 'True': kk = next((k for k in cands if key(json.loads(R[k]['arch_json'])) == key(json.loads(r_[0]['arch_json']))), None)
        if kk is None: continue
        v = vmac(D, f(b))
        if v is None or v0 is None: continue
        xa, _ = fx(kk); dv = v - v0; dm = score(xa) - score(x0); dj = -(xa[0] - x0[0])
        if abs(dv) > 0.5: agreeM.append(np.sign(dm) == np.sign(dv)); agreeJ.append(np.sign(dj) == np.sign(dv))
        line += f' | {nm} - s0le verdict {dv:+.2f}, M_pool {dm:+.2f}, J says {"+" if dj > 0 else "-"}'
    print(line); out.append((b, pk, key(ap) == s0k))
print(f'  sign agreement with the verdict (|d| > 0.5): M_pool {sum(agreeM)} / {len(agreeM)}, J {sum(agreeJ)} / {len(agreeJ)}')
json.dump([dict(b=b, cand=k, same_as_s0le=s) for b, k, s in out], open(f'save/awq_table/{m}_mpool_picks.json', 'w'))
