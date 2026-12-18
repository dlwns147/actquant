"""E-0155 p1 step 5: build results/p1_scores_frozen.json from the cell npz (login node). Reads NO accuracy file.
usage: freeze155.py <cells_root> <out.json>; cells_root has k3on/ and k3off/ with PLAN_<tag>_m1000_s16.npz (all plans + F32).
distance = mean over traces of the per-trace mean JSD (scored positions, every 5th); NLL change = same with (nll_plan - nll_F32) at the same positions; bins by trace position 0-2K / 2-8K / 8-16K."""
import sys, glob, json, re, os, hashlib, numpy as np
BINS = [(0, 2048), (2048, 8192), (8192, 16385)]
def load(d):
    out = {}
    for f in glob.glob(d + '/**/PLAN_*_m1000_s16.npz', recursive=True):
        t = re.match(r'PLAN_(\w+?)_m1000_s16', os.path.basename(f)).group(1); z = np.load(f); out[t] = dict(jsd=z['jsd'], nll=z['nll'], lens=z['lens'], sub=int(z['sub']), ids=list(z['ids']))
    return out
def pt(x, L, sub, a=0, b=None):
    r = []
    for i in range(len(L)):
        hi = L[i] if b is None else min(b, L[i]); t = np.arange(a, hi); t = t[t % sub == 0]; r.append(x[i, t].mean() if len(t) else np.nan)
    return np.array(r)
def score(P, R, name):
    L, sub = P['lens'], P['sub']; assert (L == R['lens']).all() and sub == R['sub'] and list(P['ids']) == list(R['ids'])
    o = dict(dist_pt=pt(P['jsd'], L, sub).tolist(), nll_pt=(pt(P['nll'], L, sub) - pt(R['nll'], L, sub)).tolist(), tag=name)
    o['distance'] = float(np.mean(o['dist_pt'])); o['nll_change'] = float(np.mean(o['nll_pt']))
    o['dist_bins'] = [float(np.nanmean(pt(P['jsd'], L, sub, a, b))) for a, b in BINS]; o['nll_bins'] = [float(np.nanmean(pt(P['nll'], L, sub, a, b) - pt(R['nll'], L, sub, a, b))) for a, b in BINS]
    o['dist_bins_pt'] = [pt(P['jsd'], L, sub, a, b).tolist() for a, b in BINS]; o['nll_bins_pt'] = [(pt(P['nll'], L, sub, a, b) - pt(R['nll'], L, sub, a, b)).tolist() for a, b in BINS]
    return o
if __name__ == '__main__':
    root, outp = sys.argv[1:3]; arms = {}
    for arm in ('k3on', 'k3off'):
        C = load(f'{root}/{arm}')
        if not C: continue
        R = C['F32']; arms[arm] = {t: score(P, R, t) for t, P in C.items() if t != 'F32'}
        arms[arm]['F32'] = dict(self_dist_max=float(np.abs(R['jsd']).max()))
    plans = json.load(open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0154/results/plans_resolved.json'))
    out = dict(note='frozen before any accuracy file is opened by the E-0155 analysis; lower = better; distance = mean JSD (top-128+rest) vs the arm\'s fp32-state reference on forced reference tokens; NLL change = mean over traces of NLL(plan) - NLL(fp32 state) at the scored positions',
               name2pid={v['name']: k for k, v in plans.items()}, arms=arms)
    s = json.dumps(out, sort_keys=True); open(outp, 'w').write(s); h = hashlib.sha256(s.encode()).hexdigest(); open(outp + '.sha256', 'w').write(h + '\n'); print(outp, h)
