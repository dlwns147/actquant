"""E-0144 p2: score K3/clean/PW Eq.8 costs on the 21 locked plans. CPU. usage: score144p2.py freeze | analyze  (cwd any)"""
import json, sys, os, hashlib
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '4')
from scipy.stats import spearmanr
R = '/login2-data/leesangjun/SJ/actquant/rloop/experiments'; OUT = f'{R}/E-0144/results/p2'; os.makedirs(OUT, exist_ok=True)
z = np.load(f'{R}/E-0144/results/costs.npz'); W = [int(x) for x in z['widths']]
lock = json.load(open(f'{R}/E-0153/results/p3_lock.json')); rule = json.load(open(f'{R}/E-0153/results/p4_rule.json')); U = rule['plans']
frz = json.load(open(f'{R}/E-0154/results/p1_scores_frozen.json'))
ARMS = ['clean_s0', 'k3_s0', 'pw_s0', 'clean_s1', 'k3_s1']
bits = {p: np.array(lock['plans'][p]['bits']) for p in U}
widx = {p: np.array([W.index(int(b)) for b in bits[p]]) for p in U}
def score(arm, p, skip=()):
    c = z[arm][np.arange(768), widx[p]].copy(); c[list(skip)] = 0; return float(c.sum())
if sys.argv[1] == 'freeze':
    F = dict(note='frozen before accuracy is read; sum over heads of cost at plan width; lower = better', plans={p: dict(name=lock['plans'][p]['name'], **{a: score(a, p) for a in ARMS}, eq8_2k_frozen=frz['plans'][p]['eq8_2k']) for p in U})
    s = json.dumps(F, indent=1); open(f'{OUT}/scores_frozen.json', 'w').write(s); h = hashlib.sha256(s.encode()).hexdigest(); open(f'{OUT}/scores_frozen.json.sha256', 'w').write(h); print(h)
    ref = np.array([frz['plans'][p]['eq8_2k'] for p in U])
    for a in ARMS: print(a, 'spearman vs frozen Eq8 2K plan scores', spearmanr([F['plans'][p][a] for p in U], ref)[0])
    sys.exit()
# ---- analyze
raw = open(f'{OUT}/scores_frozen.json', 'rb').read(); assert hashlib.sha256(raw).hexdigest() == open(f'{OUT}/scores_frozen.json.sha256').read().strip()
sys.path.insert(0, f'{R}/E-0153/code'); os.chdir(f'{R}/E-0153')
from p4_common import build, item_means
d = build(); pairs = [tuple(p) for p in rule['pairs']]; idx = {p: i for i, p in enumerate(U)}
dc = np.array([item_means(d.cells[a], d.cells[b], d.C21, d.ii) for a, b in pairs]).mean(1) * 100
PA = np.array([idx[a] for a, b in pairs]); PB = np.array([idx[b] for a, b in pairs])
def wrank(x, w):
    o = np.argsort(x, kind='stable'); xs = x[o]; ws = w[o]; r = np.empty(len(x)); cw = np.cumsum(ws) - ws / 2; i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]: j += 1
        r[o[i:j + 1]] = cw[i:j + 1].mean(); i = j + 1
    return r
def wsp(x, y, w):
    rx, ry = wrank(x, w), wrank(y, w); mx, my = (w * rx).sum() / w.sum(), (w * ry).sum() / w.sum()
    return (w * (rx - mx) * (ry - my)).sum() / np.sqrt((w * (rx - mx) ** 2).sum() * (w * (ry - my) ** 2).sum())
def vec(arm, skip=()): return np.array([score(arm, p, skip) for p in U])
def sd(c): return c[PB] - c[PA]
res = {}
# top-5 heads by cost share: mean over the 21 plans of the clean_s0 share of each head
share = np.mean([z['clean_s0'][np.arange(768), widx[p]] / z['clean_s0'][np.arange(768), widx[p]].sum() for p in U], 0); top5 = [int(i) for i in np.argsort(-share)[:5]]
res['top5_heads'] = top5; res['top5_share_mean'] = float(share[top5].sum())
rng = np.random.default_rng(144); B = 2000; M = [rng.multinomial(len(U), [1 / len(U)] * len(U)).astype(float) for _ in range(B)]; Ws = [m[PA] * m[PB] for m in M]
def boot(a, b):  # paired diff of weighted spearman, a - b (cost vectors)
    sa, sb = sd(a), sd(b); df = np.array([wsp(sa, dc, w) - wsp(sb, dc, w) if w.sum() > 0 else np.nan for w in Ws])
    return [float(np.nanpercentile(df, 2.5)), float(np.nanpercentile(df, 97.5))]
for tag, skip in (('all', ()), ('minus_top5', top5)):
    r = {a: float(spearmanr(sd(vec(a, skip)), dc)[0]) for a in ARMS}
    r['frozen_eq8_2k'] = float(spearmanr(sd(np.array([frz['plans'][p]['eq8_2k'] for p in U])), dc)[0])
    if tag == 'all':
        for s in ('s0', 's1'): r[f'K3-clean_{s}'] = dict(point=r[f'k3_{s}'] - r[f'clean_{s}'], ci95=boot(vec(f'k3_{s}'), vec(f'clean_{s}')))
        r['PW-clean_s0'] = dict(point=r['pw_s0'] - r['clean_s0'], ci95=boot(vec('pw_s0'), vec('clean_s0')))
        r['clean_s1-clean_s0'] = dict(point=r['clean_s1'] - r['clean_s0'], ci95=boot(vec('clean_s1'), vec('clean_s0')))
        r['K3_s0-clean_s1 (draw noise ref)'] = dict(point=r['k3_s0'] - r['clean_s1'], ci95=boot(vec('k3_s0'), vec('clean_s1')))
        r['rank_order_H7_HG7_HX1017'] = {}
        for a in ARMS:
            sc = {lock['plans'][p]['name']: score(a, p) for p in U}; r['rank_order_H7_HG7_HX1017'][a] = {n: sc.get(n) for n in sc if n.endswith(('H7', 'HG7', 'HX1017'))}
        r['plan_rank_rho_vs_clean_same_draw'] = {a: float(spearmanr(vec(a), vec('clean_' + a[-2:] if a != 'pw_s0' else 'clean_s0'))[0]) for a in ARMS}
    res[tag] = r
json.dump(res, open(f'{OUT}/p2_result.json', 'w'), indent=1); print(json.dumps(res, indent=1))
