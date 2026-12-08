# 11-27 (zero GPU) price vectors on the Llama and Qwen2.5 rotation pools (RULER only): does the entropy gap price parts like RULER where J
# does not, on other models too? Same origin correlation of part differences with target differences, config bootstrap.
import os, sys, csv, json, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
a_ = open('tests/analysis/axis_gap.py').read(); exec(a_[a_.index('FAM = '):a_.index('def qwen3')])
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
RD = lambda x, k, d='chat:gov_report': float(np.mean(x['src'][d][k]))
for m, st, cf in (('Llama-3.1-8B-Instruct', '2609281800', 'config/llama.json'), ('Qwen2.5-7B-Instruct', '2609280220', 'config/qwen2.json')):
    cfg = json.load(open(cf))[m]; pt = mk(cfg); D = f'save/awq_table/{st}_{m}_{T}_rotpool'; S = load(m); C = {r['idx']: r for r in csv.DictReader(open(D + '/archs.csv'))}; rows = []
    for (d, i), x in S.items():
        f = f'{D}/m_rot_s1/result_{i}.json'
        if d != D or not os.path.exists(f): continue
        R_ = json.load(open(f)).get('ruler', {})
        if all(t in R_ for ts in FAM for t in ts):
            rows.append((float(C[i]['memory_gib']), dict(RULER=np.mean([100 * np.mean([float(R_[t]) for t in ts]) for ts in FAM]), negJ=-np.log(RD(x, 'jsd')), negJ_long=-np.log(RD(x, 'jsd', 'gov16k')),
                         negJ_wt=-np.log(RD(x, 'jsd', 'wikitext2')), negdH=-RD(x, 'dH')), pt(json.loads(C[i]['arch_json']))))
    n = len(rows); M = np.array([r[0] for r in rows]); P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P.T
    X = np.array([r[2] for r in rows]); dX = X[A] - X[B]; rg = np.random.default_rng(0); W_ = []
    for _ in range(1000):
        u = np.bincount(rg.integers(n, size=n), minlength=n); W_.append((u[A] * u[B]).astype(float))
    oc = lambda u, v, w: float((w * u * v).sum() / np.sqrt((w * u * u).sum() * (w * v * v).sum()))
    print(f'== {m}: {n} configs, {len(P)} pairs (long = gov 8K for this model)\n  target     | ' + ' | '.join(f'{p:>20s}' for p in PN))
    for k in rows[0][1]:
        v = np.array([r[1][k] for r in rows]); dy = v[A] - v[B]; cells = []
        for j in range(6):
            if not dX[:, j].any(): cells.append(f'{"constant":>20s}'); continue
            bs = [oc(dX[:, j], dy, w) for w in W_ if w.sum()]; cells.append(f'{oc(dX[:, j], dy, np.ones(len(P))):+.2f} [{np.percentile(bs, 2.5):+.2f},{np.percentile(bs, 97.5):+.2f}]')
        print(f'  {k:10s} | ' + ' | '.join(f'{c:>20s}' for c in cells))
