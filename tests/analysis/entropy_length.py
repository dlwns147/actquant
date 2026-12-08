# 11-27 (zero GPU) does the logit-level confidence loss show up in generation? Qwen3 pool (76 configs with LongBench-E answers, A100) vs the
# FP16 A100 reference: per config mean signed ln(answer length / FP16's), mean |ln ratio|, share of answers off by > 2x; equal-memory
# pair correlation of these with the entropy gap dH (gov 4K, mm rows) and with J. If flatter next-token laws make answers longer / drift
# more, the entropy gap is a cheap teacher-forced reading of a generation failure that accuracy and J both miss.
import os, sys, csv, json, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/afid_read.py').read(); exec(src[:src.index("cfg = json.load(open('config/qwen3.json'))[m]; S = load(m)")])
cfg = json.load(open('config/qwen3.json'))[m]; S = load(m); rows, seen = [], set()
for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
    for r in csv.DictReader(open(D + '/archs.csv')):
        a = json.loads(r['arch_json']); k = json.dumps(a, sort_keys=True); x = S.get((D, r['idx']))
        if k in seen or (r.get('who') or '').startswith(('knap', 'grid')) or x is None: continue
        P_ = {t: rd(D, 'm_lbenv_pro', r['idx'], t) for t in LT}
        if not all(P_.values()): continue
        lr = [np.log(max(len(P_[t][h].split()), 1) / max(len(F[t][h].split()), 1)) for t in LT for h in set(P_[t]) & set(F[t])]
        g = x['src']['chat:gov_report']; seen.add(k)
        rows.append((get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30,
                     dict(signed=np.mean(lr), absdev=np.mean(np.abs(lr)), off2x=np.mean(np.abs(lr) > np.log(2))), dict(dH=np.mean(g['dH']), lnJ=np.log(np.mean(g['jsd'])), revKL=np.mean(g['kl_qp']))))
n = len(rows); M = np.array([r[0] for r in rows]); P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P.T
oc = lambda u, v, w: float((w * u * v).sum() / np.sqrt((w * u * u).sum() * (w * v * v).sum())); rg = np.random.default_rng(0)
W_ = [(lambda u: (u[A] * u[B]).astype(float))(np.bincount(rg.integers(n, size=n), minlength=n)) for _ in range(1000)]
print(f'== {m}: {n} configs, {len(P)} equal-memory pairs; LBE answers vs FP16 (A100); origin correlation of pair differences [95 % config bootstrap]')
for yk in ('signed', 'absdev', 'off2x'):
    y = np.array([r[1][yk] for r in rows]); dy = y[A] - y[B]; line = f'  length {yk:7s} (mean {y.mean():+.3f}):'
    for xk in ('dH', 'lnJ', 'revKL'):
        x_ = np.array([r[2][xk] for r in rows]); dx = x_[A] - x_[B]; bs = [oc(dx, dy, w) for w in W_ if w.sum()]
        line += f' | {xk} {oc(dx, dy, np.ones(len(P))):+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]'
    print(line)
