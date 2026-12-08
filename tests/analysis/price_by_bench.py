# 11-27 (zero GPU) WHY DO RULER AND LONGBENCH-E DISAGREE (pair agreement +0.26 with ceilings 0.91 / 0.97)? Within Qwen3 equal-memory pairs,
# correlation of each part's difference (attention W, MLP W, K bits, V bits, K keep, V keep) with dRULER macro, dLBE macro (and each LBE
# task) and -d ln J; config bootstrap 95 %. If the two calibration benchmarks price parts in opposite directions, no scalar metric can
# order configs for both, and the target must be stated per task family (front + task-conditional selection), not one score.
import os, sys, csv, json, types, hashlib, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
a_ = open('tests/analysis/axis_gap.py').read(); exec(a_[a_.index('FAM = '):a_.index('def qwen3')])
l_ = open('tests/analysis/lbe_read.py').read(); exec(l_[l_.index('def lbe'):l_.index("m = 'Qwen3-8B'")])
LT = ('hotpotqa', '2wikimqa', 'passage_count', 'passage_retrieval_en'); T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
from utils.func import get_net_info
m = 'Qwen3-8B'; cfg = json.load(open('config/qwen3.json'))[m]; pt = mk(cfg); S = load(m); rows, seen = [], set()
for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
    for r in csv.DictReader(open(D + '/archs.csv')):
        fe = f'{D}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'; a = json.loads(r['arch_json']); k = json.dumps(a, sort_keys=True); x = S.get((D, r['idx']))
        if k in seen or (r.get('who') or '').startswith(('knap', 'grid')) or x is None or not os.path.exists(fe): continue
        le = lbe(D, r['idx'], per=True)
        if le is None: continue
        R_ = {}
        for y in map(json.loads, open(fe)): R_.setdefault(y['task'], []).append(float(y['score']))
        if not all(t in R_ for ts in FAM for t in ts): continue
        seen.add(k); M = get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
        fam = [100 * np.mean([np.mean(R_[t]) for t in ts]) for ts in FAM]
        rows.append((M, dict(RULER=np.mean(fam), **{f'R_{FN[i]}': fam[i] for i in range(4)}, LBE=np.mean(le), **{f'L_{t[:8]}': le[j] for j, t in enumerate(LT)}, negJ=-J(x), **{f'negJ_{d_}': -float(np.log(np.mean(x['src'][d_]['jsd']))) for d_ in ('gov16k', 'wikitext2', 'c4')}, negrootJ_gov16k=-float(np.log(np.mean(x['src']['gov16k']['root']))), negdH=-float(np.mean(x['src']['chat:gov_report']['dH'])), negS=-float(np.mean(np.array(x['src']['chat:gov_report']['kl_qp']) + np.array(x['src']['chat:gov_report']['dH'])))), pt(a)))
n = len(rows); M = np.array([r[0] for r in rows]); P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P.T
Y = {k: np.array([r[1][k] for r in rows]) for k in rows[0][1]}; X = np.array([r[2] for r in rows]); dX = X[A] - X[B]
def oc(u, v, w): return float((w * u * v).sum() / np.sqrt((w * u * u).sum() * (w * v * v).sum()))
rg = np.random.default_rng(0); W_ = []
for _ in range(1000):
    u = np.bincount(rg.integers(n, size=n), minlength=n); W_.append((u[A] * u[B]).astype(float))
print(f'== Qwen3: {n} configs, {len(P)} equal-memory pairs: origin correlation of part difference with target difference [95 % config bootstrap]')
print('  target        | ' + ' | '.join(f'{p:>22s}' for p in PN))
for k, v in Y.items():
    dy = v[A] - v[B]; cells = []
    for j in range(6):
        est = oc(dX[:, j], dy, np.ones(len(P))); bs = [oc(dX[:, j], dy, w) for w in W_ if w.sum()]
        cells.append(f'{est:+.2f} [{np.percentile(bs, 2.5):+.2f},{np.percentile(bs, 97.5):+.2f}]')
    print(f'  {k:13s} | ' + ' | '.join(f'{c:>22s}' for c in cells))
