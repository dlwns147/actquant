# 11-26 root cause: within equal-memory pairs, how each part's difference (attn W bits, MLP W bits, K bits, V bits, K keep, V keep) moves RULER
# (macro and each family) versus how it moves J (-d ln J). A part RULER responds to and J does not is where J misprices. Correlations, config bootstrap 95 %.
import os, sys, csv, json, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
FAM = [[f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')], ['ruler_vt'], ['ruler_cwe', 'ruler_fwe'], ['ruler_qa_squad', 'ruler_qa_hotpot']]
FN = ['niah', 'vt', 'aggr', 'qa']; PN = ['attnW', 'mlpW', 'Kbits', 'Vbits', 'Kkeep', 'Vkeep']
def mk(cfg):
    sh = cfg['linear_shape']; HD = cfg.get('head_dim', 128); ATT = [k for k in sh if 'self_attn' in k]; MLP = [k for k in sh if 'mlp' in k]
    wm = lambda a, ks: sum(sh[k][0] * sh[k][1] * np.mean(a['q']['w'][k]) for k in ks) / sum(sh[k][0] * sh[k][1] for k in ks)
    return lambda a: [wm(a, ATT), wm(a, MLP), np.mean([x[0] for x in a['q']['k']]), np.mean([x[0] for x in a['q']['v']]), 1 - np.mean(a['p']['k']) / HD, 1 - np.mean(a['p']['v']) / HD]
def load(n): return {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f'save/multimetric/{n}.jsonl'))}
J = lambda x: np.log(np.mean(x['src']['chat:gov_report']['jsd']))
def qwen3():
    m = 'Qwen3-8B'; cfg = json.load(open('config/qwen3.json'))[m]; pt = mk(cfg); S = load(m); rows, seen = [], set()
    for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
        for r in csv.DictReader(open(D + '/archs.csv')):
            fe = f'{D}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'; a = json.loads(r['arch_json']); k = json.dumps(a, sort_keys=True); x = S.get((D, r['idx']))
            if k in seen or (r.get('who') or '').startswith(('knap', 'grid')) or x is None or not os.path.exists(fe): continue
            R_ = {}
            for y in map(json.loads, open(fe)): R_.setdefault(y['task'], []).append(float(y['score']))
            if not all(t in R_ for ts in FAM for t in ts): continue
            seen.add(k); M = get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
            rows.append((M, [100 * np.mean([np.mean(R_[t]) for t in ts]) for ts in FAM], J(x), pt(a)))
    return rows
def rot(m, st, cf):
    cfg = json.load(open(cf))[m]; pt = mk(cfg); D = f'save/awq_table/{st}_{m}_{T}_rotpool'; S = load(m); C = {r['idx']: r for r in csv.DictReader(open(D + '/archs.csv'))}; rows = []
    for (d, i), x in S.items():
        f = f'{D}/m_rot_s1/result_{i}.json'
        if d != D or not os.path.exists(f): continue
        R_ = json.load(open(f)).get('ruler', {})
        if all(t in R_ for ts in FAM for t in ts): rows.append((float(C[i]['memory_gib']), [100 * np.mean([float(R_[t]) for t in ts]) for ts in FAM], J(x), pt(json.loads(C[i]['arch_json']))))
    return rows
cr = lambda a, b, w: (w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum())   # origin correlation (pairs are unordered)
for nm, rows in (('Qwen2.5', rot('Qwen2.5-7B-Instruct', '2609280220', 'config/qwen2.json' if os.path.exists('config/qwen2.json') else 'config/qwen.json')), ('Qwen3', qwen3()), ('Llama', rot('Llama-3.1-8B-Instruct', '2609281800', 'config/llama.json'))):
    M = np.array([r[0] for r in rows]); F = np.array([r[1] for r in rows]); v0 = np.array([r[2] for r in rows]); X = np.array([r[3] for r in rows]); n = len(M)
    P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P.T
    dF = F[A] - F[B]; dy = dF.mean(1); v = -(v0[A] - v0[B]); dX = X[A] - X[B]
    print(f'== {nm}: {n} configs, {len(P)} pairs | rms part difference ' + ' '.join(f'{PN[j]} {np.sqrt((dX[:, j] ** 2).mean()):.2f}' for j in range(6)))
    rg = np.random.default_rng(0); W = []
    for _ in range(1000):
        u = np.bincount(rg.integers(n, size=n), minlength=n); W.append((u[A] * u[B]).astype(float))
    for j in range(6):
        ys = [('RULER', dy)] + [(FN[f], dF[:, f]) for f in range(4)] + [('-dlnJ', v)]
        cs = []
        for lab, t in ys:
            c = cr(dX[:, j], t, np.ones(len(P))); b = np.array([cr(dX[:, j], t, w) for w in W if w.sum()]); lo, hi = np.percentile(b, [2.5, 97.5]); cs.append(f'{lab} {c:+.2f}[{lo:+.2f},{hi:+.2f}]')
        print(f'  {PN[j]:6s} ' + ' | '.join(cs))
