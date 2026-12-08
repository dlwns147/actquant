# 11-26 MULTI-ASPECT PROBE readout (rule in PROJECT.md): equal-memory agreement with RULER 16K of every reading, minus J (same run), config
# bootstrap, Bonferroni over the readings. A reading passes if its CI is above 0 on Qwen2.5 and its estimate is positive on Qwen3 and Llama.
import os, sys, csv, json, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
FAM = [[f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')], ['ruler_vt'], ['ruler_cwe', 'ruler_fwe'], ['ruler_qa_squad', 'ruler_qa_hotpot']]
def load(n):
    f = f'save/multimetric/{n}.jsonl'; return {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f))} if os.path.exists(f) else {}
def feats(x):
    s = x['src']; g = s['chat:gov_report']; mn = lambda k, d='chat:gov_report': float(np.mean(s[d][k])); L = lambda v: np.log(max(v, 1e-9))
    out = {'J': L(mn('jsd')), 'root J': L(mn('root')), 'reverse KL': L(mn('kl_qp')), 'entropy gap (signed)': mn('dH'), 'cosine distance': L(mn('cos')), 'norm ratio': L(mn('norm')), 'top-10 overlap loss': L(mn('top10')),
           'tempered JSD T0.5': L(mn('jsdT0.5')), 'tempered JSD T2': L(mn('jsdT2.0'))}
    for d in ('wikitext2', 'c4', 'gov16k'): out[f'J {d}'] = L(mn('jsd', d)); out[f'root J {d}'] = L(mn('root', d))
    out['_srcs'] = [L(mn('jsd', d)) for d in ('chat:gov_report', 'wikitext2', 'c4', 'gov16k')]
    return out
def qwen3():
    m = 'Qwen3-8B'; cfg = json.load(open('config/qwen3.json'))[m]; S = load(m); rows, seen = [], set()
    for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
        for r in csv.DictReader(open(D + '/archs.csv')):
            fe = f'{D}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'; a = json.loads(r['arch_json']); k = json.dumps(a, sort_keys=True); x = S.get((D, r['idx']))
            if k in seen or (r.get('who') or '').startswith(('knap', 'grid')) or x is None or not os.path.exists(fe): continue
            R_ = {}
            for y in map(json.loads, open(fe)): R_.setdefault(y['task'], []).append(float(y['score']))
            if not all(t in R_ for ts in FAM for t in ts): continue
            seen.add(k); M = get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
            rows.append((M, 100 * np.mean([np.mean([np.mean(R_[t]) for t in ts]) for ts in FAM]), feats(x), x['sec']))
    return rows
def rot(m, st):
    D = f'save/awq_table/{st}_{m}_{T}_rotpool'; S = load(m); mem = {r['idx']: float(r['memory_gib']) for r in csv.DictReader(open(D + '/archs.csv'))}; rows = []
    for (d, i), x in S.items():
        f = f'{D}/m_rot_s1/result_{i}.json'
        if d != D or not os.path.exists(f): continue
        R_ = json.load(open(f)).get('ruler', {})
        if all(t in R_ for ts in FAM for t in ts): rows.append((mem[i], 100 * np.mean([np.mean([float(R_[t]) for t in ts]) for ts in FAM]), feats(x), x['sec']))
    return rows
def read(nm, rows):
    if len(rows) < 20: print(f'== {nm}: only {len(rows)} rows'); return None
    M, y = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]); names = [k for k in rows[0][2] if k != '_srcs']; V = {k: np.array([r[2][k] for r in rows]) for k in names}
    S4 = np.array([r[2]['_srcs'] for r in rows]); Z_ = np.column_stack([np.ones(len(M)), M, M ** 2]); res = S4 - Z_ @ np.linalg.lstsq(Z_, S4, rcond=None)[0]; z = res / res.std(0); V['worst case of 4 sources'] = z.max(1); V['mean ln J of 4 sources'] = S4.mean(1)
    names += ['worst case of 4 sources', 'mean ln J of 4 sources']; n = len(y); P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P.T; dy = y[A] - y[B]
    W = np.array([V[k][A] - V[k][B] for k in names]); ag = lambda w: np.array([-(w * dy * v).sum() / np.sqrt((w * dy ** 2).sum() * (w * v ** 2).sum()) for v in W])
    c0 = ag(np.ones(len(P))); rg = np.random.default_rng(0); bs = []
    for _ in range(3000):
        u = np.bincount(rg.integers(n, size=n), minlength=n); w = (u[A] * u[B]).astype(float)
        if w.sum(): bs.append(ag(w))
    bs = np.array(bs); K = len(names) - 1; q = 100 * .025 / K; print(f'== {nm}: {n} configs, {len(P)} pairs; {K} readings besides J; CI level {100 - 100 * .05 / K:.2f} %; median {np.median([r[3] for r in rows]):.0f} s per config')
    out = {}
    for k, nm_ in enumerate(names):
        d = bs[:, k] - bs[:, 0]; lo, hi = np.percentile(d, [q, 100 - q]); out[nm_] = (c0[k], c0[k] - c0[0], lo, hi); print(f'  {nm_:26s} agreement {c0[k]:+.3f} | minus J {c0[k] - c0[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    return out
R = {n: read(n, r) for n, r in (('Qwen2.5', rot('Qwen2.5-7B-Instruct', '2609280220')), ('Qwen3', qwen3()), ('Llama', rot('Llama-3.1-8B-Instruct', '2609281800')))}
if all(R.values()):
    ps = [k for k in R['Qwen2.5'] if k != 'J' and R['Qwen2.5'][k][2] > 0 and R['Qwen3'][k][1] > 0 and R['Llama'][k][1] > 0]; print('PASS (registered rule):', ps or 'none')
