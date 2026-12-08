# 11-26 root cause of J's weak Qwen3 agreement: which RULER family carries the equal-memory differences J misses.
# Per family f: share of macro dRULER variance (cov(dy_f, dy)/var(dy)) and J's agreement with dy_f; same pairs/metric as mm_read.
import os, sys, csv, json, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
FAM = [[f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')], ['ruler_vt'], ['ruler_cwe', 'ruler_fwe'], ['ruler_qa_squad', 'ruler_qa_hotpot']]
FN = ['niah', 'vt', 'aggregation', 'qa']
def load(n): return {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f'save/multimetric/{n}.jsonl'))}
def J(x): return np.log(np.mean(x['src']['chat:gov_report']['jsd']))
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
            rows.append((M, [100 * np.mean([np.mean(R_[t]) for t in ts]) for ts in FAM], J(x)))
    return rows
def rot(m, st):
    D = f'save/awq_table/{st}_{m}_{T}_rotpool'; S = load(m); mem = {r['idx']: float(r['memory_gib']) for r in csv.DictReader(open(D + '/archs.csv'))}; rows = []
    for (d, i), x in S.items():
        f = f'{D}/m_rot_s1/result_{i}.json'
        if d != D or not os.path.exists(f): continue
        R_ = json.load(open(f)).get('ruler', {})
        if all(t in R_ for ts in FAM for t in ts): rows.append((mem[i], [100 * np.mean([float(R_[t]) for t in ts]) for ts in FAM], J(x)))
    return rows
for nm, rows in (('Qwen2.5', rot('Qwen2.5-7B-Instruct', '2609280220')), ('Qwen3', qwen3()), ('Llama', rot('Llama-3.1-8B-Instruct', '2609281800'))):
    M = np.array([r[0] for r in rows]); F = np.array([r[1] for r in rows]); v0 = np.array([r[2] for r in rows]); n = len(M)
    P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P.T
    dF = F[A] - F[B]; dy = dF.mean(1); v = -(v0[A] - v0[B])
    ag = lambda d: (d * v).sum() / np.sqrt((d ** 2).sum() * (v ** 2).sum())
    print(f'== {nm}: {n} configs, {len(P)} pairs | macro J agreement {ag(dy):+.3f} | family means ' + ' '.join(f'{FN[f]} {F[:, f].mean():.1f}' for f in range(4)))
    for f in range(4):
        sh = (dF[:, f] / 4 * dy).sum() / (dy ** 2).sum()
        print(f'  {FN[f]:12s} share of macro difference variance {sh:+.2f} | rms pair diff {np.sqrt((dF[:, f] ** 2).mean()):5.2f} | J agreement with this family {ag(dF[:, f]):+.3f}')
