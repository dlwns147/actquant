# 11-26: how much of Qwen3's equal-memory RULER pair differences is sampling noise? per family: observed mean squared pair difference vs
# expected from item sampling: items are the same prompts in every config, so the noise of a pair difference is var_i(d_i)/n of the per-item paired difference.
import os, sys, csv, json, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
FAM = [[f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')], ['ruler_vt'], ['ruler_cwe', 'ruler_fwe'], ['ruler_qa_squad', 'ruler_qa_hotpot']]
FN = ['niah', 'vt', 'aggregation', 'qa']; m = 'Qwen3-8B'; cfg = json.load(open('config/qwen3.json'))[m]
S = {(x['dir'], str(x['idx'])) for x in map(json.loads, open(f'save/multimetric/{m}.jsonl'))}; rows, seen = [], set()
for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
    for r in csv.DictReader(open(D + '/archs.csv')):
        fe = f'{D}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'; a = json.loads(r['arch_json']); k = json.dumps(a, sort_keys=True)
        if k in seen or (r.get('who') or '').startswith(('knap', 'grid')) or (D, r['idx']) not in S or not os.path.exists(fe): continue
        R_ = {}
        for y in map(json.loads, open(fe)): R_.setdefault(y['task'], []).append(100 * float(y['score']))
        if not all(t in R_ for ts in FAM for t in ts): continue
        seen.add(k); M = get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
        mu = [np.mean([np.mean(R_[t]) for t in ts]) for ts in FAM]; rows.append((M, mu, R_, min(len(R_[t]) for ts in FAM for t in ts)))
M = np.array([r[0] for r in rows]); F = np.array([r[1] for r in rows]); n = len(M)
P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P.T
print(f'Qwen3: {n} configs, {len(P)} pairs, examples per task >= {min(r[3] for r in rows)}')
def pv(a, b, ts): return np.mean([np.var(np.array(rows[a][2][t]) - np.array(rows[b][2][t]), ddof=1) / len(rows[a][2][t]) for t in ts]) / len(ts)
NV = np.array([[pv(a, b, ts) for ts in FAM] for a, b in P])
for f in range(4):
    o = ((F[A, f] - F[B, f]) ** 2).mean(); e = NV[:, f].mean(); print(f'  {FN[f]:12s} observed msd {o:6.2f} | sampling-noise msd {e:6.2f} | signal fraction {1 - e / o:+.2f}')
dm = F[A].mean(1) - F[B].mean(1); o = (dm ** 2).mean(); e = (NV.sum(1) / 16).mean(); print(f'  {"macro":12s} observed msd {o:6.2f} | sampling-noise msd {e:6.2f} | signal fraction {1 - e / o:+.2f}')
