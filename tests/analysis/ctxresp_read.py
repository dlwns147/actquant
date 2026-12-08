# 11-26 CONTEXT RESPONSE readout (rule in PROJECT.md): equal-memory agreement of R and J (same run) with RULER 16K; R minus J with config
# bootstrap. Pools: Qwen3 (nvbed + dopt + prbf, non-knapsack), Llama rotpool, Qwen2.5 rotpool. Usage: python3 tests/analysis/ctxresp_read.py
import os, sys, csv, json, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
FAM = [[f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')], ['ruler_vt'], ['ruler_cwe', 'ruler_fwe'], ['ruler_qa_squad', 'ruler_qa_hotpot']]
def load(name):
    f = f'save/ctxresp/{name}.jsonl'; return {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f))} if os.path.exists(f) else {}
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
            rows.append((M, 100 * np.mean([np.mean([np.mean(R_[t]) for t in ts]) for ts in FAM]), [np.log(x['J'][next(iter(x['J']))]), np.log(np.mean(x['R'])), np.log(np.mean(x['J']['swap']) if 'swap' in x['J'] else x['J'][next(iter(x['J']))])], x['sec']))
    return rows
def rot(m, stamp):
    D = f'save/awq_table/{stamp}_{m}_{T}_rotpool'; S = load(m); mem = {r['idx']: float(r['memory_gib']) for r in csv.DictReader(open(D + '/archs.csv'))}; rows = []
    for (d, i), x in S.items():
        f = f'{D}/m_rot_s1/result_{i}.json'
        if d != D or not os.path.exists(f): continue
        R_ = json.load(open(f)).get('ruler', {})
        if not all(t in R_ for ts in FAM for t in ts): continue
        rows.append((mem[i], 100 * np.mean([np.mean([float(R_[t]) for t in ts]) for ts in FAM]), [np.log(x['J'][next(iter(x['J']))]), np.log(np.mean(x['R'])), np.log(x['J']['swap'])], x['sec']))
    return rows
def read(nm, rows):
    if len(rows) < 20: print(f'== {nm}: only {len(rows)} rows yet'); return
    M, y = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]); V = np.array([r[2] for r in rows]); n = len(y); N = ['J (documents)', 'R (context response)', 'J (swapped context)']
    P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P.T; dy = y[A] - y[B]; dV = V[A] - V[B]
    ag = lambda w: np.array([-(w * dy * dV[:, k]).sum() / np.sqrt((w * dy ** 2).sum() * (w * dV[:, k] ** 2).sum()) for k in range(3)])
    c0 = ag(np.ones(len(P))); rg = np.random.default_rng(0); bs = []
    for _ in range(4000):
        u = np.bincount(rg.integers(n, size=n), minlength=n); w = (u[A] * u[B]).astype(float)
        if w.sum(): bs.append(ag(w))
    bs = np.array(bs); print(f'== {nm}: {n} configs, {len(P)} pairs within 1 % memory; seconds per config median {np.median([r[3] for r in rows]):.0f}')
    for k in range(3):
        d = bs[:, k] - bs[:, 0]; print(f'  {N[k]:22s} agreement {c0[k]:+.3f} [{np.percentile(bs[:, k], 2.5):+.3f}, {np.percentile(bs[:, k], 97.5):+.3f}] | minus J {c0[k] - c0[0]:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]')
read('Qwen3', qwen3()); read('Llama', rot('Llama-3.1-8B-Instruct', '2609281800')); read('Qwen2.5', rot('Qwen2.5-7B-Instruct', '2609280220'))
