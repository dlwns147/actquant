# 11-27 copy of fd_read.py for the REGISTERED PRISM FEATURE-GEOMETRY TEST (rows save/prism/<m>.jsonl; readings oriented higher = better).
# 11-26 REGISTERED DECODE-FIDELITY POOL TEST readout (PROJECT.md): FD = mean first-divergence position of the compressed model's greedy
# continuation from FP16's (16 search prompts, cap 64), O = mean sqrt JSD at the compressed model's own states, J of the same run.
# Equal-memory agreement (pairs within 1 % memory, origin correlation, config bootstrap 2000) with RULER (3 pools) and LongBench-E
# (Qwen3, calibration family). Readings as 'goodness': FD (higher better), -ln O, -ln J. Rule: FD minus J CI above 0 on >= 2 models,
# positive on the third, not below J on Qwen3 LBE.
import os, sys, csv, json, types, hashlib, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/mm_read.py').read(); exec(src[src.index('FAM = '):src.index('def feats')])
lsrc = open('tests/analysis/lbe_read.py').read(); exec(lsrc[lsrc.index('def lbe'):lsrc.index("m = 'Qwen3-8B'")])
LT = ('hotpotqa', '2wikimqa', 'passage_count', 'passage_retrieval_en')
from utils.func import get_net_info
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
def ow(m):   # 11-27: Llama rerun file (A100 only) preferred
    f = f'save/prism/{m}_a100.jsonl' if os.path.exists(f'save/prism/{m}_a100.jsonl') else f'save/prism/{m}.jsonl'
    return {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f))} if os.path.exists(f) else {}
def g(x):
    return {'J': -np.log(x['J']), 'delta': -np.log(x['delta']), 'shape': -np.log(max(x['shape'], 1e-12)), 'scale': -np.log(max(x['scale'], 1e-12)), 'Omega': x['Omega']}
def ruler_of(fe):
    R_ = {}
    for y in map(json.loads, open(fe)): R_.setdefault(y['task'], []).append(float(y['score']))
    return 100 * np.mean([np.mean([np.mean(R_[t]) for t in ts]) for ts in FAM]) if all(t in R_ for ts in FAM for t in ts) else None
def pool_q3():
    m = 'Qwen3-8B'; cfg = json.load(open('config/qwen3.json'))[m]; S = ow(m); rows, seen = [], set()
    for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
        for r in csv.DictReader(open(D + '/archs.csv')):
            fe = f'{D}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'; a = json.loads(r['arch_json']); k = json.dumps(a, sort_keys=True); x = S.get((D, r['idx']))
            if k in seen or (r.get('who') or '').startswith(('knap', 'grid')) or x is None or not os.path.exists(fe): continue
            y = ruler_of(fe)
            if y is None: continue
            seen.add(k); rows.append((get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30, y, lbe(D, r['idx']), g(x)))
    return rows
def pool_rot(m, st):
    D = f'save/awq_table/{st}_{m}_{T}_rotpool'; S = ow(m); mem = {r['idx']: float(r['memory_gib']) for r in csv.DictReader(open(D + '/archs.csv'))}; rows = []
    for (d, i), x in S.items():
        f = f'{D}/m_rot_s1/result_{i}.json'
        if d != D or not os.path.exists(f): continue
        R_ = json.load(open(f)).get('ruler', {})
        if all(t in R_ for ts in FAM for t in ts): rows.append((mem[i], 100 * np.mean([np.mean([float(R_[t]) for t in ts]) for ts in FAM]), None, g(x)))
    return rows
def judge(nm, rows, col):
    rows = [r for r in rows if r[col] is not None]
    if len(rows) < 20: print(f'  {nm}: only {len(rows)} rows'); return None
    M = np.array([r[0] for r in rows]); y = np.array([r[col] for r in rows]); n = len(y); names = list(rows[0][3])
    V = {k: np.array([r[3][k] for r in rows]) for k in names}; P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P.T; dy = y[A] - y[B]
    W = {k: V[k][A] - V[k][B] for k in names}; ag = lambda v, w: float((w * dy * v).sum() / np.sqrt((w * dy ** 2).sum() * (w * v ** 2).sum()))
    c0 = {k: ag(W[k], np.ones(len(P))) for k in names}; rg = np.random.default_rng(0); bs = {k: [] for k in names}
    for _ in range(2000):
        u = np.bincount(rg.integers(n, size=n), minlength=n); w = (u[A] * u[B]).astype(float)
        if w.sum():
            for k in names: bs[k].append(ag(W[k], w) - ag(W['J'], w))
    out = {}
    print(f'  {nm}: {n} configs, {len(P)} pairs | ' + ' | '.join(f'{k} {c0[k]:+.3f}' + ('' if k == 'J' else f' (-J {c0[k] - c0["J"]:+.3f} [{np.percentile(bs[k], 2.5):+.3f}, {np.percentile(bs[k], 97.5):+.3f}])') for k in names))
    return {k: (c0[k] - c0['J'], np.percentile(bs[k], 2.5)) for k in names}
print('== PRISM feature-geometry pool test (agreement with the benchmark at equal memory; readings oriented higher = better)')
q3 = pool_q3(); r1 = judge('Qwen3 RULER', q3, 1); r2 = judge('Qwen3 LongBench-E', q3, 2)
r3 = judge('Llama RULER', pool_rot('Llama-3.1-8B-Instruct', '2609281800'), 1); r4 = judge('Qwen2.5 RULER', pool_rot('Qwen2.5-7B-Instruct', '2609280220'), 1)
if all(x is not None for x in (r1, r3, r4)):
    R = [r1, r3, r4]
    for k_ in ('delta', 'shape'):
        ok = sum(r[k_][1] > 0 for r in R) >= 2 and all(r[k_][0] > 0 for r in R)
        print(f'RULE: {k_} {"PASSES" if ok else "FAILS"} (CI above 0 on {sum(r[k_][1] > 0 for r in R)}/3, positive on {sum(r[k_][0] > 0 for r in R)}/3)')
