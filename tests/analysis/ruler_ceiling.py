# 11-26 RELIABILITY CEILING (zero GPU, descriptive; v7 lesson 11-19: compute the target's ceiling before a metric test). RULER 16K macro
# of each config is split by item into two halves (per task, alternating in input order); for pairs of configs within 1 % memory the
# origin correlation of (dy half 1, dy half 2) = split-half reliability of the pair differences; Spearman-Brown r = 2 r12 / (1 + r12)
# = reliability of the full-item difference, and sqrt(r) bounds the agreement ANY error-free metric can reach.
import os, sys, csv, json, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
FAM = [[f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')], ['ruler_vt'], ['ruler_cwe', 'ruler_fwe'], ['ruler_qa_squad', 'ruler_qa_hotpot']]
def halves(f):
    S = {}
    for x in map(json.loads, open(f)): S.setdefault(x['task'], []).append(float(x['score']))
    if not all(t in S for ts in FAM for t in ts): return None
    out = []
    for h in (0, 1): out.append(100 * np.mean([np.mean([np.mean(S[t][h::2]) for t in ts]) for ts in FAM]))
    return out + [100 * np.mean([np.mean([np.mean(S[t]) for t in ts]) for ts in FAM])]
def report(nm, M, Y):
    M, Y = np.array(M), np.array(Y); n = len(M); P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P.T
    D = Y[A] - Y[B]; c = lambda u, v: (u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum()); r12 = c(D[:, 0], D[:, 1])
    rg = np.random.default_rng(0); bs = []
    for _ in range(2000):
        u = np.bincount(rg.integers(n, size=n), minlength=n); w = (u[A] * u[B]).astype(float)
        if w.sum(): bs.append((w * D[:, 0] * D[:, 1]).sum() / np.sqrt((w * D[:, 0] ** 2).sum() * (w * D[:, 1] ** 2).sum()))
    sb = lambda r: 2 * r / (1 + r); print(f'== {nm}: {n} configs, {len(P)} pairs; split-half r {r12:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]; full-item reliability {sb(r12):.3f}; ceiling for any metric sqrt = {np.sqrt(max(sb(r12), 0)):.3f} (CI {np.sqrt(max(sb(np.percentile(bs, 2.5)), 0)):.2f} to {np.sqrt(max(sb(np.percentile(bs, 97.5)), 0)):.2f}); |full difference| median {np.median(np.abs(D[:, 2])):.2f}')
m = 'Qwen3-8B'; cfg = json.load(open('config/qwen3.json'))[m]; seen, M, Y = set(), [], []
for d in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
    for r in csv.DictReader(open(d + '/archs.csv')):
        f = f'{d}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'; a = json.loads(r['arch_json']); k = json.dumps(a, sort_keys=True)
        if k in seen or (r.get('who') or '').startswith(('knap', 'grid')) or not os.path.exists(f): continue
        h = halves(f)
        if h: seen.add(k); M.append(get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30); Y.append(h)
report('Qwen3', M, Y)
for m, st in (('Llama-3.1-8B-Instruct', '2609281800'), ('Qwen2.5-7B-Instruct', '2609280220')):
    D = f'save/awq_table/{st}_{m}_{T}_rotpool'; mem = {r['idx']: float(r['memory_gib']) for r in csv.DictReader(open(D + '/archs.csv'))}; M, Y = [], []
    for i in mem:
        c = glob.glob(f'{D}/m_rot_s1/ruler_{i}_len16384*/per_example_s*.jsonl')
        if c:
            h = halves(c[0])
            if h: M.append(mem[i]); Y.append(h)
    if len(M) > 20: report(m, M, Y)
    else: print(m, 'no per-example files', len(M))
