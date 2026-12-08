# 11-26 SILENT ZONE (registered in PROJECT.md before the run; zero GPU). arXiv 2606.19558: per-token KLD stops tracking quality near the
# reference model. Does J's (and root JSD's) equal-memory agreement with RULER fall in the pairs nearest FP16? Pairs within 1 % memory,
# J quartiles of the pool (no tuned cut), config bootstrap. Loaders copied from margin_shift_check.py. Usage: python3 ...
import os, sys, csv, json, glob, numpy as np
sys.path.insert(0, '.'); import types
from scipy.stats import norm, spearmanr
_s = 'torch' not in sys.modules; sys.modules.setdefault('torch', types.ModuleType('torch'))
from utils.func import get_net_info
if _s: sys.modules.pop('torch')
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
F = ('jsd', 'kl_pq', 'ce_q', 'ce_p', 'p_top1', 'p_margin', 'p_entropy', 'q_margin_on_p', 'flip', 'tv_top5')
FAM = [[f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')], ['ruler_vt'], ['ruler_cwe', 'ruler_fwe'], ['ruler_qa_squad', 'ruler_qa_hotpot']]
def readings(X):
    j = np.clip(X[:, 0].astype(float), 0, None); return [np.log(j.mean()), np.log(np.sqrt(j).mean())]
def _old(X):
    c = {k: X[:, j].astype(float) for j, k in enumerate(F)}; j = np.clip(c['jsd'], 0, None); d = c['q_margin_on_p'] - c['p_margin']
    return [np.log(j.mean()), np.log(np.sqrt(j).mean()), np.log(norm.cdf(-(c['p_margin'] + d.mean()) / d.std()).mean()), -d.mean(), np.log(d.std())]
NM = ['J', 'root JSD']
def qwen():
    m = 'Qwen3-8B'; cfg = json.load(open('config/qwen3.json'))[m]; rows, seen = [], set()
    for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
        for r in csv.DictReader(open(D + '/archs.csv')):
            B = f'{D}/m_ruler16k_pro'; z = f'{B}/token_stats/gov_tok_pp512_s128_chat/{r["idx"]}.npz'; fe = f'{B}/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'
            a = json.loads(r['arch_json']); k = json.dumps(a, sort_keys=True)
            if k in seen or (r.get('who') or '').startswith(('knap', 'grid')) or not (os.path.exists(z) and os.path.exists(fe)): continue
            S = {}
            for x in map(json.loads, open(fe)): S.setdefault(x['task'], []).append(float(x['score']))
            if not all(t in S for ts in FAM for t in ts): continue
            seen.add(k); M = get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
            rows.append((M, 100 * np.mean([np.mean([np.mean(S[t]) for t in ts]) for ts in FAM]), readings(np.load(z)['stats'])))
    return rows
def llama(spec):
    D = f'save/awq_table/2609281800_Llama-3.1-8B-Instruct_{T}_rotpool'; mem = {r['idx']: float(r['memory_gib']) for r in csv.DictReader(open(D + '/archs.csv'))}; rows = []
    for f in glob.glob(f'{D}/m_rot_s1/token_stats/{spec}/*.npz'):
        i = os.path.basename(f)[:-4]; R = json.load(open(f'{D}/m_rot_s1/result_{i}.json')).get('ruler', {})
        if not all(t in R for ts in FAM for t in ts): continue
        rows.append((mem[i], 100 * np.mean([np.mean([float(R[t]) for t in ts]) for ts in FAM]), readings(np.load(f)['stats'])))
    return rows

# Pairs within 1 % memory, split at the pool MEDIAN of mean ln J (no tuned cut): low J = near FP16. Agreement = origin correlation of
# dRULER with -d(metric), config bootstrap; difference = low-damage half minus high-damage half. Also continuous: agreement in quartiles.
def read(name, rows):
    M = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); V = np.array([r[2] for r in rows]); n = len(y)
    P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P.T
    dy = y[A] - y[B]; dV = V[A] - V[B]; lv = 0.5 * (V[A, 0] + V[B, 0]); q = np.argsort(np.argsort(lv)) * 4 // len(lv)
    def ag(m, w, k): return -(w[m] * dy[m] * dV[m, k]).sum() / np.sqrt((w[m] * dy[m] ** 2).sum() * (w[m] * dV[m, k] ** 2).sum())
    rg = np.random.default_rng(0); W = []
    for _ in range(3000):
        u = np.bincount(rg.integers(n, size=n), minlength=n); W.append((u[A] * u[B]).astype(float))
    print(f'== {name}: {n} configs, {len(P)} pairs; |dRULER| median per J quartile (low J first) ' + ' '.join(f'{np.median(np.abs(dy[q == g])):.2f}' for g in range(4)))
    one = np.ones(len(P))
    for k, nm in enumerate(NM):
        lo_hi = []
        for g in range(4):
            m = q == g; c = ag(m, one, k); bs = [ag(m, w, k) for w in W if w[m].sum() > 0]; bs = [x for x in bs if np.isfinite(x)]
            lo_hi.append(f'Q{g + 1} {c:+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]')
        lo, hi = q < 2, q >= 2; d = [ag(lo, w, k) - ag(hi, w, k) for w in W if w[lo].sum() > 0 and w[hi].sum() > 0]; d = [x for x in d if np.isfinite(x)]
        print(f'  {nm:9s} agreement by J quartile (Q1 = nearest FP16): ' + ' | '.join(lo_hi) + f' || near minus far half {ag(lo, one, k) - ag(hi, one, k):+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]')
read('Qwen3', qwen())
S_ = [s for s in sorted(os.path.basename(p) for p in glob.glob(f'save/awq_table/2609281800_Llama-3.1-8B-Instruct_{T}_rotpool/m_rot_s1/token_stats/*')) if s.startswith('gov')]
read('Llama rotpool, gov prose', llama(S_[0]))
def qwen25():
    D = f'save/awq_table/2609280220_Qwen2.5-7B-Instruct_{T}_rotpool'; mem = {r['idx']: float(r['memory_gib']) for r in csv.DictReader(open(D + '/archs.csv'))}; rows = []
    for f in glob.glob(f'{D}/m_rot_s1/token_stats/gov_tok_pp128_s32_chat_n32/*.npz'):
        i = os.path.basename(f)[:-4]; R = json.load(open(f'{D}/m_rot_s1/result_{i}.json')).get('ruler', {})
        if not all(t in R for ts in FAM for t in ts): continue
        rows.append((mem[i], 100 * np.mean([np.mean([float(R[t]) for t in ts]) for ts in FAM]), readings(np.load(f)['stats'])))
    return rows
read('Qwen2.5 rotpool, gov prose', qwen25())
