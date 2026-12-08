# 11-26 HELD-OUT TEST OF THE FIRST-ORDER READING (registered in PROJECT.md before the run; zero GPU). 4b: a benchmark margin erodes by
# a FIRST-order amount in the output displacement d_t, while JSD_t ~ (1/8) d' F d is SECOND order, so E_t[JSD_t^(1/2)] (mean JS distance)
# is the reading of the right order and E_t[JSD_t] over-weights the few tokens that move most. Prediction: agreement with RULER at equal
# memory rises from p = 2 -> 1 -> 1/2, and p = 1/2 beats J on Qwen2.5-7B (96 rotpool configs, never used for this reading). Usage: python3 ...
import os, sys, csv, json, glob, numpy as np
sys.path.insert(0, '.'); import types
from scipy.stats import norm, spearmanr
_s = 'torch' not in sys.modules; sys.modules.setdefault('torch', types.ModuleType('torch'))
from utils.func import get_net_info
if _s: sys.modules.pop('torch')
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
F = ('jsd', 'kl_pq', 'ce_q', 'ce_p', 'p_top1', 'p_margin', 'p_entropy', 'q_margin_on_p', 'flip', 'tv_top5')
FAM = [[f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')], ['ruler_vt'], ['ruler_cwe', 'ruler_fwe'], ['ruler_qa_squad', 'ruler_qa_hotpot']]
PW = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0); NM = [f'p = {p}' for p in PW]
def readings(X):
    j = np.clip(X[:, F.index('jsd')].astype(float), 0, None); return [np.log((j ** p).mean()) / p for p in PW]
K1 = PW.index(1.0)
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
def rot(m, stamp, spec):
    D = f'save/awq_table/{stamp}_{m}_{T}_rotpool'; mem = {r['idx']: float(r['memory_gib']) for r in csv.DictReader(open(D + '/archs.csv'))}; rows = []
    for f in glob.glob(f'{D}/m_rot_s1/token_stats/{spec}/*.npz'):
        i = os.path.basename(f)[:-4]; R = json.load(open(f'{D}/m_rot_s1/result_{i}.json')).get('ruler', {})
        if not all(t in R for ts in FAM for t in ts): continue
        rows.append((mem[i], 100 * np.mean([np.mean([float(R[t]) for t in ts]) for ts in FAM]), readings(np.load(f)['stats'])))
    return rows
def read(name, rows):
    M = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); V = np.array([r[2] for r in rows]); n = len(y)
    P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01 and a != b]); A, B = P.T
    dy = y[A] - y[B]; dV = V[A] - V[B]
    def wc(w):                                                # weighted correlation through the origin (pairs have no sign convention)
        return np.array([-(w * dy * dV[:, k]).sum() / np.sqrt((w * dy ** 2).sum() * (w * dV[:, k] ** 2).sum()) for k in range(len(NM))])
    c0 = wc(np.ones(len(P))); rg = np.random.default_rng(0); bs = []
    for _ in range(4000):
        u = np.bincount(rg.integers(n, size=n), minlength=n); w = u[A] * u[B]
        if w.sum(): bs.append(wc(w.astype(float)))
    bs = np.array(bs); print(f'== {name}: {n} configs, {len(P)} pairs within 1 % memory, |dRULER| median {np.median(np.abs(dy)):.2f}')
    for k, nm in enumerate(NM):
        lo, hi = np.percentile(bs[:, k], [2.5, 97.5]); d = bs[:, k] - bs[:, K1]; l2, h2 = np.percentile(d, [2.5, 97.5])
        print(f'  {nm:18s} agreement with RULER (higher = better) {c0[k]:+.3f} [{lo:+.3f}, {hi:+.3f}] | minus J {c0[k] - c0[K1]:+.3f} [{l2:+.3f}, {h2:+.3f}]')
for lab, r in (('HELD-OUT Qwen2.5 rotpool, gov prose', rot('Qwen2.5-7B-Instruct', '2609280220', 'gov_tok_pp128_s32_chat_n32')), ('Qwen3 (seen)', qwen()),
               ('Llama rotpool, gov prose (seen)', rot('Llama-3.1-8B-Instruct', '2609281800', 'gov_tok_pp128_s32_chat_n32'))): read(lab, r)
