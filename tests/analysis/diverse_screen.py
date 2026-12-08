# 11-26 DIVERSE-ASPECT SCREEN on stored token statistics (registered in PROJECT.md before the run; zero GPU; user: 'is root jsd enough?
# did you suggest new search metrics in diverse aspects?'). Readings not tested before: temporal (survival, growth), document (worst,
# geometric mean, dispersion), each a function of the stored per-token JSD / flip, the document id and the position. Equal-memory
# agreement with RULER, pairs within 1 % memory, config bootstrap, Bonferroni over the 6. Pools: Qwen2.5 + Llama rotpool + Qwen3. Usage: python3 ...
import os, sys, csv, json, glob, numpy as np
sys.path.insert(0, '.'); import types
_s = 'torch' not in sys.modules; sys.modules.setdefault('torch', types.ModuleType('torch'))
from utils.func import get_net_info
if _s: sys.modules.pop('torch')
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
F = ('jsd', 'kl_pq', 'ce_q', 'ce_p', 'p_top1', 'p_margin', 'p_entropy', 'q_margin_on_p', 'flip', 'tv_top5')
FAM = [[f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')], ['ruler_vt'], ['ruler_cwe', 'ruler_fwe'], ['ruler_qa_squad', 'ruler_qa_hotpot']]
NM = ['J', 'survival (run length)', 'end-of-window J', 'JSD growth slope', 'worst document J', 'geometric mean of document J', 'document dispersion of ln J']
def readings(f):
    z = np.load(f); X = z['stats']; doc, pos = z['doc'], z['pos']; j = np.clip(X[:, F.index('jsd')].astype(float), 0, None); fl = X[:, F.index('flip')] > 0.5
    ds = []; runs = []; slope = []; end = []
    for d in np.unique(doc):
        m = doc == d; o = np.argsort(pos[m], kind='stable'); jd = j[m][o]; fd = fl[m][o]; x = np.arange(len(jd)) / max(len(jd) - 1, 1)
        ds.append(jd.mean()); b = np.polyfit(x, jd, 1); slope.append(b[0]); end.append(max(b[0] + b[1], 1e-9))
        L = np.diff(np.concatenate([[-1], np.flatnonzero(fd), [len(fd)]])) - 1; runs.append(((L ** 2).sum()) / max(L.sum(), 1))
    ds = np.array(ds) + 1e-12
    return [np.log(j.mean()), -np.log(np.mean(runs) + 1e-9), np.log(np.mean(end)), np.mean(slope) / j.mean(), np.log(ds.max()), np.log(ds).mean(), np.log(ds).std()]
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
            rows.append((M, 100 * np.mean([np.mean([np.mean(S[t]) for t in ts]) for ts in FAM]), readings(z)))
    return rows
def rot(m, stamp):
    D = f'save/awq_table/{stamp}_{m}_{T}_rotpool'; mem = {r['idx']: float(r['memory_gib']) for r in csv.DictReader(open(D + '/archs.csv'))}; rows = []
    for f in glob.glob(f'{D}/m_rot_s1/token_stats/gov_tok_pp128_s32_chat_n32/*.npz'):
        i = os.path.basename(f)[:-4]; R = json.load(open(f'{D}/m_rot_s1/result_{i}.json')).get('ruler', {})
        if not all(t in R for ts in FAM for t in ts): continue
        rows.append((mem[i], 100 * np.mean([np.mean([float(R[t]) for t in ts]) for ts in FAM]), readings(f)))
    return rows
def read(name, rows):
    M = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); V = np.array([r[2] for r in rows]); n = len(y); K = V.shape[1] - 1
    P = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = P.T; dy = y[A] - y[B]; dV = V[A] - V[B]
    wc = lambda w: np.array([-(w * dy * dV[:, k]).sum() / np.sqrt((w * dy ** 2).sum() * (w * dV[:, k] ** 2).sum()) for k in range(K + 1)])
    c0 = wc(np.ones(len(P))); rg = np.random.default_rng(0); bs = []
    for _ in range(4000):
        u = np.bincount(rg.integers(n, size=n), minlength=n); w = (u[A] * u[B]).astype(float)
        if w.sum(): bs.append(wc(w))
    bs = np.array(bs); q = 100 * .025 / K; print(f'== {name}: {n} configs, {len(P)} pairs (CI = {100 - 100 * .05 / K:.1f} %)')
    for k, nm in enumerate(NM):
        d = bs[:, k] - bs[:, 0]; print(f'  {nm:30s} agreement {c0[k]:+.3f} | minus J {c0[k] - c0[0]:+.3f} [{np.percentile(d, q):+.3f}, {np.percentile(d, 100 - q):+.3f}]')
read('Qwen2.5 rotpool', rot('Qwen2.5-7B-Instruct', '2609280220')); read('Llama rotpool', rot('Llama-3.1-8B-Instruct', '2609281800')); read('Qwen3', qwen())
