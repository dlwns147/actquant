# REGISTERED 11-22 06:1x (PROJECT.md, METRIC C): context-contribution fidelity C vs J from the same run (tests/far_read.py ctxfid).
# (i) axis-alone: Spearman over the 21 cells of reading damage per GiB vs benchmark damage per GiB (HELMET 32K, LongBench 16K, LongGenBench lgb:30)
# (ii) finals: sign of reading(ours S0) - reading(knapsack) vs sign of the 16K 8-family macro difference, per budget
import os, sys, json, csv, glob, types, numpy as np
from scipy.stats import spearmanr
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
os.chdir('/home1/leesangjun/SJ/actquant/search')
from utils.func import get_net_info
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
DIR = os.environ.get('CTXDIR', '2611220600_ctxfid'); MK = os.environ.get('METRIC', 'C')   # 11-22 07:2x: METRIC=dCE CTXDIR=2611220730_ctxce
HF = {'Recall': ['json_kv'], 'RAG': ['kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'kilt_popqa'], 'Re-rank': ['msmarco_rerank_psg'],
      'ICL': ['icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150']}
LF = {'Single-doc QA': ['qasper'], 'Few-shot': ['trec', 'triviaqa', 'samsum'], 'Summarization': ['qmsum', 'multi_news'], 'Code': ['lcc', 'repobench-p']}


def helmet(D, sub, idx, L):
    o = {}
    for f_, ts in HF.items():
        v = []
        for t in ts:
            p = f'{D}/{sub}/helmet_{idx}_len{L}/{t}.jsonl'
            if not os.path.exists(p): return None
            R = [json.loads(l) for l in open(p)]
            if not R or not all('score' in x for x in R): return None
            v.append(np.mean([100 * float(x['score']) / (100 if t == 'msmarco_rerank_psg' and float(x['score']) > 1 else 1) for x in R]))
        o[f_] = np.mean(v)
    return o


def lb(D, sub, idx):
    o = {}
    for f_, ts in LF.items():
        v = []
        for t in ts:
            p = f'{D}/{sub}/longbench_{idx}/pred/{t}.jsonl'
            if not os.path.exists(p): return None
            R = [json.loads(l) for l in open(p)]
            if not R or not all('score' in x for x in R): return None
            v.append(100 * np.mean([float(x['score']) for x in R]))
        o[f_] = np.mean(v)
    return o


def lgb(D, idx):
    for x in ('m_lgb_h200', 'm_lgb_pro'):
        f = glob.glob(f'{D}/{x}/longgen_{idx}/lgb_30*.jsonl')
        if f: return 100 * np.mean([json.loads(l)['score'] for l in open(f[0])])
    return None


for m, cf_, KN, kf in [('Qwen3-8B', 'qwen3', f'2611101700_Qwen3-8B_{T}_finals', lambda i: 2 * i + 1),
                       ('Llama-3.1-8B-Instruct', 'llama', f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep', lambda i: i)]:
    R = {}
    for f in glob.glob(f'save/awq_table/{DIR}/{m}/L32768/shard*.jsonl'):
        for x in map(json.loads, open(f)): R[x['id']] = x
    fl = glob.glob(f'save/awq_table/{DIR}/{m}/L32768/reference_shard*.json')
    print(f'== {m}: {len(R)} / 41 configs measured' + (f"; floor max J {max(json.load(open(fl[0]))['J']):.1e} C {max(json.load(open(fl[0]))[MK]):.1e}; far gain G {np.mean(json.load(open(fl[0]))['G']):.3f}" if fl else ''))
    if not R: continue
    cfg = json.load(open(f'config/{cf_}.json'))[m]
    mem = lambda a, n: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=n, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
    rd = lambda x, k: float(np.mean(x[k]))
    # (i) axis-alone
    AD = f'save/awq_table/2611210130_{m}_{T}_axisalone'; AA = list(csv.DictReader(open(AD + '/archs.csv')))
    lbsub = 'm_lb16k_h200' if m.startswith('Qwen') else 'm_lb16k_pro'
    a0 = json.loads(AA[0]['arch_json'])
    MAPS = {'HELMET32K': (lambda i: helmet(AD, 'm_helmet50_32768_h200', i, 32768), 32768),
            'LongBench16K': (lambda i: lb(AD, lbsub, i), 16384), 'LongGen': (lambda i: lgb(AD, i), 16384)}
    rows = []
    for r in AA[1:]:
        if r['who'] in R: rows.append(r)
    print(f'   axis-alone cells with C: {len(rows)} / 21')
    verdict_i = {}
    print(f"   {'cell':9s} {'J':>8s} {'Jloc':>8s} {'C':>8s}  C/J   | HELMET32K LB16K LongGen (damage)")
    tab = []
    for r in rows:
        x = R[r['who']]; dm = {}
        for nm, (fn, L) in MAPS.items():
            F, X = fn(0), fn(int(r['idx']))
            if F is None or X is None: dm[nm] = None; continue
            dm[nm] = (np.mean([F[k] - X[k] for k in F]) if isinstance(F, dict) else F - X)
        tab.append((r, x, dm))
        print(f"   {r['who']:9s} {rd(x, 'J'):8.5f} {rd(x, 'Jloc'):8.5f} {rd(x, MK):+8.5f} {rd(x, MK) / max(rd(x, 'J'), 1e-9):5.2f} | " +
              ' '.join(f"{dm[n]:+6.1f}" if dm[n] is not None else '   n/a' for n in MAPS))
    for nm, (fn, L) in MAPS.items():
        T_ = [(r, x, dm) for r, x, dm in tab if dm[nm] is not None]
        if len(T_) < 21:
            print(f'   {nm}: {len(T_)} / 21 cells - not decided'); continue
        g = [mem(a0, L) - mem(json.loads(r['arch_json']), L) for r, _, _ in T_]
        b = [dm[nm] / gg for (r, x, dm), gg in zip(T_, g)]
        s = {k: spearmanr([rd(x, k) / gg for (r, x, dm), gg in zip(T_, g)], b)[0] for k in ('J', 'Jloc', MK)}
        verdict_i[nm] = s
        print(f"   {nm}: Spearman per GiB  J {s['J']:+.2f}  Jloc {s['Jloc']:+.2f}  {MK} {s[MK]:+.2f}  ({MK} - J {s[MK] - s['J']:+.2f})")
    # (ii) finals
    OD = f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep'; KD = f'save/awq_table/{KN}'
    S0 = list(csv.DictReader(open(OD + '/archs.csv'))); agree = {'J': 0, MK: 0}; n = 0; key = {}
    for i in range(10):
        b = S0[i]['budget']; o, k = R.get(f'S0:{b}'), R.get(f'knap:{b}')
        ho, hk, lo, lk = helmet(OD, 'm_helmet50_a100', i, 16384), helmet(KD, 'm_helmet50_a100', kf(i), 16384), lb(OD, 'm_lb16k_a100', i), lb(KD, 'm_lb16k_a100', kf(i))
        if None in (o, k, ho, hk, lo, lk): print(f'   finals {b}: incomplete'); continue
        d8 = np.mean([ho[f] - hk[f] for f in HF] + [lo[f] - lk[f] for f in LF]); n += 1
        line = f'   finals {b}: 8-family macro ours - knapsack {d8:+5.2f}'
        for kk in ('J', MK):
            dd = rd(o, kk) - rd(k, kk); ok = (dd < 0) == (d8 > 0); agree[kk] += ok; key[b, kk] = ok
            line += f' | {kk} ours - knap {dd:+.5f} ({"agree" if ok else "disagree"})'
        print(line)
    print(f"   finals agreement: J {agree['J']} / {n}, {MK} {agree[MK]} / {n}")
    if m.startswith('Qwen') and len(verdict_i) == 3:
        p_i = sum(v[MK] - v['J'] > 0 for v in verdict_i.values()) >= 2
        print(f"   (i) Qwen3 clause C - J > 0 on >= 2 of 3 maps: {p_i}; (ii) agree at 5.155 / 5.762: {key.get(('5.155', MK))} / {key.get(('5.762', MK))}; {MK} >= J count: {agree[MK] >= agree['J']}")
    if m.startswith('Llama') and len(verdict_i) == 3:
        print(f"   (i) Llama clause C >= J - 0.10 on all 3 maps: {all(v[MK] >= v['J'] - 0.10 for v in verdict_i.values())}; (ii) {MK} >= J count: {agree[MK] >= agree['J']}")
