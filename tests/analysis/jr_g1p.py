# REGISTERED 11-22 08:5x G1' (offline): J_r(x) = J(x) + sum_m (r_g(m) - 1) d_m(b_m) with the per-module JSD marginal table on the search
# protocol (save/search/mckp/2611161146_<m>_*_jsd_gov_report_*4096seq*, reference = all 4-bit, d_ref = module at 16) and J(x) = the finals'
# stored search_j (same 4K gov protocol). r_g = B_g / J_g: B_g from the HELMET 32K + LongBench 16K axis-alone maps (each normalised by its
# aggregate rate, averaged, SE-shrunk as in jr_g1.py), J_g = the cell's ADDITIVE J from the same table (sum of its modules' 2-bit d, or
# its K / V 2-bit or 64-pruned option), so r and the adjustment are on one protocol. KV options ((b, gs), p) split as
# r_kc d((b, gs), 0) + r_kp d((4, 128), p) + 1 x (d((b, gs), p) - the two parts).
import os, sys, json, csv, glob, numpy as np, io, contextlib
src = open('tests/analysis/jr_g1.py').read().split("for m, KN, kf in")[0]; exec(src)
W3 = lambda L: {'E': range(0, L // 3), 'M': range(L // 3, 2 * L // 3), 'L': range(2 * L // 3, L)}
GRP = {'self_attn.q_proj': 'qk2', 'self_attn.k_proj': 'qk2', 'self_attn.v_proj': 'vo2', 'self_attn.o_proj': 'vo2', 'mlp.gate_proj': 'mlp2', 'mlp.up_proj': 'mlp2', 'mlp.down_proj': 'mlp2'}
for m, KN, kf in [('Qwen3-8B', f'2611101700_Qwen3-8B_{T}_finals', lambda i: 2 * i + 1), ('Llama-3.1-8B-Instruct', f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep', lambda i: i)]:
    st = json.load(open(glob.glob(f'save/search/mckp/2611161146_{m}_*/iter_mckp.stats')[0]))
    Wm = {(x['loc'][0], x['loc'][1]): x for x in st['marginals'][0]['modules']}; Km = {(x['kind'], x['loc']): x for x in st['marginals'][1]['modules']}
    L = 1 + max(l for _, l in Wm); th = {l: t for t, ls in W3(L).items() for l in ls}
    def dw(mod, l, b):
        x = Wm[mod, l]
        return 0.0 if b == x['ref'] else (x['d_ref'] if b == 16 else x['d'][x['options'].index(b)])
    def dkv(kind, l, bg, p):
        x = Km[kind, l]; o = [list(bg), p]
        if o == x['ref']: return 0.0
        if bg[0] == 16: return x['d_ref']
        return x['d'][x['options'].index(o)]
    # cell additive J at the cell's own move (2-bit / 64-pruned)
    Jg = {}
    for t, ls in W3(L).items():
        for g in ('qk2', 'vo2', 'mlp2'): Jg[f'{g}_{t}'] = sum(dw(mod, l, 2) for mod, gg in GRP.items() if gg == g for l in ls)
        Jg[f'kc2_{t}'] = sum(dkv('ke', l, [2, 128], 0) for l in ls); Jg[f'vc2_{t}'] = sum(dkv('ve', l, [2, 128], 0) for l in ls)
        Jg[f'kp64_{t}'] = sum(dkv('ke', l, [4, 128], 64) for l in ls); Jg[f'vp64_{t}'] = sum(dkv('ve', l, [4, 128], 64) for l in ls)
    AD = f'save/awq_table/2611210130_{m}_{T}_axisalone'; AA = list(csv.DictReader(open(AD + '/archs.csv'))); cellsg = [r_['who'] for r_ in AA[1:]]
    lbsub = 'm_lb16k_h200' if m.startswith('Qwen') else 'm_lb16k_pro'
    B = {}; SE = {}; rg = np.random.default_rng(0)
    def items(D, sub, idx, kind):
        o = {}
        for f_, ts in (HF if kind == 'H' else LF).items():
            for t in ts:
                p = f'{D}/{sub}/helmet_{idx}_len32768/{t}.jsonl' if kind == 'H' else f'{D}/{sub}/longbench_{idx}/pred/{t}.jsonl'
                o[t] = {x['input_sha256']: (100 * float(x['score']) / (100 if t == 'msmarco_rerank_psg' and float(x['score']) > 1 else 1)) if kind == 'H' else 100 * float(x['score']) for x in map(json.loads, open(p))}
        return o
    for nm, sub in [('H', 'm_helmet50_32768_h200'), ('L', lbsub)]:
        FAMS = HF if nm == 'H' else LF; F = items(AD, sub, 0, nm); B[nm] = {}; SE[nm] = {}
        for r_ in AA[1:]:
            X = items(AD, sub, int(r_['idx']), nm)
            D_ = {t: np.array([F[t][k] - X[t][k] for k in sorted(set(F[t]) & set(X[t]))]) for t in F}
            est = lambda pick: np.mean([np.mean([pick(D_[t]).mean() for t in ts]) for ts in FAMS.values()])
            B[nm][r_['who']] = est(lambda d: d); SE[nm][r_['who']] = np.std([est(lambda d: d[rg.integers(len(d), size=len(d))]) for _ in range(300)])
    # 11-22 09:0x (before reading G1'): a rate is defined only where the cell's additive J is resolved (> 2 x the table's |d_ref|-scale
    # floor = the largest |negative| module marginal in the table); unresolved cells keep r = 1 and are left out of tau^2
    floor = max([-v for x in Wm.values() for v in x['d'] if v < 0] + [-v for x in Km.values() for v in x['d'] if v < 0] + [0.0])
    ok = [c for c in cellsg if Jg[c] > 2 * floor]
    agg = {nm: sum(B[nm][c] for c in ok) / sum(Jg[c] for c in ok) for nm in B}
    r0 = {c: np.mean([(B[nm][c] / Jg[c]) / agg[nm] for nm in B]) for c in ok}
    se = {c: 0.5 * np.sqrt(sum((SE[nm][c] / Jg[c] / agg[nm]) ** 2 for nm in B)) for c in ok}
    tau2 = max(np.var([r0[c] for c in ok]) - np.mean([se[c] ** 2 for c in ok]), 0.0)
    r = {c: (1 + (r0[c] - 1) * tau2 / (tau2 + se[c] ** 2)) if c in ok else 1.0 for c in cellsg}
    print(f'   resolved cells {len(ok)} / 21 (floor {floor:.1e}); unresolved: {[c for c in cellsg if c not in ok]}')
    print(f'== {m}: additive cell J (x1e3) ' + ' '.join(f'{c} {1e3 * Jg[c]:.1f}' for c in cellsg))
    json.dump(dict(model=m, rates=r, table=glob.glob(f'save/search/mckp/2611161146_{m}_*/iter_mckp.stats')[0], tau2=tau2), open(f'tests/analysis/jr_rates_{m}.json', 'w'))   # utils/price_adj.py
    print(f'   shrunk rates (tau^2 {tau2:.2f}): ' + ' '.join(f'{c} {r[c]:.2f}' for c in cellsg))
    def adj(a):
        s = 0.0
        for mod, g in GRP.items():
            for l in range(L): s += (r[f'{g}_{th[l]}'] - 1) * dw(mod, l, a['q']['w'][mod][l])
        for kind, kk, c1, c2 in (('ke', 'k', 'kc2', 'kp64'), ('ve', 'v', 'vc2', 'vp64')):
            for l in range(L):
                bg, p = a['q'][kk][l], a['p'][kk][l]; t = th[l]
                tot = dkv(kind, l, bg, p); db = dkv(kind, l, bg, 0) if p else tot; dp = dkv(kind, l, [4, 128], p) if p else 0.0
                s += (r[f'{c1}_{t}'] - 1) * db + (r[f'{c2}_{t}'] - 1) * dp
        return s
    OD = f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep'; S0 = list(csv.DictReader(open(OD + '/archs.csv'))); KD = f'save/awq_table/{KN}'; K = list(csv.DictReader(open(KD + '/archs.csv')))
    J4 = {}
    for f in glob.glob(f'save/awq_table/2611220900_jr4k/{m}/shard*.jsonl'):
        for x in map(json.loads, open(f)): J4[x['id']] = float(np.mean(x['J']))
    if len(J4) < 20: print(f'   finals J on the search protocol: {len(J4)} / 20 - wait'); continue
    agJ = agR = n = 0
    for i in range(10):
        b = S0[i]['budget']; ho, hk = helmet(OD, 'm_helmet50_a100', i, 16384), helmet(KD, 'm_helmet50_a100', kf(i), 16384); lo, lk = lb(OD, 'm_lb16k_a100', i), lb(KD, 'm_lb16k_a100', kf(i))
        d8 = np.mean([ho[f] - hk[f] for f in HF] + [lo[f] - lk[f] for f in LF]); n += 1
        ao, ak = json.loads(S0[i]['arch_json']), json.loads(K[kf(i)]['arch_json']); jo, jk = J4[f'S0:{b}'], J4[f'knap:{b}']
        dJ = jo - jk; dR = (jo + adj(ao)) - (jk + adj(ak))
        aJ, aR = (dJ < 0) == (d8 > 0), (dR < 0) == (d8 > 0); agJ += aJ; agR += aR
        print(f'   {b}: 8-family ours - knap {d8:+5.2f} | J {dJ:+.5f} {"agree" if aJ else "DISAGREE"} | J_r {dR:+.5f} {"agree" if aR else "DISAGREE"}  (adjustment ours {adj(ao):+.4f} knap {adj(ak):+.4f})')
    print(f'   agreement J {agJ} / {n}, J_r {agR} / {n}')
