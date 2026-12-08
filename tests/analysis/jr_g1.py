# REGISTERED 11-22 08:3x G1 (offline) of the calibrated-price objective J_r = J + sum_g (r_g / rbar - 1) J_g n_g(x).
# J, J_g from the same 32K PG19 run (2611220600_ctxfid); r_g = B_g / J_g from the axis-alone maps (task profile of the 16K verdict:
# HELMET 32K and LongBench 16K maps, each normalised by its own aggregate rate, averaged); n_g(x) = the config's noise power in cell g
# relative to the cell's 2-bit move (4^(2-b); pruning p / 64). Configs: finals S0 vs knapsack (never used to build r).
# SHRINK=1 (as registered): r_g -> 1 + (r_g - 1) tau^2 / (tau^2 + se_g^2), se_g from a paired item bootstrap of B_g, tau^2 by moments.
import os, sys, json, csv, numpy as np
exec(open('tests/analysis/ctx_an.py').read().split('for m, cf_, KN, kf in')[0])
def cells_n(a):
    w = a['q']['w']; L = len(w['mlp.up_proj']); th = {'E': range(0, L // 3), 'M': range(L // 3, 2 * L // 3), 'L': range(2 * L // 3, L)}; o = {}; n = lambda b: 4.0 ** (2 - b)
    for t, ls in th.items():
        ls = list(ls)
        o[f'qk2_{t}'] = np.mean([n(w[k][l]) for k in ('self_attn.q_proj', 'self_attn.k_proj') for l in ls])
        o[f'vo2_{t}'] = np.mean([n(w[k][l]) for k in ('self_attn.v_proj', 'self_attn.o_proj') for l in ls])
        o[f'mlp2_{t}'] = np.mean([n(w[k][l]) for k in ('mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj') for l in ls])
        o[f'kc2_{t}'] = np.mean([n(a['q']['k'][l][0]) for l in ls]); o[f'vc2_{t}'] = np.mean([n(a['q']['v'][l][0]) for l in ls])
        o[f'kp64_{t}'] = np.mean([a['p']['k'][l] for l in ls]) / 64; o[f'vp64_{t}'] = np.mean([a['p']['v'][l] for l in ls]) / 64
    return o
for m, KN, kf in [('Qwen3-8B', f'2611101700_Qwen3-8B_{T}_finals', lambda i: 2 * i + 1), ('Llama-3.1-8B-Instruct', f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep', lambda i: i)]:
    R = {}
    for sh in range(4):
        for x in map(json.loads, open(f'save/awq_table/2611220600_ctxfid/{m}/L32768/shard{sh}.jsonl')): R[x['id']] = float(np.mean(x['J']))
    AD = f'save/awq_table/2611210130_{m}_{T}_axisalone'; AA = list(csv.DictReader(open(AD + '/archs.csv')))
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
            B[nm][r_['who']] = est(lambda d: d)
            SE[nm][r_['who']] = np.std([est(lambda d: d[rg.integers(len(d), size=len(d))]) for _ in range(300)])
    cellsg = [r['who'] for r in AA[1:]]; Jg = {c: R[c] for c in cellsg}
    rate = {}
    for nm in B:
        agg = sum(B[nm].values()) / sum(Jg.values()); rate[nm] = {c: (B[nm][c] / Jg[c]) / agg for c in cellsg}
    r = {c: np.mean([rate[nm][c] for nm in B]) for c in cellsg}
    if os.environ.get('SHRINK', '1') == '1':
        se = {c: 0.5 * np.sqrt(sum((SE[nm][c] / Jg[c] / (sum(B[nm].values()) / sum(Jg.values()))) ** 2 for nm in B)) for c in cellsg}
        tau2 = max(np.var([r[c] for c in cellsg]) - np.mean([se[c] ** 2 for c in cellsg]), 0.0)
        r = {c: 1 + (r[c] - 1) * tau2 / (tau2 + se[c] ** 2) for c in cellsg}
        print(f'   shrinkage: tau^2 {tau2:.2f}; se range {min(se.values()):.2f}-{max(se.values()):.2f}')
    print(f'== {m}: r_g (benchmark / J exchange rate, 1 = average): ' + ' '.join(f'{c} {r[c]:.2f}' for c in cellsg))
    OD = f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep'; S0 = list(csv.DictReader(open(OD + '/archs.csv'))); KD = f'save/awq_table/{KN}'; K = list(csv.DictReader(open(KD + '/archs.csv')))
    Jr = lambda rid, a: R[rid] + sum((r[c] - 1) * Jg[c] * v for c, v in cells_n(a).items())
    agJ = agR = n = 0
    for i in range(10):
        b = S0[i]['budget']; ho, hk = helmet(OD, 'm_helmet50_a100', i, 16384), helmet(KD, 'm_helmet50_a100', kf(i), 16384); lo, lk = lb(OD, 'm_lb16k_a100', i), lb(KD, 'm_lb16k_a100', kf(i))
        d8 = np.mean([ho[f] - hk[f] for f in HF] + [lo[f] - lk[f] for f in LF]); n += 1
        dJ = R[f'S0:{b}'] - R[f'knap:{b}']; dR = Jr(f'S0:{b}', json.loads(S0[i]['arch_json'])) - Jr(f'knap:{b}', json.loads(K[kf(i)]['arch_json']))
        aJ, aR = (dJ < 0) == (d8 > 0), (dR < 0) == (d8 > 0); agJ += aJ; agR += aR
        print(f'   {b}: 8-family ours - knap {d8:+5.2f} | J {dJ:+.5f} {"agree" if aJ else "DISAGREE"} | J_r {dR:+.5f} {"agree" if aR else "DISAGREE"}')
    print(f'   agreement J {agJ} / {n}, J_r {agR} / {n}')
# 11-22 08:5x readout: per-cell decomposition of J_r(ours) - J_r(knapsack) at one budget (BUD env), Qwen3
if os.environ.get('BUD'):
    m = 'Qwen3-8B'; b = os.environ['BUD']; i = [s['budget'] for s in S0].index(b) if m in OD else None
