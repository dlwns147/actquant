"""E-0185 scoring (frozen with results/prereg.md; definitions here are the prereg's). Bootstrap: paired over histories / items, 10,000 resamples,
numpy default_rng(0), 95 % percentile CI.
usage:
  ana185.py exp0 PROBE.npz [PROBE2.npz ...] --plan HX1017.pt --out exp0.json      runtime facts + predictor ordering vs the oracle (v2)
  ana185.py gates OUTDIR --out gates.json                                         parity (gpar graph / eager / eager+null hook) + G0 + G0q
  ana185.py x4 OUTDIR --out x4.json                                               B2T format deficit + HX1017 headroom (answer window)
  ana185.py exp1 OUTDIR --out exp1.json                                           Exp 1 contrasts + frozen decision
  ana185.py exp2a OUTDIR --out exp2a.json                                         Phase A 2x2
  ana185.py exp2b OUTDIR --out exp2b.json                                         Phase B manipulations at the first divergence"""
import json, sys, os, glob, argparse, collections
import numpy as np
TE_ID = 248069; RANKS = (4, 8, 16, 32); NB = 10000


def boot(v):
    v = np.asarray(v, float); rng = np.random.default_rng(0)
    if len(v) == 0: return dict(m=None, lo=None, hi=None, n=0)
    b = v[rng.integers(0, len(v), (NB, len(v)))].mean(1)
    return dict(m=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=int(len(v)))


def excl0(b): return b['n'] > 0 and (b['lo'] > 0 or b['hi'] < 0)


def rows(d, pat):
    out = []
    for f in sorted(glob.glob(f'{d}/{pat}')):
        for l in open(f): out.append(json.loads(l))
    return out


# ------------------------------------------------------------------ Exp 0
def exp0(a):
    import torch
    plan = torch.load(a.plan, weights_only=False)['plan']
    S = collections.defaultdict(lambda: collections.defaultdict(float)); A_, B_ = collections.defaultdict(list), collections.defaultdict(list); lag = {}
    keys = None
    for f in a.files:
        z = np.load(f, allow_pickle=True); keys = list(z['ser_keys']); kx = {k: i for i, k in enumerate(keys)}
        for j in range(24):
            if f'L{j}_ser' not in z: continue
            X = z[f'L{j}_ser'].astype(np.float64)              # [steps, keys, n, H]
            live = X[:, kx['live']] > 0; has = X[:, kx['has']] > 0
            for h in range(X.shape[3]):
                b = int(plan[j][0][h]); key = (j, h, b)
                lv = live[:, :, h]; hs = has[:, :, h]
                A_[key].append(X[:, kx['a'], :, h][lv]); B_[key].append(X[:, kx['bk2'], :, h][lv])
                for k in ['e2', 'vis2', 'visq2', 'iso', 'vis2s'] + [f'resV{r}' for r in RANKS] + [f'resR{r}' for r in RANKS]:
                    S[key][k] += float(np.nansum(np.where(hs, X[:, kx[k], :, h], 0.0)))
                S[key]['ns'] += float((hs & np.isfinite(X[:, kx['vis2s'], :, h])).sum())       # subsampled subspace-read steps (PSUB)
                for k in ['e2w'] + [f'ev{r}' for r in RANKS]:
                    S[key][k] += float(np.nansum(X[:, kx[k], :, h]))
                for r in RANKS: S[key][f'rcap{r}'] += float(np.nansum(np.where(hs, X[:, kx[f'rcap{r}'], :, h], 0.0)))
                S[key]['n'] += float(hs.sum())
            for nm in ('lag', 'lagc', 'lagn'):
                lag.setdefault((j, nm), 0); lag[(j, nm)] = lag[(j, nm)] + z[f'L{j}_{nm}'].sum(0)       # [H, NLAG+1]
    out = dict(heads={}, by_bits={}, by_layer={}, rank_rule=None)
    tot = collections.defaultdict(float)
    for key in S:
        j, h, b = key; s = S[key]; av = np.concatenate(A_[key]); bv = np.concatenate(B_[key])
        expand = av * np.maximum(1.0, np.abs(1.0 - bv))
        out['heads'][f'{j}:{h}'] = dict(bits=b, a_q=[float(x) for x in np.quantile(av, [0, .01, .5, .99, 1])], bk2_q=[float(x) for x in np.quantile(bv, [0, .01, .5, .99, 1])],
                                       frac_expanding=float((expand > 1 + 1e-6).mean()), e2=s['e2'] / max(s['n'], 1), align=s['vis2'] / max(s['iso'], 1e-30),
                                       q_vs_r=s['visq2'] / max(s['vis2'], 1e-30), capV={r: 1 - s[f'resV{r}'] / max(s['vis2s'], 1e-30) for r in RANKS},
                                       capR={r: 1 - s[f'resR{r}'] / max(s['vis2s'], 1e-30) for r in RANKS}, evfrac={r: s[f'ev{r}'] / max(s['e2w'], 1e-30) for r in RANKS},
                                       rcap={r: s[f'rcap{r}'] / max(s['ns'], 1) for r in RANKS}, n=s['n'])
        for grp in (('bits', b), ('layer', j), ('all', 0)):
            for k, v in s.items(): tot[(grp, k)] += v
    def agg(grp):
        g = lambda k: tot[(grp, k)]
        return dict(n=g('n'), align=g('vis2') / max(g('iso'), 1e-30), q_vs_r=g('visq2') / max(g('vis2'), 1e-30), e2=g('e2') / max(g('n'), 1),
                    capV={r: 1 - g(f'resV{r}') / max(g('vis2s'), 1e-30) for r in RANKS}, capR={r: 1 - g(f'resR{r}') / max(g('vis2s'), 1e-30) for r in RANKS},
                    evfrac={r: g(f'ev{r}') / max(g('e2w'), 1e-30) for r in RANKS})
    for b in sorted({k[1] for (k, _) in tot if k[0] == 'bits'}): out['by_bits'][b] = agg(('bits', b))
    for j in range(24):
        if (('layer', j), 'n') in tot: out['by_layer'][j] = agg(('layer', j))
    out['all'] = agg(('all', 0))
    # lag: pooled signed autocorrelation of read-visible parts, rho(l) = sum <x_t, x_{t-l}> / sum ||x_t||^2 (per layer, over heads)
    out['lag'] = {}
    for j in range(24):
        if (j, 'lag') not in lag: continue
        L = lag[(j, 'lag')]; C = lag[(j, 'lagc')]; N = lag[(j, 'lagn')]
        rho = L.sum(0) / max(L.sum(0)[0], 1e-30); cosm = C.sum(0) / np.maximum(N.sum(0), 1)
        out['lag'][j] = dict(rho=[float(x) for x in rho], sum_rho_1_32=float(rho[1:].sum()), mean_cos=[float(x) for x in cosm], sum_cos_1_32=float(cosm[1:].sum()))
    # v2: rank is FIXED at 8 (review v1); the v1 rank rule is reported only
    cap = out['all']['capV']; out['rank_rule_v1_report_only'] = dict(capV=cap, rank=next((r for r in RANKS if cap[r] >= 0.5), 32))
    out['ordering'] = ordering(a.files, plan)
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(dict(all=out['all'], by_bits=out['by_bits'], ordering=out['ordering']['summary']), indent=1))


def spearman(x, y):
    from scipy.stats import rankdata
    if len(x) < 3: return np.nan
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0: return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


PRED = ('e2', 'omega', 'causal', 'ev8')


def ordering(files, plan):
    """Exp 0 predictor ordering (frozen, prereg v2). Oracle slots: a write every SW steps per (history, layer), its residual propagated over HOR future
    reads of the same history: oracle = sum ||E^T g||^2, oraclew = sum mean_S (G . E^T g)^2 (Fisher; slots with full G coverage only).
    Predictors known at write time: e2 = ||E||^2; omega = sum_k ||E_k.||^2 omega_hk (STEPQuant static omega = E[r_k^2], pooled over the run);
    causal = full-rank estimate from the last 64 reads r (h_eff / 64 sum ||E^T r||^2); ev8 = energy in the causal rank-8 query subspace (the V arm).
    (A) across heads within width: per (history, slot time, width) Spearman over heads (all layers) of predictor vs target, averaged per history;
    (B) temporal within head: per (history, layer, head) Spearman over slots, averaged per history. Bootstrap over histories (paired)."""
    recs = []                                                             # (hist, layer, slot_n, head, bits, preds..., oracle, oraclew, wok)
    hid = 0
    for f in files:
        z = np.load(f, allow_pickle=True); nrow = len(z['probe_slots'])
        for j in range(24):
            if f'L{j}_or_n' not in z: continue
            om = z[f'L{j}_omega']                                         # [H, K]
            n_ = z[f'L{j}_or_n']; live = z[f'L{j}_or_live'] > 0; e2 = z[f'L{j}_or_e2']; ca = z[f'L{j}_or_causal']; orc = z[f'L{j}_or_oracle']
            orw = z[f'L{j}_or_oraclew']; wc = z[f'L{j}_or_wcov']; er = z[f'L{j}_or_erow']; ev = z[f'L{j}_or_ev8']
            omg = (er * om[None, None]).sum(-1)                           # [slots, n, H]
            cg1 = z[f'L{j}_or_cg0.01'] if f'L{j}_or_cg0.01' in z else np.full(e2.shape, np.nan); cg2 = z[f'L{j}_or_cg0.1'] if f'L{j}_or_cg0.1' in z else np.full(e2.shape, np.nan)
            for si in range(len(n_)):
                for r in range(nrow):
                    if not live[si, r].all(): continue
                    for h in range(e2.shape[-1]):
                        recs.append((hid + r, j, int(n_[si]), h, int(plan[j][0][h]), e2[si, r, h], omg[si, r, h], ca[si, r, h], ev[si, r, h], orc[si, r, h], orw[si, r, h], wc[si, r] >= 64,
                                     cg1[si, r, h], cg2[si, r, h]))
        hid += nrow
    import pandas as pd
    df = pd.DataFrame(recs, columns=['hist', 'layer', 'n', 'head', 'bits'] + list(PRED) + ['oracle', 'oraclew', 'wok', 'cg01', 'cg1'])
    if len(df) == 0: return dict(summary='no slots')
    out = dict(n_slots=int(len(df)), n_hist=int(df['hist'].nunique()), A={}, B={}, summary={}, by_bits={})

    def gspear(d, keys, tgt):
        cols = list(PRED) + [tgt]; Rk = d.groupby(keys)[cols].rank(); Rk[keys] = d[keys].values
        Cc = Rk[cols] - Rk.groupby(keys)[cols].transform('mean'); Cc[keys] = d[keys].values
        cnt = Cc.groupby(keys)[tgt].count(); res = {}
        for p_ in PRED:
            num = (Cc[p_] * Cc[tgt]).groupby([Cc[k] for k in keys]).sum()
            den = np.sqrt((Cc[p_] ** 2).groupby([Cc[k] for k in keys]).sum() * (Cc[tgt] ** 2).groupby([Cc[k] for k in keys]).sum())
            rho = (num / den.replace(0, np.nan))[cnt >= 5]
            res[p_] = rho.groupby(level='hist').mean()                   # per-history mean over groups
        return pd.DataFrame(res)
    for tgt in ('oracle', 'oraclew'):
        d = df if tgt == 'oracle' else df[df['wok'] > 0]
        if len(d) == 0: continue
        for mode, keys in (('A', ['hist', 'n', 'bits']), ('B', ['hist', 'layer', 'head'])):
            per = gspear(d, keys, tgt)
            fin = lambda v: v[np.isfinite(v)]
            res = {f'rho_{p_}': boot(fin(per[p_].values)) for p_ in PRED}
            for x, y_ in (('causal', 'e2'), ('causal', 'omega'), ('ev8', 'e2'), ('omega', 'e2'), ('causal', 'ev8')):
                res[f'{x}_minus_{y_}'] = boot(fin((per[x] - per[y_]).values))
            out[mode][tgt] = res
        out['by_bits'][tgt] = {int(b): {p_: spearman(g_[p_].values, g_[tgt].values) for p_ in PRED} for b, g_ in d.groupby('bits')}
    # codec gain (coordinator 12-21; report only): per head medians over slots/histories, by width; read-visibility = oracle / e2
    hd = df.assign(vis=df['oracle'] / df['e2'].clip(lower=1e-30)).groupby(['layer', 'head', 'bits'])[['cg01', 'cg1', 'vis', 'e2', 'oracle']].median().reset_index()
    out['codec_gain'] = dict(by_bits={int(b): dict(cg01=float(g_['cg01'].median()), cg1=float(g_['cg1'].median()), vis=float(g_['vis'].median()), n_heads=int(len(g_)))
                                      for b, g_ in hd.groupby('bits')},
                             J_vs_nonJ={grp: {int(b): dict(cg01=float(g_['cg01'].median()), cg1=float(g_['cg1'].median()), vis=float(g_['vis'].median()),
                                                           e2=float(g_['e2'].median()), oracle=float(g_['oracle'].median()), n_heads=int(len(g_))) for b, g_ in hh.groupby('bits')}
                                        for grp, hh in (('J', hd[hd['layer'].isin([11, 12, 14])]), ('nonJ', hd[~hd['layer'].isin([11, 12, 14])]))},
                             rho_heads_cg01_vs_vis=spearman(hd['cg01'].values, hd['vis'].values), rho_heads_cg01_vs_oracle=spearman(hd['cg01'].values, hd['oracle'].values),
                             rho_heads_cg01_vs_e2=spearman(hd['cg01'].values, hd['e2'].values),
                             heads=hd.round(6).to_dict(orient='records'))
    A = out['A']['oracle']
    out['summary'] = dict(rho_A_oracle={p: A[f'rho_{p}']['m'] for p in PRED}, causal_minus_e2_A=A['causal_minus_e2'], causal_minus_omega_A=A['causal_minus_omega'],
                          CAUSAL_CAPTURES=bool(excl0(A['causal_minus_e2']) and A['causal_minus_e2']['m'] > 0),
                          CAUSAL_REPRODUCES_ORACLE=bool(A['rho_causal']['m'] is not None and A['rho_causal']['lo'] >= 0.5),
                          fisher=dict(rho_A_oraclew={p: out['A']['oraclew'][f'rho_{p}']['m'] for p in PRED}, causal_minus_e2=out['A']['oraclew']['causal_minus_e2']))
    return out


# ------------------------------------------------------------------ gates
def gates(a):
    d = a.dir; out = {}
    def load(tag): return {r['rid']: r for r in rows(d, f'{tag}*.jsonl')}
    G, E_, H = load('gpar_g_'), load('gpar_e_'), load('gparh_e_')
    out['parity'] = dict(graph_vs_eager=sum(G[k]['gen'] == E_[k]['gen'] for k in G if k in E_), eager_vs_nullhook=sum(E_[k]['gen'] == H[k]['gen'] for k in E_ if k in H), n=len(E_))
    def klwin(r, ref_rows, lo, hi):
        # st[i] is the step with n = len(gen) = s0 + i (s0 = max(1, stat_from): the first decode step is n = 1), whose distribution emits gen[n]
        # from the context gen[:n]; the window runs until the CHANNEL row's first token divergence from the reference (inclusive: same context)
        p, others = ref_rows; o = others[0]
        n_same = next((i for i in range(min(len(o['gen']), len(p['gen']))) if o['gen'][i] != p['gen'][i]), min(len(o['gen']), len(p['gen'])))
        s0 = max(1, others[0]['stat_from']); win = [i for i in range(len(others[0]['st'])) if lo <= s0 + i < min(hi, n_same + 1)]
        return [float(np.mean([o_['st'][i][4] for i in win])) if win else None for o_ in others] + [len(win), n_same]
    for tag, (A, B, C) in (('G0', ('PERT', 'DIN', 'EX')), ('G0q', ('DIRECT', 'DCH', 'BASE'))):
        g0 = load('g0q_' if tag == 'G0q' else 'g0_'); res = []
        for k, r in g0.items():
            if not k.endswith('_' + B): continue
            p = g0[k.replace('_' + B, '_' + A)]; c = g0[k.replace('_' + B, '_' + C)]
            for lo, hi in ((64, 72), (64, 96)):
                kb, kc, nw, ns = klwin(None, (p, [r, c]), lo, hi)
                res.append(dict(rid=k, window=f'{lo}-{hi - 1}', kl_channel=kb, kl_control=kc, ratio=(kb / kc) if (kb is not None and kc) else None, steps=nw, first_token_div=ns))
        out[tag] = res
        main = [x for x in res if x['window'] == '64-95']
        out[tag + '_pass'] = len(main) == 4 and all(x['ratio'] is not None and x['ratio'] <= 0.05 for x in main)
    out['P_pass'] = out['parity']['eager_vs_nullhook'] == out['parity']['n'] == 16
    json.dump(out, open(a.out, 'w'), indent=1); print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ answer window reproduction (x4)
def items_all(a):
    P = {x['id']: x for x in json.load(open(f'{a.pdir}/math.json')) + json.load(open(f'{a.pdir}/struct.json'))}
    P.update({x['id']: x for x in json.load(open(f'{a.pdir_d}/struct.json'))}); return P


def x4(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); P = items_all(a)
    y = collections.defaultdict(dict)
    def fo(r): return float(fmt_ok_text(tok.decode(r['gen']), 'struct', P[r['meta']['item']]['required_keys']))
    for r in rows(a.dir, 'x4h_*.jsonl'): y[r['meta']['hid']]['HX' if r['meta']['arm'] == 'HXR0' else 'EE'] = (fo(r), float(r['stopped']))
    for r in rows(a.dir, 'x4b_*.jsonl'): y[r['meta']['hid']]['B2T'] = (fo(r), float(r['stopped']))
    if a.phase:
        for r in rows(a.phase, 'x2a_*.jsonl'):
            m = r['meta']
            if m['task'] == 'struct' and m['arm'] in ('QQ', 'EE'): y[m['hid']]['HX' if m['arm'] == 'QQ' else 'EE'] = (fo(r), float(r['stopped']))
    out = {}
    for sub in ('all', 'd', 'c'):
        H = [h for h in y if (sub == 'all' or h.startswith(sub)) and all(k in y[h] for k in ('HX', 'B2T', 'EE'))]
        f = lambda k, i=0: np.array([y[h][k][i] for h in H])
        out[sub] = dict(n=len(H), fmt={k: boot(f(k)) for k in ('HX', 'B2T', 'EE')}, stop={k: boot(f(k, 1)) for k in ('HX', 'B2T', 'EE')},
                        deficit_HX_minus_B2T=boot(f('HX') - f('B2T')), headroom_EE_minus_HX=boot(f('EE') - f('HX')), EE_minus_B2T=boot(f('EE') - f('B2T')))
    out['B2T_DEFICIT_REPRODUCED'] = bool(excl0(out['all']['deficit_HX_minus_B2T']) and out['all']['deficit_HX_minus_B2T']['m'] > 0)
    json.dump(out, open(a.out, 'w'), indent=1); print(json.dumps(out['all'], indent=1), out['B2T_DEFICIT_REPRODUCED'])


# ------------------------------------------------------------------ Exp 1
def fmt_ok_text(text, task, keys):
    import importlib.util
    spec = importlib.util.spec_from_file_location('mk', os.path.join(os.path.dirname(__file__), 'mkspecs185.py')); mk = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk)
    return mk.fmt_ok(text, dict(kind=task, required_keys=keys))


def exp1(a):
    """v2 (prereg v2). Forced rows: dKL_X = mean over the W_h window writes of KL(EX || R0) - KL(EX || X). Free rows to the 16,384 cap:
    T: y = stopped by the cap (verdict), diagnostic y4k = </think> within 4,096 tokens of t_b; A: y = format retained."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); P = items_all(a)
    by = collections.defaultdict(dict); kl = collections.defaultdict(dict); ast = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows(a.dir, 'x1T_*.jsonl') + rows(a.dir, 'x1S_*.jsonl') + rows(a.dir, 'x1A_*.jsonl'):
        m = r['meta']; h = (m['hid'], m['window']); t_b = m['t_b']; g = r['gen']
        if m['window'] == 'T': y = dict(y=float(r['stopped']), y4k=float(TE_ID in g[t_b:t_b + 4096]))
        else: y = dict(y=float(fmt_ok_text(tok.decode(g), m['task'], P[m['item']].get('required_keys', []))), stop=float(r['stopped']))
        by[h][m['arm']] = y
    # forced rows: per-history jobs x1Tfh_* / packed x1Tfp_* (smokes x1Tf_smoke* excluded), struct stratum S x1Sfp_*, answer window x1Af_*
    for r in rows(a.dir, 'x1Tfh_*.jsonl') + rows(a.dir, 'x1Tfp_*.jsonl') + rows(a.dir, 'x1Sfp_*.jsonl') + rows(a.dir, 'x1Af_*.jsonl'):
        m = r['meta']; h = (m['hid'], m['window']); s0 = max(1, r['stat_from']); t_b = m['t_b']; W = m['W']
        w = [r['st'][i][4] for i in range(len(r['st'])) if t_b <= s0 + i < t_b + W]
        kl[h][m['arm']] = float(np.mean(w)) if w else np.nan
        st = r.get('arm_stats')
        if st and st.get('writes'):
            for k in ('rem', 'target', 'avail', 'e2', 'read_rem', 'read_e'): ast[(m['window'], m['arm'])][k].append(st.get(k, np.nan))
            ast[(m['window'], m['arm'])]['hid'].append(m['hid'])
            ast[(m['window'], m['arm'])]['short'].append(st['shortfall_heads'] / max(st['heads'], 1))
    out = dict(level={}, rescue={}, dkl={}, contrasts={}, energy={}, decision={})
    for win in ('T', 'S', 'A'):
        H = [h for h in by if h[1] == win and 'R0' in by[h]]; armsF = sorted({an for h in H for an in by[h]})
        HK = [h for h in kl if h[1] == win and 'R0' in kl[h]]; armsK = sorted({an for h in HK for an in kl[h]})
        out['level'][win] = {an: boot([by[h][an]['y'] for h in H if an in by[h]]) for an in armsF}
        if win == 'T': out['level']['T_y4k_diagnostic'] = {an: boot([by[h][an]['y4k'] for h in H if an in by[h]]) for an in armsF}
        out['rescue'][win] = {an: boot([by[h][an]['y'] - by[h]['R0']['y'] for h in H if an in by[h]]) for an in armsF if an != 'R0'}
        dk = lambda an, hs: [kl[h]['R0'] - kl[h][an] for h in hs if an in kl[h] and np.isfinite(kl[h][an])]
        out['dkl'][win] = {an: boot(dk(an, HK)) for an in armsK if an not in ('R0', 'EX', 'FLOOR') and not an.startswith('FB')}
        out['dkl'][win]['R0_level'] = boot([kl[h]['R0'] for h in HK])
        # engine floor (coordinator, after G0q): an arm counts only if its dKL exceeds the per-history FLOOR KL (KL(R0 || FLOOR)), CI excl 0
        out.setdefault('vs_floor', {})[win] = {an: boot([kl[h]['R0'] - kl[h][an] - kl[h]['FLOOR'] for h in HK if an in kl[h] and 'FLOOR' in kl[h] and np.isfinite(kl[h][an])])
                                              for an in armsK if an not in ('R0', 'EX', 'FLOOR')}
        out['dkl'][win]['FLOOR_level'] = boot([kl[h]['FLOOR'] for h in HK if 'FLOOR' in kl[h]])
        # (B) in-codec fold arms: effect vs their own control FBZ (same re-encode path): dKL_fold(x) = KL(EX||FBZ) - KL(EX||x)
        fo = [an for an in armsK if an.startswith('FB') and an != 'FBZ']
        out.setdefault('fold', {})[win] = {an: boot([kl[h]['FBZ'] - kl[h][an] for h in HK if 'FBZ' in kl[h] and an in kl[h] and np.isfinite(kl[h][an])]) for an in fo}
        fd = lambda x, y_: boot([kl[h][y_] - kl[h][x] for h in HK if x in kl[h] and y_ in kl[h]])
        out['fold'][win].update({'FBX-FBR': fd('FBX_W', 'FBR_W'), 'FBX-FBXw': fd('FBX_W', 'FBXw_W'), 'FBV-FBR': fd('FBV_W', 'FBR_W'),
                                 'FBZ_vs_R0': boot([kl[h]['FBZ'] - kl[h]['R0'] for h in HK if 'FBZ' in kl[h]])})
        # D arms vs the g0qd codec-path gap at matched effect size (log-log interpolation of pooled (control KL, gap) at eps 0.5 / 2 / 8)
        if a.g0qd:
            P_ = json.load(open(a.g0qd))['pooled']; cx = np.log([P_[f'ctrl_{e}'] for e in ('0.5', '2', '8')]); gy = np.log([P_[f'gap_{e}'] for e in ('0.5', '2', '8')])
            gap_at = lambda v: float(np.exp(np.interp(np.log(max(v, 1e-6)), cx, gy)))
            out.setdefault('vs_codec_gap', {})[win] = {an: dict(dKL=b_['m'], expected_codec_gap=gap_at(abs(b_['m'])) if b_['m'] is not None else None)
                                                         for an, b_ in out['dkl'][win].items() if isinstance(b_, dict) and b_.get('m') is not None and not an.endswith('_level')}
        diff = lambda x, y_: boot([kl[h][y_] - kl[h][x] for h in HK if x in kl[h] and y_ in kl[h]])         # dKL(x) - dKL(y)
        C = {f'{x}-{y_}': diff(x, y_) for x, y_ in (('X_W', 'R_W'), ('X_W', 'Xw_W'), ('X_W', 'O_W'), ('V_W', 'R_W'), ('V_W', 'O_W'), ('X_W', 'V_W'), ('X_W', 'X_1'), ('V_W', 'V_1'))}
        for g in ('G0', 'G1', 'G2', 'G3', 'G4'):
            C[f'X-R_{g}'] = diff(f'X_{g}_W', f'R_{g}_W'); C[f'V-R_{g}'] = diff(f'V_{g}_W', f'R_{g}_W')
        Bb = lambda x, y_: boot([by[h][x]['y'] - by[h][y_]['y'] for h in H if x in by[h] and y_ in by[h]])
        CB = {f'{x}-{y_}': Bb(x, y_) for x, y_ in (('V_end', 'R_end'), ('V_end', 'O_end'), ('V_256', 'R_256'), ('V_end', 'V_256'), ('F_end', 'R0'), ('EX', 'R0'))}
        out['contrasts'][win] = dict(dkl=C, behav=CB)
        out['energy'][win] = {an: dict(rem_over_e2=float(np.sum(v['rem']) / max(np.sum(v['e2']), 1e-30)), rem_over_target=float(np.sum(v['rem']) / max(np.sum(v['target']), 1e-30)),
                                       attainable_over_target=float(np.sum(v['avail']) / max(np.sum(v['target']), 1e-30)), shortfall_head_frac=float(np.mean(v['short'])), n=len(v['rem']),
                                       read_frac=float(np.nansum(v['read_rem']) / np.nansum(v['read_e'])) if np.isfinite(np.nansum(v['read_e'])) and np.nansum(v['read_e']) > 0 else None)
                              for (w_, an), v in ast.items() if w_ == win}
        EN = out['energy'][win]
        def matched(x, y_):     # energy-matching gate (review v2): removed energy / residual energy within 5 % between the compared arms
            if x not in EN or y_ not in EN or not EN[y_]['rem_over_e2']: return False
            return abs(EN[x]['rem_over_e2'] / EN[y_]['rem_over_e2'] - 1) <= 0.05
        fr = [kl[h]['F_W'] / kl[h]['R0'] for h in HK if kl[h].get('R0', 0) > 0 and 'F_W' in kl[h]]
        g1 = float(np.median(fr)) if fr else None; dF = out['dkl'][win].get('F_W', dict(n=0))
        dec = dict(G1_median_KL_ratio_F=g1, G1_pass=g1 is not None and g1 <= 0.25, F_strength=dF, F_adequate=bool(excl0(dF) and dF['m'] > 0))
        pos = lambda b: b is not None and excl0(b) and b['m'] > 0
        xr, xw = C['X_W-R_W'], C['X_W-Xw_W']
        # equivalence (review v2): paired ratio (dKL_X - dKL_R) / dKL_F bootstrapped jointly over histories; margin = half the oracle capture gap
        HP = [h for h in HK if all(x in kl[h] and np.isfinite(kl[h][x]) for x in ('X_W', 'R_W', 'F_W'))]
        num = np.array([kl[h]['R_W'] - kl[h]['X_W'] for h in HP]); den = np.array([kl[h]['R0'] - kl[h]['F_W'] for h in HP])
        rel = None
        if len(HP):
            rng = np.random.default_rng(0); ix = rng.integers(0, len(HP), (NB, len(HP)))
            bs = num[ix].mean(1) / np.where(den[ix].mean(1) == 0, np.nan, den[ix].mean(1))
            rel = dict(m=float(num.mean() / den.mean()) if den.mean() else None, lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)), n=len(HP))
        cX, cR = (EN.get('X_W') or {}).get('read_frac'), (EN.get('R_W') or {}).get('read_frac')
        margin = 0.5 * (cX - cR) if (cX is not None and cR is not None) else None
        dec.update(rel_X_minus_R_over_F=rel, oracle_capture=dict(X=cX, R=cR, Xw=(EN.get('Xw_W') or {}).get('read_frac'), V=(EN.get('V_W') or {}).get('read_frac'),
                                                                   O=(EN.get('O_W') or {}).get('read_frac')), equivalence_margin=margin,
                   energy_matched=dict(X_R=matched('X_W', 'R_W'), X_Xw=matched('X_W', 'Xw_W'), V_R=matched('V_W', 'R_W'), V_O=matched('V_W', 'O_W')))
        if not (dec['G1_pass'] and dec['F_adequate']): mech = 'INADEQUATE (channel gate or F strength failed): nothing read'
        elif not (dec['energy_matched']['X_R'] and dec['energy_matched']['X_Xw']): mech = 'WITHHELD (removed energy not matched within 5 %)'
        elif pos(xr) and pos(xw): mech = 'SUPPORTED (oracle read-visible part carries the damage)'
        elif margin is None or margin < 0.05: mech = 'UNINFORMATIVE (oracle capture gap too small for an equivalence test)'
        elif rel and rel['lo'] is not None and -margin < rel['lo'] and rel['hi'] < margin: mech = 'REJECTED (X - R equivalent to 0 within the margin, at adequate F strength)'
        else: mech = 'UNRESOLVED'
        dec['mechanism_oracle'] = mech
        dX, dV = out['dkl'][win].get('X_W'), out['dkl'][win].get('V_W')
        dec['causal_adequate'] = bool(pos(C['V_W-R_W']) and pos(C['V_W-O_W']) and dX and dV and dX['m'] > 0 and dV['m'] >= 0.5 * dX['m'] and dec['energy_matched']['V_R'] and dec['energy_matched']['V_O'])
        dec['causal_direction_capture'] = (cV / cX) if ((cV := (EN.get('V_W') or {}).get('read_frac')) is not None and cX) else None
        dec['free_arms_go'] = bool(mech.startswith('SUPPORTED') and dec['causal_adequate'])
        dec['V_over_X'] = (dV['m'] / dX['m']) if (dX and dV and dX['m']) else None
        dec['sustained'] = dict(X=C['X_W-X_1'], V=C['V_W-V_1'])
        g2 = pos(out['rescue'][win].get('EX')); dec['G2_EX_rescue'] = out['rescue'][win].get('EX'); dec['G2_pass'] = g2
        if not g2: dec['behaviour'] = 'UNINFORMATIVE (EX rescue CI includes 0)'
        else:
            vr, vo = CB['V_end-R_end'], CB['V_end-O_end']; Fr = out['rescue'][win].get('F_end'); Vr = out['rescue'][win].get('V_end')
            if pos(vr) and pos(vo) and Fr and Vr and Vr['m'] >= 0.5 * Fr['m']: dec['behaviour'] = 'SUPPORTED (causal V removal rescues at the cap)'
            elif not excl0(vr): dec['behaviour'] = 'CAUSAL NULL (V == R at the cap: predictor inadequate unless the oracle mechanism is REJECTED)'
            else: dec['behaviour'] = 'UNRESOLVED'
        out['decision'][win] = dec
    json.dump(out, open(a.out, 'w'), indent=1)
    for win in out['decision']: print(win, json.dumps(out['decision'][win], indent=1))


# ------------------------------------------------------------------ Exp 2
def exp2a(a):
    by = collections.defaultdict(dict); task = {}
    for r in rows(a.dir, 'x2a_*.jsonl'):
        m = r['meta']; by[m['hid']][m['arm']] = 0.0 if r['stopped'] else 1.0; task[m['hid']] = m['task']
    out = {}
    for sub in ('all', 'math', 'struct'):
        H = [h for h in by if len(by[h]) == 4 and (sub == 'all' or task[h] == sub)]
        y = lambda an: np.array([by[h][an] for h in H])
        out[sub] = dict(nostop={an: boot(y(an)) for an in ('QQ', 'JE', 'OE', 'EE')},
                        EE_minus_JE=boot(y('EE') - y('JE')), rescue_JE=boot(y('QQ') - y('JE')), rescue_OE=boot(y('QQ') - y('OE')), rescue_EE=boot(y('QQ') - y('EE')),
                        interaction=boot((y('QQ') - y('JE')) - (y('OE') - y('EE'))),
                        discordant=dict(JE_stops_EE_not=int(((y('JE') == 0) & (y('EE') == 1)).sum()), EE_stops_JE_not=int(((y('EE') == 0) & (y('JE') == 1)).sum())))
    json.dump(out, open(a.out, 'w'), indent=1); print(json.dumps(out['all'], indent=1))


def exp2b(a):
    """v2: 2x2 token x precision replays from the same pre-divergence state (n* = first divergence JE vs EE in Phase A) + signed injections.
    toward(.) = (.) * s, s = nostop(JE_A) - nostop(EE_A) from Phase A (unbiased under a null manipulation)."""
    by = collections.defaultdict(dict); meta = {}
    AR = ('EEtokEE', 'EEtokJE', 'JEtokEE', 'JEtokJE', 'INJP', 'INJM')
    for r in rows(a.dir, 'x2b_*.jsonl'):
        m = r['meta']
        if m['arm'] == 'SRC': continue
        by[m['hid']][m['arm']] = 0.0 if r['stopped'] else 1.0; meta[m['hid']] = m
    out = {}
    for sub in ('disc', 'conc'):
        H = [h for h in by if bool(meta[h]['disc']) == (sub == 'disc') and all(k in by[h] for k in AR)]
        y = lambda an: np.array([by[h][an] for h in H]); s = np.array([float(meta[h]['ee_stop']) - float(meta[h]['je_stop']) for h in H])
        tw = lambda v: boot(v * s)
        out[sub] = dict(n=len(H), nostop={an: boot(y(an)) for an in AR},
                        total_toward=tw(y('JEtokJE') - y('EEtokEE')),
                        token_toward=dict(at_EE=tw(y('EEtokJE') - y('EEtokEE')), at_JE=tw(y('JEtokJE') - y('JEtokEE')), mean=tw(0.5 * (y('EEtokJE') - y('EEtokEE') + y('JEtokJE') - y('JEtokEE')))),
                        precision_toward=dict(at_EEtok=tw(y('JEtokEE') - y('EEtokEE')), at_JEtok=tw(y('JEtokJE') - y('EEtokJE')), mean=tw(0.5 * (y('JEtokEE') - y('EEtokEE') + y('JEtokJE') - y('EEtokJE')))),
                        interaction=boot((y('JEtokJE') - y('JEtokEE')) - (y('EEtokJE') - y('EEtokEE'))),
                        INJP_toward=tw(y('INJP') - y('EEtokEE')), INJM_toward=tw(y('INJM') - y('EEtokEE')), INJP_minus_INJM=boot(y('INJP') - y('INJM')))
    D = out.get('disc')
    if D and D['n']:
        pos = lambda b: excl0(b) and b['m'] > 0
        if not pos(D['total_toward']): r = 'NOT REPRODUCED (JEtokJE - EEtokEE toward not > 0): nothing read'
        else:
            tk, pr = pos(D['token_toward']['mean']), pos(D['precision_toward']['mean'])
            r = 'TOKEN + STATE' if tk and pr else 'PATH CHANGE (token)' if tk and not excl0(D['precision_toward']['mean']) else \
                'STATE (precision at fixed token)' if pr and not excl0(D['token_toward']['mean']) else 'UNRESOLVED'
            if pr and pos(D['INJP_toward']) and pos(D['INJP_minus_INJM']): r += '; signed outside-J contribution'
        out['reading'] = r; print('reading:', r)
    json.dump(out, open(a.out, 'w'), indent=1); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('files', nargs='*'); p.add_argument('--out', required=True); p.add_argument('--plan')
    p.add_argument('--pdir', default='/SSD/actquant_rloop/E-0185/prompts_c'); p.add_argument('--pdir_d', default='/SSD/actquant_rloop/E-0185/prompts_d')
    p.add_argument('--phase', default=None); p.add_argument('--g0qd', default=None)
    a = p.parse_args(); a.dir = a.files[0] if a.files else None
    dict(exp0=exp0, gates=gates, x4=x4, exp1=exp1, exp2a=exp2a, exp2b=exp2b)[a.cmd](a)
