"""E-0185 scoring (frozen with results/prereg.md; definitions here are the prereg's). Bootstrap: paired over histories / items, 10,000 resamples,
numpy default_rng(0), 95 % percentile CI.
usage:
  ana185.py exp0 PROBE.npz [PROBE2.npz ...] --plan HX1017.pt --out exp0.json      runtime facts + the rank rule
  ana185.py gates OUTDIR --out gates.json                                         parity (gpar graph / eager / eager+null hook) + G0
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
                for k in ['e2', 'vis2', 'visq2', 'iso'] + [f'resV{r}' for r in RANKS] + [f'resR{r}' for r in RANKS]:
                    S[key][k] += float(np.nansum(np.where(hs, X[:, kx[k], :, h], 0.0)))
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
                                       q_vs_r=s['visq2'] / max(s['vis2'], 1e-30), capV={r: 1 - s[f'resV{r}'] / max(s['vis2'], 1e-30) for r in RANKS},
                                       capR={r: 1 - s[f'resR{r}'] / max(s['vis2'], 1e-30) for r in RANKS}, evfrac={r: s[f'ev{r}'] / max(s['e2w'], 1e-30) for r in RANKS},
                                       rcap={r: s[f'rcap{r}'] / max(s['n'], 1) for r in RANKS}, n=s['n'])
        for grp in (('bits', b), ('layer', j), ('all', 0)):
            for k, v in s.items(): tot[(grp, k)] += v
    def agg(grp):
        g = lambda k: tot[(grp, k)]
        return dict(n=g('n'), align=g('vis2') / max(g('iso'), 1e-30), q_vs_r=g('visq2') / max(g('vis2'), 1e-30), e2=g('e2') / max(g('n'), 1),
                    capV={r: 1 - g(f'resV{r}') / max(g('vis2'), 1e-30) for r in RANKS}, capR={r: 1 - g(f'resR{r}') / max(g('vis2'), 1e-30) for r in RANKS},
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
    # frozen rank rule: smallest r with pooled capV_r >= 0.5 (all quantised heads, energy weighted); none -> 32
    cap = out['all']['capV']; out['rank_rule'] = dict(capV=cap, rank=next((r for r in RANKS if cap[r] >= 0.5), 32))
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(dict(all=out['all'], by_bits=out['by_bits'], rank_rule=out['rank_rule']), indent=1))


# ------------------------------------------------------------------ gates
def gates(a):
    d = a.dir; out = {}
    def load(tag): return {r['rid']: r for r in rows(d, f'{tag}*.jsonl')}
    G, E_, H = load('gpar_g_'), load('gpar_e_'), load('gparh_e_')
    out['parity'] = dict(graph_vs_eager=sum(G[k]['gen'] == E_[k]['gen'] for k in G if k in E_), eager_vs_nullhook=sum(E_[k]['gen'] == H[k]['gen'] for k in E_ if k in H), n=len(G))
    g0 = load('g0_'); res = []
    for k, r in g0.items():
        if not k.endswith('_DIN'): continue
        p = g0[k.replace('_DIN', '_PERT')]; ex = g0[k.replace('_DIN', '_EX')]
        n_same = next((i for i in range(min(len(r['gen']), len(p['gen']))) if r['gen'][i] != p['gen'][i]), min(len(r['gen']), len(p['gen'])))
        # st rows start at stat_from; step index i of st <-> emitted count stat_from + i; KL to PERT is column 4
        s0 = r['stat_from']; win = [i for i in range(len(r['st'])) if 64 <= s0 + i < min(96, n_same)]
        res.append(dict(rid=k, kl_din=float(np.mean([r['st'][i][4] for i in win])) if win else None, kl_ex=float(np.mean([ex['st'][i][4] for i in win])) if win else None, steps=len(win), first_token_div=n_same))
    out['G0'] = res
    out['G0_pass'] = len(res) == 4 and all(x['kl_din'] is not None and x['kl_din'] <= 0.05 * x['kl_ex'] for x in res)
    out['P_pass'] = out['parity']['eager_vs_nullhook'] == out['parity']['n'] == 16
    json.dump(out, open(a.out, 'w'), indent=1); print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ Exp 1
def fmt_ok_text(text, task, keys):
    import importlib.util
    spec = importlib.util.spec_from_file_location('mk', os.path.join(os.path.dirname(__file__), 'mkspecs185.py')); mk = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk)
    return mk.fmt_ok(text, dict(kind=task, required_keys=keys))


def exp1(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
    P = {x['id']: x for x in json.load(open(f'{a.pdir}/math.json')) + json.load(open(f'{a.pdir}/struct.json'))}
    by = collections.defaultdict(dict); kl = collections.defaultdict(dict); task = {}
    for r in rows(a.dir, 'x1T_*.jsonl') + rows(a.dir, 'x1A_*.jsonl'):
        m = r['meta']; h = (m['hid'], m['window']); t_b = m['t_b']; g = r['gen']; task[h] = m['task']
        if m['window'] == 'T': y = float(TE_ID in g[t_b:])                                     # exit within 4096 tokens of the branch
        else: y = float(fmt_ok_text(tok.decode(g), m['task'], P[m['item']].get('required_keys', [])))   # format retained
        by[h][m['arm']] = dict(y=y, stop=float(r['stopped']))
    for r in rows(a.dir, 'x1Tf_*.jsonl') + rows(a.dir, 'x1Af_*.jsonl'):
        m = r['meta']; h = (m['hid'], m['window']); s0 = r['stat_from']; t_b = m['t_b']
        w = [r['st'][i][4] for i in range(len(r['st'])) if t_b <= s0 + i < t_b + 256]
        kl[h][m['arm']] = float(np.mean(w)) if w else np.nan
    arms = sorted({an for h in by for an in by[h]})
    out = dict(level={}, rescue={}, dkl={}, contrasts={}, decision={})
    for win in ('T', 'A'):
        H = [h for h in by if h[1] == win and 'R0' in by[h]]
        out['level'][win] = {an: boot([by[h][an]['y'] for h in H if an in by[h]]) for an in arms}
        out['rescue'][win] = {an: boot([by[h][an]['y'] - by[h]['R0']['y'] for h in H if an in by[h]]) for an in arms if an != 'R0'}
        HK = [h for h in kl if h[1] == win and 'R0' in kl[h]]
        out['dkl'][win] = {an: boot([kl[h]['R0'] - kl[h][an] for h in HK if an in kl[h] and np.isfinite(kl[h][an])]) for an in arms if an not in ('R0', 'EX')}
        out['dkl'][win]['R0_level'] = boot([kl[h]['R0'] for h in HK])
        C = {}
        for scope in ['all'] + [f'G{i}' for i in range(5)]:
            for wn in ('1', '256', 'end'):
                if f'V_{scope}_{wn}' not in arms: continue
                for oth in ('R', 'O'):
                    C[f'V-{oth}_{scope}_{wn}'] = dict(behav=boot([by[h][f'V_{scope}_{wn}']['y'] - by[h][f'{oth}_{scope}_{wn}']['y'] for h in H]),
                                                      dkl=boot([kl[h][f'{oth}_{scope}_{wn}'] - kl[h][f'V_{scope}_{wn}'] for h in HK if f'V_{scope}_{wn}' in kl[h]]))
            if f'V_{scope}_256' in arms:
                C[f'V256-V1_{scope}'] = dict(behav=boot([by[h][f'V_{scope}_256']['y'] - by[h][f'V_{scope}_1']['y'] for h in H]),
                                             dkl=boot([kl[h][f'V_{scope}_1'] - kl[h][f'V_{scope}_256'] for h in HK]))
        out['contrasts'][win] = C
        # frozen decision (prereg): gates G1 (channel: F_all_end forced dKL >= 0.75 of the R0 KL gap to EX, i.e. KL(EX||F_end) <= 0.25 KL(EX||R0)),
        # G2 (positive control: EX rescue CI excl 0 -> behavioural reading informative)
        fr = [kl[h]['F_all_256'] / kl[h]['R0'] for h in HK if kl[h].get('R0', 0) > 0 and 'F_all_256' in kl[h]]
        g1 = float(np.median(fr)) if fr else None
        g2 = excl0(out['rescue'][win].get('EX', dict(n=0)))
        sgn = 1.0      # rescue direction: thinking = more exits (y up), answer = more retained (y up)
        V, R, O, F = (out['rescue'][win].get(f'{k}_all_end') for k in 'VROF')
        vr, vo = C.get('V-R_all_end', {}).get('behav'), C.get('V-O_all_end', {}).get('behav')
        dv, dr, do_, df = (out['dkl'][win].get(f'{k}_all_256') for k in 'VROF')      # forced window = the 256 writes (end arms equal 256 arms there)
        mk = C.get('V-R_all_256', {}).get('dkl'), C.get('V-O_all_256', {}).get('dkl')
        dec = dict(G1_median_KL_ratio_F=g1, G1_pass=g1 is not None and g1 <= 0.25, G2_EX_rescue=out['rescue'][win].get('EX'), G2_pass=g2)
        if dec['G1_pass']:
            mech = 'SUPPORTED' if (mk[0] and excl0(mk[0]) and mk[0]['m'] > 0 and excl0(mk[1]) and mk[1]['m'] > 0 and dv['m'] >= 0.5 * df['m']) else \
                   ('REJECTED' if (mk[0] and not excl0(mk[0]) and abs(mk[0]['m']) < df['m'] / 3) else 'UNRESOLVED')
            dec['mechanism_dKL'] = mech
        if dec['G1_pass'] and g2 and vr is not None:
            beh = 'SUPPORTED' if (excl0(vr) and vr['m'] > 0 and excl0(vo) and vo['m'] > 0 and V['m'] >= 0.5 * F['m']) else \
                  ('REJECTED' if (not excl0(vr) and abs(vr['m']) < abs(F['m']) / 3) else 'UNRESOLVED')
            dec['behaviour'] = beh
        else: dec['behaviour'] = 'UNINFORMATIVE (gate failed)'
        s1 = C.get('V256-V1_all', {})
        dec['sustained_gt_one_write'] = dict(dkl=s1.get('dkl'), behav=s1.get('behav'))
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
    by = collections.defaultdict(dict); meta = {}
    for r in rows(a.dir, 'x2b_*.jsonl'):
        m = r['meta']
        if m['arm'] == 'SRC': continue
        by[m['hid']][m['arm']] = 0.0 if r['stopped'] else 1.0; meta[m['hid']] = m
    out = {}
    for sub in ('disc', 'conc'):
        H = [h for h in by if bool(meta[h]['disc']) == (sub == 'disc') and len(by[h]) == 5]
        # target direction from PHASE A (independent of Phase B noise): s = nostop(JE_A) - nostop(EE_A) = ee_stop - je_stop (0 on concordant items).
        # toward_X = (X - BASE) * s: X and BASE are exchangeable under a null manipulation, so its mean is 0 under the null. (A sign taken from the
        # Phase B JE replay instead would be biased upward: selecting items where JEREP != BASE makes any replay look 'toward JE'; caught on synthetic data.)
        y = lambda an: np.array([by[h][an] for h in H])
        s = np.array([float(meta[h]['ee_stop']) - float(meta[h]['je_stop']) for h in H])
        tgt = y('JEREP') - y('BASE')
        out[sub] = dict(n=len(H), nostop={an: boot(y(an)) for an in ('BASE', 'JEREP', 'SWAP', 'INJP', 'INJM')},
                        JEREP_minus_BASE=boot(tgt), SWAP_minus_BASE=boot(y('SWAP') - y('BASE')), INJP_minus_BASE=boot(y('INJP') - y('BASE')), INJM_minus_BASE=boot(y('INJM') - y('BASE')),
                        INJP_minus_INJM=boot(y('INJP') - y('INJM')),
                        toward_JE={an: boot((y(an) - y('BASE')) * s) for an in ('JEREP', 'SWAP', 'INJP', 'INJM')}, n_target_nonzero=int((tgt != 0).sum()))
    D = out.get('disc')
    if D and D['n']:
        t = D['toward_JE']; ip = D['INJP_minus_INJM']; pos = lambda b: excl0(b) and b['m'] > 0
        if not pos(t['JEREP']): r = 'NOT REPRODUCED (JEREP toward not > 0): nothing read'
        elif pos(t['SWAP']) and t['SWAP']['m'] >= t['JEREP']['m'] / 3 and not excl0(ip): r = 'PATH CHANGE'
        elif pos(t['INJP']) and pos(ip): r = 'SIGNED CONTRIBUTION'
        elif not excl0(t['SWAP']) and not excl0(t['INJP']) and not excl0(t['INJM']): r = 'MULTI-WRITE INTERACTION'
        else: r = 'UNRESOLVED'
        out['reading'] = r; print('reading:', r)
    json.dump(out, open(a.out, 'w'), indent=1); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('files', nargs='*'); p.add_argument('--out', required=True); p.add_argument('--plan')
    p.add_argument('--pdir', default='/SSD/actquant_rloop/E-0185/prompts_c')
    a = p.parse_args(); a.dir = a.files[0] if a.files else None
    dict(exp0=exp0, gates=gates, exp1=exp1, exp2a=exp2a, exp2b=exp2b)[a.cmd](a)
