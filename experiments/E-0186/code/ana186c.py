"""E-0186 addendum C scorer (frozen with results/prereg.md, top). Accumulated vs independent-write read error on the frozen R0 trajectory.
usage: ana186c.py --rtn RES.jsonl [..] --hx RES.jsonl [..] --out score.json      (run186 arms --frac_match --accum outputs)
Per codec, bootstrap paired over histories (10,000, default_rng(0), 95 % percentile), ratios = ratio of history means (as ana186.boot_ratio):
  coherence   acc_0 / ind_0 (< 1 = successive writes cancel in readout space, > 1 = they add up); same for the residual left by X, V, R
  d_acc[m]    sum_heads acc_m / sum_heads acc_0 - 1; d_ind[m] the same on ind_* (exact); d_sgn[m] on the random-sign control; d_live[m] on the
              live row's own accumulated effective state error
  layer mean  per history the mean over layers of the layer's relative change, then the bootstrap over histories
  median head per history the median over heads of the per-head relative change, then the bootstrap over histories; per layer: point values
  beside the live KL ratios V/F and X/F and the gates of ana186.
Sums over heads weigh a head by the size of its read error, NOT by how strongly the output depends on that head.
Reading (frozen): see reading()."""
import json, argparse
import numpy as np
import ana186 as AN

ARMS = ('X', 'V', 'R'); IIDS = [f'st182e|{i}|mt' for i in (9, 10, 11, 12)]


def rel(a, b):
    r = AN.boot_ratio(a, b); return dict(m=r['m'] - 1, lo=r['lo'] - 1, hi=r['hi'] - 1, n=r['n'], per_hist=[float(x) for x in np.asarray(a) / np.asarray(b) - 1])


def med(a, b):
    """a, b [hist, layer, head]: median over heads with b > 0 of a / b - 1 per history"""
    v = [float(np.median(x[y > 0] / y[y > 0] - 1)) for x, y in zip(a, b)]; return dict(AN.boot(v), per_hist=v)


def lay(a, b):
    """a, b [hist, layer, head]: mean over layers of the layer's relative change (heads summed inside a layer; every layer weighs the same)"""
    v = [float(np.mean(x.sum(-1) / y.sum(-1) - 1)) for x, y in zip(a, b)]; return dict(AN.boot(v), per_hist=v)


def codec_score(rows):
    A = [r['accum'] for r in rows]; k = {n: i for i, n in enumerate(A[0]['keys'])}; ri = {n: i for i, n in enumerate(A[0]['rows'])}; wk = {n: i for i, n in enumerate(A[0]['wkeys'])}
    O = np.array([a['out'] for a in A]); L = np.array([a['live'] for a in A]); Wr = np.array([a['write'] for a in A]); rep = np.array([a['rep'] for a in A])
    # O [hist, layer, seg, key, head]; L [hist, layer, seg, row, head]; Wr [hist, layer, wkey, head]; rep [hist, layer, seg, replica, 4]
    old = AN.score(rows)
    def block(segs):
        o = O[:, :, segs].sum(2); l = L[:, :, segs].sum(2); tot = lambda key: o[:, :, k[key]].sum((1, 2)); lt = lambda row: l[:, :, ri[row]].sum((1, 2)); d = {}
        d['coherence'] = {m: AN.boot_ratio(tot(f'acc_{m}'), tot(f'ind_{m}')) for m in ('0',) + ARMS}
        d['coherence']['0']['per_hist'] = [float(x) for x in tot('acc_0') / tot('ind_0')]
        d['coherence_sgn_control'] = AN.boot_ratio(tot('sgn_0'), tot('ind_0'))
        d['coherence_median_head'] = med(o[:, :, k['acc_0']] + o[:, :, k['ind_0']], o[:, :, k['ind_0']])          # (acc + ind) / ind - 1 = acc / ind
        for fam in ('acc', 'ind', 'sgn'):
            d[f'd_{fam}'] = {m: rel(tot(f'{fam}_{m}'), tot(f'{fam}_0')) for m in ARMS}
            if fam != 'sgn': d[f'd_{fam}_layer_mean'] = {m: lay(o[:, :, k[f'{fam}_{m}']], o[:, :, k[f'{fam}_0']]) for m in ARMS}
            if fam != 'sgn': d[f'd_{fam}_median_head'] = {m: med(o[:, :, k[f'{fam}_{m}']], o[:, :, k[f'{fam}_0']]) for m in ARMS}
        d['d_live'] = {m: rel(lt(m), lt('R0')) for m in ARMS + ('Xw', 'Xa')}
        d['heads_V_acc_up'] = float(np.mean(o[:, :, k['acc_V']] > o[:, :, k['acc_0']]))
        return d, o
    full, o = block([0, 1, 2]); out = dict(n=len(rows), iids=[r['iid'] for r in rows], full=full)
    out['segments'] = {}
    for i, name in enumerate(A[0]['segs']):
        if O[:, :, i, k['n']].sum() == 0: continue
        b, _ = block([i]); lo, hi = [(0, 64), (64, 128), (128, 256)][i]
        kl = {a: np.array([np.mean(r['kl'][r['rows'].index(a)][lo:hi]) for r in rows]) for a in ('R0', 'F', 'V', 'X')}
        b['kl_V_F'] = AN.boot_ratio(kl['R0'] - kl['V'], kl['R0'] - kl['F']); b['kl_X_F'] = AN.boot_ratio(kl['R0'] - kl['X'], kl['R0'] - kl['F']); out['segments'][name] = b
    P = o.sum(0).sum(-1)              # [layer, key], histories pooled
    out['per_layer'] = dict(share_acc=(P[:, k['acc_0']] / P[:, k['acc_0']].sum()).tolist(), coherence=(P[:, k['acc_0']] / P[:, k['ind_0']]).tolist(),
                            **{f'd_{f}_{m}': (P[:, k[f'{f}_{m}']] / P[:, k[f'{f}_0']] - 1).tolist() for f in ('acc', 'ind') for m in ARMS})
    h = o[:, :, k['acc_0']].mean(0).ravel(); out['top10_head_share_acc'] = float(np.sort(h)[::-1][:10].sum() / h.sum()); out['top_head'] = dict(layer=int(h.argmax() // o.shape[-1]), head=int(h.argmax() % o.shape[-1]), share_acc=float(h.max() / h.sum()))
    w = Wr.sum((0, 1, 3)); out['removed_over_target'] = {m: float(w[wk[f'rem_{m}']] / w[wk['target']]) for m in ARMS}; out['removed_share'] = {m: float(w[wk[f'rem_{m}']] / w[wk['e2']]) for m in ARMS}
    rp = rep.sum((1, 2)); nr = rp.shape[1]                       # [hist, replica, 0/X/V/R]
    out['sign_control'] = dict(nrep=nr, rel_se_sgn_0=[float(x) for x in rp[..., 0].std(1, ddof=1) / np.sqrt(nr) / rp[..., 0].mean(1)],
                               se_d_sgn_V=[float(x) for x in (rp[..., 2] / rp[..., 0]).std(1, ddof=1) / np.sqrt(nr)])
    a0, l0 = o[:, :, k['acc_0']].sum((1, 2)), L.sum(2)[:, :, ri['R0']].sum((1, 2)); fl = L.sum(2)[:, :, ri['F']].sum((1, 2))
    out['checks'] = dict(live_R0_vs_acc_0=float(np.abs(l0 / a0 - 1).max()), live_F_over_R0=float((fl / l0).max()))
    out['kl'] = dict(V_F=old['rel_V_F'], X_F=old['rel_X_F'], R0=old['level']['R0'], gates=old['gates'], verdict_ana186=old['verdict'])
    out['gates_ok'] = bool(all(old['gates'].values()) and out['checks']['live_R0_vs_acc_0'] < 1e-3 and all(abs(out['removed_over_target'][m] - 1) <= 0.05 for m in ('X', 'R'))
                           and all(r.get('frac_match') for r in rows))
    return out


def reading(S):
    """frozen: rtn / hx scores -> (reading, facts). Up = CI lower > 0, down = CI upper < 0."""
    r, h = S['rtn'], S['hx']; up = lambda x: x['lo'] > 0; dn = lambda x: x['hi'] < 0
    if sorted(r['iids']) != sorted(IIDS) or sorted(h['iids']) != sorted(IIDS): return 'NOT SCORED (needs histories 9-12 under both codecs)', {}
    f = dict(gates=r['gates_ok'] and h['gates_ok'], reversal_reproduces=dn(h['kl']['V_F']) and up(r['kl']['V_F']), reversal_absent=not (h['kl']['V_F']['m'] < 0 < r['kl']['V_F']['m']),
             hx_acc_up=up(h['full']['d_acc']['V']), hx_acc_down=dn(h['full']['d_acc']['V']), hx_ind_down=dn(h['full']['d_ind']['V']),
             rtn_acc_down=dn(r['full']['d_acc']['V']), rtn_ind_down=dn(r['full']['d_ind']['V']),
             hx_coherence_below_1=h['full']['coherence']['0']['hi'] < 1)            # not part of the rule; qualifies the wording (prereg)
    if not f['gates']: return 'UNRESOLVED (gate)', f
    if f['reversal_absent']: return 'CODEC ATTRIBUTION RETIRED', f
    if f['reversal_reproduces'] and f['hx_acc_up'] and f['hx_ind_down'] and f['rtn_acc_down'] and f['rtn_ind_down']: return 'CANCELLATION SUPPORTED', f
    if f['reversal_reproduces'] and f['hx_acc_down'] and f['rtn_acc_down']: return 'CANCELLATION RETIRED', f
    return 'UNRESOLVED', f


def load(fs, codec):
    R = {}
    for f in fs:
        for l in open(f):
            r = json.loads(l); assert r['codec'] == codec and 'accum' in r, (f, r['codec']); R.setdefault(r['iid'], r)
    R = sorted(R.values(), key=lambda r: r['idx']); assert len({(r['model'], r['bits']) for r in R}) == 1; return R


def main():
    p = argparse.ArgumentParser(); p.add_argument('--rtn', nargs='+', required=True); p.add_argument('--hx', nargs='+', required=True); p.add_argument('--out', required=True); a = p.parse_args()
    S = {'rtn': codec_score(load(a.rtn, 'rtn')), 'hx': codec_score(load(a.hx, 'hx'))}; S['reading'], S['facts'] = reading(S)
    json.dump(S, open(a.out, 'w'), indent=1); c = lambda x: f"{x['m']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
    for n in ('rtn', 'hx'):
        s = S[n]; b = s['full']; print(f"== {n} n {s['n']} gates_ok {s['gates_ok']} {s['kl']['gates']} removed/target { {m: round(v, 3) for m, v in s['removed_over_target'].items()} } checks {s['checks']}")
        print('  coherence acc/ind', c(b['coherence']['0']), 'median head', c(b['coherence_median_head']), '| sign control / exact', c(b['coherence_sgn_control']), '| per history', np.round(b['coherence']['0']['per_hist'], 3).tolist())
        for m in ARMS: print(f'  {m}: acc', c(b['d_acc'][m]), 'ind', c(b['d_ind'][m]), 'sgn', c(b['d_sgn'][m]), 'live', c(b['d_live'][m]), '| layer mean acc', c(b['d_acc_layer_mean'][m]), 'ind', c(b['d_ind_layer_mean'][m]), '| median head acc', c(b['d_acc_median_head'][m]), 'ind', c(b['d_ind_median_head'][m]))
        print('  KL V/F', c(s['kl']['V_F']), 'X/F', c(s['kl']['X_F']), '| acc share of top 10 heads', round(s['top10_head_share_acc'], 3), 'top head', s['top_head'], '| heads with V acc up', round(b['heads_V_acc_up'], 3))
        for g, x in s['segments'].items(): print(f"  reads {g}: coherence", c(x['coherence']['0']), 'V acc', c(x['d_acc']['V']), 'V ind', c(x['d_ind']['V']), 'KL V/F', c(x['kl_V_F']))
    print('READING:', S['reading'], S['facts'])


if __name__ == '__main__':
    main()
