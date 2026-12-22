"""E-0190 partner p2: paired decomposition of the accumulated matrix read error, replaces score190.reading() (two separate CIs cannot establish cancellation).
Per history at each arm's cross-fitted lam: d_ind = ind_arm - ind_ref, d_cross = (acc - ind)_arm - (acc - ind)_ref; d_ind + d_cross = d_acc exactly. All over the summed HX acc; bootstrap over histories (score187d0.ci).
Reading per pair (arm, ref): a term counts as reduced if CI hi < 0, raised if CI lo > 0, else open.   usage: cross190.py DIR OUT.json [--n 24]"""
import sys, glob, json, argparse, numpy as np
from score190 import load, key, val, pick, ci
from score187d0 import CLS


def cross(D):
    w0 = D[0]['w0']; oth = dict(A='B', B='A'); hx = lambda d: ('HX', '-', 0.0); tr = lambda L: bool(np.isfinite(D[0]['st']['acc'][0, D[0]['arm'][key(L, 'A', 8.0)]]))
    arm = dict(HX=hx)
    for L in ('RSR-W', 'FLIP'):
        if tr(L): lam = {f: pick(D, L, f) for f in 'AB'}; arm[L] = lambda d, L=L, lam=lam: key(L, oth[d['own']], lam[oth[d['own']]])
    tot = sum(d['st']['rread'][:, d['arm'][hx(d)]] for d in D); no = np.ones(len(w0), bool); no[np.argsort(-tot)[:10]] = False
    M = {**{c: np.isin(w0, ws) for c, ws in CLS.items()}, 'total_without_top10': no}; out = {}
    for a, b in (('RSR-W', 'HX'), ('FLIP', 'HX'), ('RSR-W', 'FLIP')):
        if a not in arm or b not in arm: continue
        for s in ('', '_late'):
            for c, m in M.items():
                if not m.any(): continue
                g = lambda k, x: np.array([val(d, k + s, arm[x](d), m) for d in D]); den = g('acc', 'HX'); di = g('ind', a) - g('ind', b); da = g('acc', a) - g('acc', b)
                o = dict(d_ind=ci(di, den), d_cross=ci(da - di, den), d_acc=ci(da, den)); st = lambda x: 'reduced' if x['hi'] < 0 else 'raised' if x['lo'] > 0 else 'open'
                o['reading'] = f"independent {st(o['d_ind'])}, cross {st(o['d_cross'])}, accumulated {st(o['d_acc'])}"; out[f'{a} - {b}{s} {c}'] = o
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('dir'); p.add_argument('out'); p.add_argument('--n', type=int, default=0); a = p.parse_args(); fs = sorted(x for x in glob.glob(a.dir + '/*.npz') if not x.endswith('.tmp.npz')); assert fs and (not a.n or len(fs) == a.n)
    r = cross(load(fs)); json.dump(r, open(a.out, 'w'), indent=1)
    for k, o in r.items(): print(k.ljust(38), ' '.join(f"{t} {o[t]['m']:+.3f} [{o[t]['lo']:+.3f}, {o[t]['hi']:+.3f}]" for t in ('d_ind', 'd_cross', 'd_acc')), '|', o['reading'])
