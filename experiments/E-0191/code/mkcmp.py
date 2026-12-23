"""mkcmp.py: constants of the pre-distorted write (cmp191.py) from the measured law -> experiments/E-0191/calls/coef/NAME_cmp.npz (ah, bh, ch [24, 32], kap, tau, plan)
  mkcmp.py ZERO                         all zero (plan 'any')
  mkcmp.py PLAN [NAME]                  first pass from out/coef/PLAN_lin.npz; NAME default PLAN_p1
  mkcmp.py PLAN NAME --linear           the same without the dead-zone softening
  mkcmp.py PLAN NAME --iter PREV        second pass: the law measured WITH the constants PREV (brn12_191.py -> calls/law_out/PREV.jsonl.gain.npz) corrects them
First pass (derivation in cmp191.py):  1 + bh = 1 / (1 + b),  1 + ch = 1 / (1 + c),  ah = -a / (1 + b); default with softening (SOFT, read off the CPU replay of record c000T: the measured
gain changed with exponent about 1.4 in 1 + bh and 1.2 in 1 + ch at |b|, |c| near 0.5, near 1 when they are small).
Bounds: |ah| <= AMAX 0.10 (2-bit heads need 0.04-0.06; a larger one would come from a bad fit), gains 1 + bh, 1 + ch in [0.5, 4]; a head whose fit sits on a bound of mklin.py gets no correction."""
import os, sys, numpy as np
GMAX = 4.0; AMAX = 0.10; KAP, TAU = 0.5, 0.05


SOFT = (.8, .4)


def command(a, b, c, soft=(0, 0)):
    """soft > 0: a change rounded on a coarse grid passes with a gain that RISES with its size (dead zone), so 1 / (1 + b) overshoots; exponent 1 / (1 + soft |b|)"""
    gb, gc = np.maximum(1 + b, 1e-9), np.maximum(1 + c, 1e-9); gb, gc = gb ** (1 / (1 + soft[0] * np.abs(b))), gc ** (1 / (1 + soft[1] * np.abs(c))); return np.clip(-a / gb, -AMAX, AMAX), np.clip(1 / gb, .5, GMAX) - 1, np.clip(1 / gc, .5, GMAX) - 1


def second(hist):
    """hist [(constants [n, 3], law [n, 3]), ...], first = (0, deployed law): secant step from the last pass"""
    (h0, l0), (h1, l1) = hist[0], hist[-1]; out = []
    for i in (1, 2):
        x = np.log1p(h1[..., i]); y0, y1 = (np.log(np.maximum(1 + l[..., i], .02)) for l in (l0, l1)); ok = np.abs(x) > .02; e = np.where(ok, np.clip((y1 - y0) / np.where(ok, x, 1), .5, 4), 1); out.append(np.clip(np.exp(x - y1 / e), .5, GMAX) - 1)
    ok = np.abs(h1[..., 0]) > 1e-4; r = np.where(ok, np.clip((l1[..., 0] - l0[..., 0]) / np.where(ok, h1[..., 0], 1), .2, 2), 1); return np.clip(h1[..., 0] - l1[..., 0] / r, -AMAX, AMAX), out[0], out[1]


def fit(gr):
    """= mklin.fit (that file runs its main part on import)"""
    X = gr[..., :3, :3]; y = gr[..., :3, 3]; d = np.sqrt(np.maximum(np.einsum('...ii->...i', X), 1e-300)); R = X / d[..., None] / d[..., None, :]; ok = np.linalg.eigvalsh(np.nan_to_num(R))[..., 0] > 1e-6; co = np.zeros(y.shape); co[ok] = np.linalg.solve(R[ok], (y / d)[ok][..., None])[..., 0] / d[ok]; return co, ok


def main():
    A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/'; X = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'calls'); os.makedirs(X + '/coef', exist_ok=True); arg = sys.argv[1:]; it = arg.pop(arg.index('--iter') + 1) if '--iter' in arg else None; lin = '--linear' in arg; arg = [x for x in arg if x not in ('--iter', '--linear')]
    p = arg[0]; n = arg[1] if len(arg) > 1 else ('ZERO' if p == 'ZERO' else p + '_p1'); f = f'{X}/coef/{n}_cmp.npz'; assert it is None or len(arg) == 2, 'name the new constants'
    if p == 'ZERO': z = np.zeros((24, 32)); np.savez(f, ah=z, bh=z, ch=z, kap=KAP, tau=TAU, plan='any'); print(f); return
    L = np.load(A + f'coef/{p}_lin.npz') if os.path.exists(A) else np.load(f'/SSD/actquant_rloop/E-0191/out/coef/{p}_lin.npz'); law = np.stack([L[x] for x in 'abc'], -1).astype(float)
    # heads whose fit hit a bound of mklin.py (almost no matrix, or dependent regressors), or were set to 0 there: no correction
    bad = ((law <= np.array([-.5, -1, -1])) | (law >= np.array([.02, .5, .5]))).any(-1)
    if it is None: h = np.stack(command(*np.moveaxis(law, -1, 0), soft=(0, 0) if lin else SOFT), -1)
    else:
        q = np.load(f'{X}/coef/{it}_cmp.npz'); assert str(q['plan']) == p; h0 = np.stack([q[x] for x in ('ah', 'bh', 'ch')], -1); m, ok = fit(np.load(f'{X}/law_out/{it}.jsonl.gain.npz')['gram'].astype(float).sum(0)); w = ~bad & ok; print('law with', it, ': sum over heads of |a| |b| |c|, deployed', np.abs(law[w]).sum(0).round(2), '->', np.abs(m[w]).sum(0).round(2), '; signed', law[w].sum(0).round(2), '->', m[w].sum(0).round(2))
        h = np.stack(second([(np.zeros_like(h0), law), (h0, m)]), -1); bad |= ~ok
    h[bad] = 0; np.savez(f, ah=h[..., 0], bh=h[..., 1], ch=h[..., 2], kap=KAP, tau=TAU, plan=p); print(f, 'heads without correction', int(bad.sum()), '; at a bound: ah', int((np.abs(h[..., 0]) >= AMAX).sum()), 'bh', int((h[..., 1] >= GMAX - 1).sum()), 'ch', int((h[..., 2] >= GMAX - 1).sum()), '; percentiles 5 50 95:', *[f'{n_} {np.percentile(h[..., i], (5, 50, 95)).round(4)}' for i, n_ in enumerate(('ah', 'bh', 'ch'))])


if __name__ == '__main__': main()
