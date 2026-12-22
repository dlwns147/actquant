"""Tests of replay190c / score190c (container env187; TEST_DEV=cpu default). usage: test_replay190c.py [syn | real FILE.pt BASISDIR HEADS.json [DIR190 DIR190B]]
syn   C1 rread of every arm == replay190 / replay190b on the synthetic record   C2 raw sums == direct sums over the recorded reads and states; quarters add up; queue part
      C3 planted constant and white errors: persistence, gain, along, coh       C4 scorer on planted files: ratios, differences, head mean, --saved
real  R1 the arms of one recorded history on a few heads == replay190 / replay190b run here on the same device; R2 the same against the saved files (must be equal on cuda, and on cpu for files made on cpu (logs/dev); cpu against GPU files: another codec fit, reported only)"""
import os, sys, json, tempfile
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
exec(open(HERE + '/test_replay190.py').read().split("\nfor n, f in (('a'")[0])      # its helpers only
import replay190b as RB, replay190c as RC, score190c as S3
cod = RB.CodecB(DEV); tol = 0 if DEV.type == 'cpu' else 1e-6; al = slice(None); F64 = torch.float64


def refs(R, hd, B, sel, fo):
    """rread [heads, 4 arms] from the two existing replays, plus their matrix-part check"""
    a, aa = R9.run_chunk(R, hd, cod, DEV, B, sel, (RC.LAM,)); b, ab = RB.run_chunk(R, hd, cod, DEV, (RC.EPS,)); c = [next(n for n, x in enumerate(aa) if x[0] == L and (L == 'HX' or x[1] == fo)) for L in ('HX', 'RSR-W', 'FLIP')]
    return np.concatenate([a['rread'][:, c], b['rread'][:, [ab.index(('BDR', RC.EPS))]]], 1)


def syn():
    T = 20; R = make_rec(T); B, F, _ = bases_of([R, make_rec(T, 'h1_R0', 1)], 6)
    for f in 'AB': B[f]['fit_rids'] = np.array(F[f])
    fo = RC.other_fold(B, 'h0_R0'); check('h0_R0' not in F[fo], f'C1 basis of the other fold ({fo})'); W0 = RC.WINS; RC.Acc.__init__.__defaults__ = ((5, 16),); db = {}; o = RC.run_chunk(R, heads, cod, DEV, B, fo, list(range(8)), dbg=db); RC.Acc.__init__.__defaults__ = (W0,)
    r = refs(R, heads, B, list(range(8)), fo); d = np.abs(o['rread'] / r - 1).max(0); check(d.max() <= tol, f'C1 rread == replay190 (HX, RSR-W, FLIP) / replay190b (BDR), largest relative difference {d}'); check(len({float(x) for x in o['rread'].sum(0)}) == 4, f'C1 the four arms differ: rread / HX {np.round(o["rread"].sum(0) / o["rread"][:, 0].sum(), 3)}')
    do, ex, Sx, E = (torch.stack(db[k]).numpy() for k in ('do', 'o', 'S', 'E')); qt = np.minimum(np.arange(T) // 5, 3); x = np.einsum('tnav,tnv->tna', do, ex); oo = (ex ** 2).sum(-1); bad = {}
    for k, y in dict(dd=(do ** 2).sum(-1), do=x, par=x ** 2 / oo[:, :, None], es=np.einsum('tnakv,tnkv->tna', E, Sx), ee=(E ** 2).sum((-2, -1)), oo=oo, ss=(Sx ** 2).sum((-2, -1))).items():
        z = np.stack([y[qt == j].sum(0) for j in range(4)], -1); bad[k] = float(np.abs(o[k] - z).max() / np.abs(z).max())
    for w in (5, 16):
        n = T // w; y = do[:n * w].reshape(n, w, *do.shape[1:]); z = ex[:n * w].reshape(n, w, *ex.shape[1:]); bad[f'w{w}'] = max(float(np.abs(o[k].T - t.transpose(0, *range(t.ndim - 1, 0, -1))).max() / t.max()) for k, t in ((f'w{w}_n', (y.sum(1) ** 2).sum(-1)), (f'w{w}_d', (y ** 2).sum((1, -1))), (f'o{w}_n', (z.sum(1) ** 2).sum(-1)), (f'o{w}_d', (z ** 2).sum((1, -1)))))
    check(max(bad.values()) < 1e-10, f'C2 quarter and window sums == direct sums, largest relative difference {max(bad.values()):.1e}'); check(np.allclose(o['dd'].sum(-1), o['rread'], rtol=1e-6) and np.allclose(o['do'].sum(-1), o['do_tot'], rtol=1e-10), 'C2 the 4 quarters add up to the total (read error and <do, o>)')
    o6 = RC.run_chunk(dict(R, T=1 * 4), heads, cod, DEV, B, fo, list(range(8)), torch.float64); q0 = (o6['es'][:, :, 0] - o6['qs'][:, :1]) / np.abs(o6['es'][:, :, 0]); check(np.abs(q0).max() < 1e-6, f'C2 at the first read the state error is the queue error alone: es - qs = {np.abs(q0).max():.1e} of es')

    T, nh = 257, 40; g = np.random.default_rng(0); vec = torch.tensor(g.standard_normal((T, nh, V))); cst = torch.tensor(g.standard_normal((nh, V))); wh = torch.tensor(g.standard_normal((T, nh, V))); A = RC.Acc(nh, 4, T, torch.device('cpu')); z = torch.zeros
    for i in range(T): A.add(i, torch.stack([wh[i], cst, 0.1 * vec[i], 0.1 * vec[i] + wh[i]], 1), vec[i], es=z(nh, 4), ee=z(nh, 4), qs=z(nh), ss=torch.ones(nh))
    p = dict(A.out(), T=T); f = lambda s, q=None: (lambda n, m: n.sum(0) / m.sum(0))(*S3.numden(p, s, q)); P = {s: f(s) for s in ('p64', 'p256', 'gain', 'along', 'coh')}; q = np.array([f('p64', j) for j in range(4)]); ow = {W: (lambda n, m: n.sum() / m.sum())(*S3.window(p, 'o', W)) for W in (64, 256)}
    check(all(abs(P[f'p{W}'][1] / W - 1) < 1e-12 and abs(P[f'p{W}'][0] - 1) < 0.1 and abs(ow[W] - 1) < 0.1 for W in (64, 256)) and np.abs(q[:, 1] - 64).max() < 1e-9 and np.abs(q[:, 0] - 1).max() < 0.1, f'C3 persistence: white {P["p64"][0]:.3f} / {P["p256"][0]:.3f} (expected 1), constant {P["p64"][1]:.1f} / {P["p256"][1]:.1f} (64 / 256), also in each quarter {np.round(q[:, 0], 3)}; 256 has no window inside a quarter: {S3.numden(p, "p256", 0)}')
    check(abs(P['gain'][2] - .1) < 1e-12 and abs(P['along'][2] - 1) < 1e-12 and abs(P['coh'][2] - 1) < 1e-12 and abs(P['gain'][3] - .1) < .01 and abs(P['gain'][0]) < .01 and abs(P['along'][0] - 1 / V) < .002 and P['coh'][0] < .001, f'C3 gain of 0.1 o {P["gain"][2]:.3f}, with white added {P["gain"][3]:.3f}, white alone {P["gain"][0]:.4f}; along {P["along"][2]:.3f} / white {P["along"][0]:.4f} (1/128 = {1 / V:.4f}); coh {P["coh"][2]:.3f} / white {P["coh"][0]:.1e}')

    with tempfile.TemporaryDirectory() as td:
        rg = np.random.default_rng(1); w_ = np.array([2, 3, 4, 6, 8] * 6 + [2, 3]); n = len(w_); hd = np.array([(0, h) for h in range(n)]); rid = [f'h{i:02d}_R0' for i in range(12)]; Fo = CW.folds(rid); fr = np.array([1., .65, 1.3, .9]); ga = np.array([-.01, -.02, -.01, .03]); pe = np.array([2., 1., 2., 6.]); [os.makedirs(f'{td}/{x}') for x in 'abc']
        aa = [('HX', '-', 0.), ('DIAG', '-', 0.)] + [(l, f_, x) for f_ in 'AB' for l in (*R9.RSRL, 'FLIP') for x in R9.LAMS]; ab = RB.arms_of()
        for r_ in rid:
            e = rg.lognormal(0, 1.5, (n, 4)); s = rg.lognormal(0, 1, (n, 4)); dd = e[:, None] * fr[:, None]; dv = ga[None, :, None] * s[:, None]; own = 'A' if r_ in Fo['A'] else 'B'; tt = e.sum(-1)
            np.savez(f'{td}/c/{r_}.npz', dd=dd, do=dv, par=.2 * dd, es=dv + .5 * s[:, None], ee=dd, oo=s, qs=.5 * s, ss=s, rread=dd.sum(-1), do_tot=dv.sum(-1), w64_n=dd * pe[:, None], w64_d=dd, o64_n=3 * s, o64_d=s, w256_n=dd.sum(-1, keepdims=True) * pe[:, None], w256_d=dd.sum(-1, keepdims=True), o256_n=3 * s[:, :1], o256_d=s[:, :1],
                     heads=hd, w0=w_, arm_layout=S3.L, arm_par=[0, 32, 32, .2], basis_fold=S3.OTH[own], T=257, rid=r_)
            np.savez(f'{td}/a/{r_}.npz', rread=np.stack([tt * (1. if l in ('HX', 'DIAG') else fr[1 if l == 'RSR-W' else 2] if (f_, x) == (S3.OTH[own], 32.) and l in ('RSR-W', 'FLIP') else 9.) for l, f_, x in aa], 1), heads=hd, arm_layout=[x[0] for x in aa], arm_fold=[x[1] for x in aa], arm_lam=[x[2] for x in aa], fit_A=Fo['A'], fit_B=Fo['B'], rid=r_)
            np.savez(f'{td}/b/{r_}.npz', rread=np.stack([tt * (fr[3] if x == ('BDR', .2) else 9.) for x in ab], 1), heads=hd, arm_layout=[x[0] for x in ab], arm_eps=[x[1] for x in ab], rid=r_)
        D = S3.load([f'{td}/c/{r_}.npz' for r_ in rid]); sv = S3.saved(D, td + '/a', td + '/b'); r_ = S3.score(D); S3.show(r_); bad = 0.0
        for s, want in (('read', fr), ('gain', ga - ga[0]), ('state', ga - ga[0]), ('along', np.ones(4)), ('p64', pe / 2), ('p256', pe / 2)):
            for t in r_['stat'][s].values():
                for o_ in (t or {}).values(): bad = max(bad, *(abs(o_[a][k] - want[i]) for i, a in enumerate(S3.L) if i for k in ('m', 'lo', 'hi')))
        lv = r_['stat']['gain']['all']['total']['HX']['m'], r_['stat']['state']['all']['heads']['HX']['m'], r_['stat']['p64']['all']['heads']['exact o']['m']; check(bad < 1e-9 and np.allclose(lv, (-.01, -.01, 3)) and r_['stat']['p256']['q1'] is None, f'C4 planted ratios and differences returned in every group and quarter (largest error {bad:.1e}); levels {np.round(lv, 4)}'); check(max(map(max, sv.values())) < 1e-12, f'C4 comparison with saved files picks the right arm, fold and lam {sv}')
        y = dict(np.load(f'{td}/c/{rid[0]}.npz')); y['rread'] = y['rread'] * 1.01; np.savez(f'{td}/c/{rid[0]}.npz', **y)
        try: S3.load([f'{td}/c/{x}.npz' for x in rid]); ref = False
        except AssertionError: ref = True
        check(ref, 'C4 refuses files whose quarters do not add up')
        x1, x2 = rg.lognormal(0, 1, (2, 12)); from score187d0 import ci; c = ci(x1, x2); cnt = np.concatenate([np.ones((1, 12)), np.stack([np.bincount(x, minlength=12) for x in S3.draws(12)])]).astype(float); m_ = S3.dist(S3.ratios(x1[:, None, None], x2[:, None, None], cnt, np.ones(1, bool), False)[:, 0]); check(all(abs(c[k] - m_[k]) < 1e-12 for k in c), 'C4 bootstrap == score187d0.ci')


def real(f, bd, hf, sa=None, sb=None):
    R = torch.load(f, map_location='cpu', weights_only=False); hd = CW.head_list(R, hf); B = R9.load_bases(bd); pos = {tuple(x): n for n, x in enumerate(B['A']['heads'].tolist())}; sel = [pos[h] for h in hd]; rid = str(R['rid']); fo = RC.other_fold(B, rid); o = RC.run_chunk(R, hd, cod, DEV, B, fo, sel)
    r = refs(R, hd, {fo: B[fo]}, sel, fo); d = np.abs(o['rread'] / r - 1).max(0); check(d.max() <= tol, f'R1 {rid}, {len(hd)} heads, {R["T"]} reads: rread == replay190 / replay190b, largest relative difference per arm {d}; rread / HX {np.round(o["rread"].sum(0) / o["rread"][:, 0].sum(), 3)}')
    check(np.allclose(o['dd'].sum(-1), o['rread'], rtol=1e-6), 'R1 quarters add up')
    if sa:
        z = dict(o, rid=rid, heads=np.array(hd), arm_par=[x[1] for x in RC.ARMS], basis_fold=fo); s = S3.saved([z], sa, sb); print('R2 against the saved files (per head, summed over heads):', s); (check(max(x[0] for x in s.values()) <= tol, 'R2 equal to the saved files') if DEV.type == 'cuda' or 'dev' in sa else None)


syn() if not ARG or ARG[0] == 'syn' else real(*ARG[1:])
print('ALL PASS' if not fails else f'{len(fails)} FAILED: {fails}'); sys.exit(1 if fails else 0)
