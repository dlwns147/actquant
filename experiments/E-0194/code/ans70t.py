"""ans70t.py DIR [PLAN BITS LAYERS]...: tables of replay70t.py. ratio = |G| of e = 1 / rms |G| of random signs (same injected errors): above 1 the codec's errors add up, 1 as independent ones, below 1 they cancel.
Per head: geometric mean over histories; then the median over heads. CI: bootstrap over histories (heads fixed). read = the same for the error in the head's output q (H G), later three quarters of the record"""
import sys, glob, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/' + sys.argv[1] + '/'; rg = np.random.default_rng(0); T = sys.argv[2:] or ['F1', '23', '8-15']
for P, B, L in zip(*[iter(T)] * 3):
    fs = sorted(glob.glob(f'{D}*_R0_{P}_{B}_{L}.npz')); Z = [np.load(f) for f in fs]; Z = [z for z in Z if z['g2'].shape[-1] == 6]; print(f'== {P} widths {B} layers {L}: {len(Z)} histories, largest check difference {max(float(z["chk"]) for z in Z):.1e}')
    g = np.stack([z['g2'] for z in Z]).astype(float); s = np.stack([z['s2'] for z in Z]).astype(float)[:, None]; pj = np.stack([z['pj'] for z in Z]).astype(float); rd = np.stack([z['rd2'] for z in Z])[..., 1:].sum(-1).astype(float); o = np.stack([z['o2'] for z in Z])[..., 1:].sum(-1).astype(float); b = Z[0]['bits']; at = Z[0]['at']; x = lambda n: np.stack([z[n] for z in Z]).astype(float); n = len(Z)
    lr = .5 * np.log(g[:, :1] / g[:, 1:]); lread = .5 * np.log(rd[:, :1] / rd[:, 1:]); bs = rg.integers(0, n, (1000, n))
    for w in sorted(set(b)):
        m = b == w; q = lambda A: [float(np.exp(np.median(A[:, m].mean(0))))] + np.percentile([np.exp(np.median(A[i][:, m].mean(0))) for i in bs], (2.5, 97.5)).tolist(); f = lambda v: '%.2f [%.2f, %.2f]' % tuple(v); h = np.exp(lr[:, 0][:, m, -1].mean(0)); e = np.sqrt(g / s)[:, :, m]; al = (pj ** 2 / (g[:, 0] * s[:, 0]))[:, m, -1]; pr = lambda a: np.sqrt((g / s)[:, a][:, m, -1].sum() / (g / s)[:, 1][:, m, -1].sum())
        print(f' {w} bit, {m.sum()} heads | |R|/|M| {np.median(np.sqrt(x("r2") / x("x2"))[:, m]):.4f}  cos(R, M) {np.median(x("cosRM")[:, m].mean(0)):+.3f}  cos(R, R before) {np.median(x("lag1")[:, m].mean(0)):+.3f}')
        for a, nm in enumerate(('e = 1', 'random', 'blocks of 8', 'blocks of 64')): print(f'   {nm:12s} |G|/|S| at {at.tolist()}: {np.median(e[:, a], (0, 1)).round(3).tolist()}')
        print(f'   ratio e = 1 / random at {at.tolist()}: {[round(q(lr[:, 0, :, t])[0], 3) for t in range(6)]}; end {f(q(lr[:, 0, :, -1]))}; pooled energy {pr(0):.2f}; 1 / blocks of 8 {f(q(lr[:, 1, :, -1]))}; 1 / blocks of 64 {f(q(lr[:, 2, :, -1]))}; read {f(q(lread[:, 0]))}')
        print(f'   heads by ratio at the end: under .8 {int((h < .8).sum())}, .8-1.25 {int(((h >= .8) & (h <= 1.25)).sum())}, 1.25-2 {int(((h > 1.25) & (h <= 2)).sum())}, over 2 {int((h > 2).sum())}; 5 50 95 % {np.percentile(h, (5, 50, 95)).round(2).tolist()}; share of |G|^2 along S {np.median(al):.3f}')
    hd = Z[0]['heads']; mem = np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/coef/RES16.npz')['mem'][hd[:, 0], hd[:, 1]]
    for lo, hi in ((0, 5), (5, 40), (40, 1e12)):
        m = (mem >= lo) & (mem < hi)
        if m.any(): q = lambda A: '%.2f [%.2f, %.2f]' % (np.exp(np.median(A[:, m].mean(0))), *np.percentile([np.exp(np.median(A[i][:, m].mean(0))) for i in bs], (2.5, 97.5))); print(f'   memory {lo} to {hi:.0f} writes, {m.sum()} heads (bits {dict(zip(*[v.tolist() for v in np.unique(b[m], return_counts=True)]))}): ratio at the end {q(lr[:, 0, :, -1])}, read {q(lread[:, 0])}, |G|/|S| e = 1 {np.median(np.sqrt(g / s)[:, 0][:, m, -1]):.2f}')
    Y = [z for z in Z if 'rp2' in z]
    if Y: r = np.stack([np.sqrt(z['rp2'][..., 1:].sum(-1) / z['o2'][:, 1:].sum(-1)) for z in Y]); [print(f'   {w} bit, read error / output, {len(Y)} histories: matrix part e = 1 {np.median(r[:, 0, 0][:, b == w]):.3f} random {np.median(r[:, 0, 1][:, b == w]):.3f}; queue part {np.median(r[:, 1, 0][:, b == w]):.3f} / {np.median(r[:, 1, 1][:, b == w]):.3f}') for w in sorted(set(b))]
    H = np.exp(lr[:, 0, :, -1].mean(0)); i = np.argsort(-H)[:12]; print('   largest ratios (layer, head, bits, ratio, |G|/|S|):', [(*hd[k].tolist(), int(b[k]), round(float(H[k]), 2), round(float(np.sqrt(np.median((g / s)[:, 0, k, -1]))), 2)) for k in i])
