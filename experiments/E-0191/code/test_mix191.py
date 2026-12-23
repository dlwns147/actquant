"""test_mix191.py: CPU tests of mix191.py. (1) exact law, one plan: h + (1 - h) r == ET.Sampler's law, edges included; (2) draw() inverts that law; (3) two gloo processes on a synthetic model:
identical histories, stops / caps shared, h and r taken from the right source, reproducible; (4) a dead peer and a corrupted history both raise."""
import os, sys, socket, time, numpy as np, torch, torch.multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import mix191 as MX
V, TE, END = 400, 7, 9


def ref_law(lg, K=20, TP=.95):
    """dense law, written independently in the HF order of operations (top-k mask, softmax, ascending cumsum <= 1 - p removed, at least one kept)"""
    out = torch.zeros(lg.shape, dtype=torch.float64)
    for r, x in enumerate(lg.double()):
        i = torch.argsort(x, descending=True, stable=True)[:K]; p = torch.softmax(x[i], 0); tail = torch.flip(torch.cumsum(torch.flip(p, [0]), 0), [0]); k = tail > 1 - TP; k[0] = True; out[r, i[k]] = p[k] / p[k].sum()
    return out


def dense(ids, pv): return torch.zeros(len(ids), V, dtype=torch.float64).scatter_(1, ids, pv)


def logits(n, seed, te=None):
    g = torch.Generator().manual_seed(seed); x = torch.randn(n, V, generator=g) * 3
    if te is not None: x[:, TE] = x.max(-1).values + te
    return x


def test_law():
    lg = torch.cat([logits(300, 0), *[logits(200, 1 + i, t) for i, t in enumerate((-3., -1., 0., 2., 4.))], logits(50, 9, 12.), logits(50, 10, -30.)]); P = ref_law(lg); ids, pv, h, ri, rv, empty = MX.split(lg, TE)
    assert (dense(ids, pv) - P).abs().max() < 1e-6 and (h - P[:, TE]).abs().max() < 1e-6
    r = dense(ri, rv); assert (r[:, TE] == 0).all() and (r.sum(-1) - 1).abs().max() < 1e-12
    mix = r * (1 - h)[:, None]; mix[:, TE] += h; d = (mix - P).abs().max().item(); assert d < 1e-6, d
    assert (h[empty] == 1).all() and empty[-100:-50].all() and (h[-50:] == 0).all() and not empty[-50:].any(); m = lg[empty].clone(); m[:, TE] = -np.inf; assert (r[empty] - ref_law(m)).abs().max() < 1e-6
    print(f'law: {len(lg)} logit rows, max |mix - P| {d:.1e}; h = 0 in {int((h == 0).sum())}, h = 1 in {int(empty.sum())}, between {int(((h > 0) & (h < 1)).sum())}')


def test_draw():
    ids, pv, *_ = MX.split(logits(1, 3, 0.), TE); N = 200000; u = (torch.arange(N, dtype=torch.float64) + .5) / N; t = MX.draw(ids.expand(N, -1), pv.expand(N, -1), u)
    d = (torch.bincount(t, minlength=V) / N - dense(ids, pv)[0]).abs().max().item(); assert d < 2 / N + 1e-9, d; e = MX.draw(ids, pv, torch.tensor([1 - 2. ** -53], dtype=torch.float64)); assert dense(ids, pv)[0, e] > 0; print(f'draw: max bin error {d:.1e} on a grid of {N}')


def et_sampler():
    """the engine's own Sampler (needs the engine env; skipped elsewhere): same kept set and law"""
    try: import engine98t as ET
    except ImportError as x: print('ET.Sampler comparison: skipped,', x); return
    s = ET.Sampler('prod'); assert s.ok and (s.K, s.TP) == (20, .95), (s.ok, s.K, s.TP); lg = torch.cat([logits(400, 5), logits(400, 6, 0.), logits(100, 7, 5.)]); n = len(lg); g = [torch.Generator().manual_seed(i) for i in range(n)]
    it = [dict(gen=x, ent=[], marg=[], lp=[]) for x in g]; ids, pv = MX.warp(lg)
    for _ in range(20):
        u = torch.stack([torch.rand(1, generator=torch.Generator().set_state(x.get_state()), dtype=torch.float64)[0] for x in g]); a = s(lg, [(i, 0) for i in it]); b = MX.draw(ids, pv, u); assert a == b.tolist(), sum(x != y for x, y in zip(a, b.tolist()))
    lp = torch.tensor([i['lp'][-1] for i in it]); assert (dense(ids, pv)[torch.arange(n), b].log() - lp).abs().max() < 1e-5; print(f'ET.Sampler: {20 * n} draws with the same u are the same tokens, log p equal')


def model(rank, gen):
    """synthetic plan: logits depend on the history and the plan; A closes often, B rarely except at every 7th token, where it leaves only </think> (h = 1: fallback for h_A r_B)"""
    g = torch.Generator().manual_seed(hash(tuple(gen)) % 2 ** 31); x = torch.randn(V, generator=g) * 2 + (rank * torch.randn(V, generator=g)); x[TE] = x.max() + (-1. if rank == 0 else 6. if len(gen) % 7 == 3 else -2.5); x[END] = x.max() - (1. if TE in gen else 9.); return x


def rows(cap=60): return [dict(seed=100 + i, n_end=cap - i % 3, h_src=s[0], r_src=s[1]) for i in range(10) for s in ('AB', 'BA', 'AA', 'BB')]


def work(rank, port, q, mode):
    try:
        p = MX.Pair(rank, f'tcp://127.0.0.1:{port}', timeout=20); R = rows(); m = MX.Mixer(R, p, TE, (END,), every=8); n = 0
        while not all(m.ended):
            live = [r for r in range(len(R)) if not m.ended[r]]; m.step(torch.stack([model(rank, g) for g in m.gen]), live); n += 1
            if mode == 'die' and rank == 1 and n == 5: os._exit(3)
            if mode == 'corrupt' and rank == 1 and n == 5: m.hash.update(b'x')
        m.check(); q.put((rank, m.gen, m.arrays(), m.checks)); p.close()
    except Exception as x: q.put((rank, 'ERR ' + type(x).__name__ + ' ' + str(x)[:80])); q.close(); q.join_thread(); os._exit(1)


def pair(mode='ok'):
    k = socket.socket(); k.bind(('127.0.0.1', 0)); port = k.getsockname()[1]; k.close(); c = mp.get_context('spawn'); q = c.Queue(); P = [c.Process(target=work, args=(r, port, q, mode)) for r in (0, 1)]; t = time.time(); [x.start() for x in P]
    o = [q.get(timeout=100) for _ in range(1 if mode == 'die' else 2)]; [x.join(60) for x in P]; return sorted(o, key=lambda z: z[0]), [x.exitcode for x in P], time.time() - t


def test_pair():
    (a, b), rc, t = pair(); assert rc == [0, 0]; (_, G, A, ck), (_, G2, B, _) = a, b; R = rows(); assert G == G2 and (A['flags'] == B['flags']).all() and ck > 1; assert pair()[0][0][1] == G, 'not reproducible'; nf = 0
    for r, (x, g) in enumerate(zip(R, G)):
        U = torch.rand(60, 2, generator=torch.Generator().manual_seed(x['seed']), dtype=torch.float64); closed = False; assert len(g) == x['n_end'] or g[-1] == END; assert END not in g[:-1]
        for n, tk in enumerate(g):                                                                                   # replay the row in one process from the definition
            i = A['off'][r] + n; S = {k: MX.split(model(j, g[:n])[None], TE) for j, k in enumerate('AB')}; f = int(A['flags'][i]); hh = float(S[x['h_src']][2]); ids, pv, _, ri, rv, em = S[x['r_src']]; assert bool(f & MX.F_POST) == closed
            if closed: e = MX.draw(ids, pv, U[n, 1:])
            elif U[n, 0] < hh: e = TE; assert f & MX.F_H
            else: e = MX.draw(ri, rv, U[n, 1:]); assert int(e) != TE and not f & MX.F_H and bool(f & MX.F_FALL) == bool(em); nf += bool(em)
            assert int(e) == tk; closed |= tk == TE
            for k, z in (('A', A), ('B', B)): l = torch.log_softmax(model('AB'.index(k), g[:n]), -1); assert abs(z['h'][i] - float(S[k][2])) < 1e-6 and abs(z['lp_te'][i] - l[TE]) < 1e-5 and abs(z['lp'][i] - l[tk]) < 2e-2 and abs(z['ent'][i] + (l.exp() * l).sum()) < 1e-2
    F = A['flags']; assert nf > 0; print(f'pair: {len(R)} rows, {len(F)} tokens, {int((F & 1 > 0).sum())} h draws, {nf} fallbacks, {ck} history checks, {t:.0f}s')
    o, rc, t = pair('die'); assert o[0][0] == 0 and str(o[0][1]).startswith('ERR') and rc == [1, 3], (o, rc); print(f'dead peer: the other raised after {t:.0f}s,', o[0][1][:60])
    o, rc, t = pair('corrupt'); assert all(str(x[1]).startswith('ERR AssertionError') for x in o) and rc == [1, 1], (o, rc); print('corrupted history: both raised')


if __name__ == '__main__': torch.set_num_threads(2); os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo'); os.environ['PYTHONHASHSEED'] = '0'; test_law(); test_draw(); et_sampler(); test_pair(); print('ALL OK')
