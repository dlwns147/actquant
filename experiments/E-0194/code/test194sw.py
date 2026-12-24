"""test194sw.py: CPU tests of sw194.py; the kernel SOURCES run program by program on the CPU (trishim190), including the reference fit that join uses (fitref168 -> ref163). Env: plan A F1 / F1u, plan B A2 / A2.
  real REC.pt ..   recorded real state matrices (E-0187/out/rec) -> A's codes -> sw194.to_b -> B's codes, at an even and an odd count: torch decode == the oracles (d170._dec_codes, engine98y._dec_torch), kernel
                   decode (_m0) == torch decode, relative squared error by width; control: the same codes decoded at the wrong phase
  loop             one toy layer of 8 heads (width pairs 2>2 2>3 3>2 3>3 4>3 6>6 8>4 2>8), 4 rows (stays on A | switches | stays | idle mode 1), closed loop of sw194.step_sw:
                   copy: outputs and stored bytes of every row and step == the unchanged cmp191.step_cmp without a switch;  real: the switched row == a plain plan-B run (step_cmp) started from the re-encoded
                   store, the others == the run without a switch; frozen bytes: A's codes / aux of the switched row and B's of the others are never written"""
import os, sys, types
import numpy as np, torch
a = sys.argv[1:]; sys.argv = sys.argv[:1]
import sw194 as S, trishim190 as TR, test190s1 as TS, statecodecs, fitref168, engine98y
from sw194 import C, BN, D, G, K, V, QN, W, d170, ls126, mat
torch.set_grad_enabled(False); CPU = torch.device('cpu'); KEEP = []       # KEEP: layouts are cached by id()
_f = TR.fake
def fake():
    m = _f(); tl = m['triton.language']; T = TR.T; tl.exp2 = TR.f1(torch.exp2); tl.sqrt_rn = TR.f1(torch.sqrt); tl.broadcast_to = lambda x, s: T(x.t.expand(s), x.d); tl.extra.cuda = types.SimpleNamespace(libdevice=tl.extra.libdevice)
    m['triton'].next_power_of_2 = lambda n: 1 << (n - 1).bit_length(); return m
TR.fake = fake
md = TR.load_mods(('gdn98k', 'gdn98x', 'gdn126s', 'gdn190r', 'cmp191k')); fitref168._RF = TR.load_mods(('statequant.kernels._stepquant_triton', 'ref163')).ref163
GS = md.gdn126s; S.K9 = C.K9 = md.cmp191k; S.G9 = BN.G9 = md.gdn190r
load = lambda f: torch.load(f, map_location='cpu', weights_only=False)['plan']; PA, PB = load(os.environ['E168_PLAN']), load(os.environ['E194_PLANB'])


def store(L, m): z = lambda *s, t=torch.float32: torch.zeros(*s, dtype=t); return dict(codes=z(m, L.NB, t=torch.uint8), aux=z(m, L.NA, t=torch.float16), qp=z(m, 8, L.H, K, t=torch.uint8), qps=z(m, 8, L.H), qv=z(m, 8, L.H, V, t=torch.uint8), qvs=z(m, 8, L.H), f32=z(m, L.H, K, V), mode=torch.full((m,), 2, dtype=torch.int32))
def engine(plan): lay = {j: G.Lay(*plan[j], CPU) for j in plan}; KEEP.append(lay); return types.SimpleNamespace(lay=lay, dev=CPU, base=types.SimpleNamespace(plan=plan, _pd={}, group=32))
def setup(ss, m, pa, pb, ca, cb): S.alloc(ss, m, pa, pb, ca, cb, (C.KAP, C.TAU), (C.KAP, C.TAU)); KEEP.append(W.L)


def real(recs):
    E = []; F = []; one = {}; bad = 0; kb = 0
    for i, f in enumerate(recs):
        R = torch.load(f, map_location='cpu', weights_only=False, mmap=True); deq = lambda c, s: c.view(torch.float8_e4m3fn).float() * s[..., None]; ss = engine(PA); TT = 1234 + i; d170.TT = torch.tensor([TT], dtype=torch.int32); st = {j: store(ss.lay[j], 1) for j in PA}
        for j, d in st.items():
            I = R['init'][j]; d['f32'][0] = I['O0'].float() + torch.einsum('mhk,mhv->hkv', deq(I['qp'], I['qps']), deq(I['qv'], I['qvs'])); X = d['f32'][0].clone(); d170.CUR.update(layer=j, t=TT - 1); ls126._write(ss, {'S': {j: d}}, [torch.tensor([0])]); Y = mat(ss.lay[j], d, 0, j, TT - 1)
            for h, b in enumerate(ss.lay[j].bits): one.setdefault(b, []).append(float((Y[h] - X[h]).square().sum() / X[h].square().sum()))
        setup(ss, 1, PA, PB, C.CO, C.CO); E.append(S.to_b(ss, st, 0))
        for j in st:
            for L, d in ((ss.lay[j], st[j]), (W.L[j], W.d[j])):
                x = mat(L, d, 0, j, TT - 1); o = engine98y._dec_torch(L, d, torch.tensor([0])); bad += sum(int((x[h] != (d170._dec_codes(L, d, [0], h, [TT - 1], [0], j)[0][0] if b == 2 else o[h][0])).sum()) for h, b in enumerate(L.bits))
            XA = mat(ss.lay[j], st[j], 0, j, TT - 1); F.append(((mat(W.L[j], W.d[j], 0, j, TT) - XA).square().sum((1, 2)) / XA.square().sum((1, 2)))[np.array(W.L[j].bits) == 2])
            if j % 8 == 0: Y = torch.zeros(1, 32, K, V); S.K9.m0(W.L[j], W.d[j], Y, W.d[j]['mode'], d170.TT, j, 1); kb += int((Y[0] != mat(W.L[j], W.d[j], 0, j, TT - 1)).sum())
        print(f'[real] {os.path.basename(f)} at count {TT} done', flush=True)
    print('[real] one-shot encode of the real matrix into A, median / max by width', {b: (round(float(np.median(x)), 5), round(max(x), 5)) for b, x in sorted(one.items())}); S.report(np.stack(E), '[real]')
    print(f'[real] 2-bit heads of B decoded at the wrong phase: median {float(torch.cat(F).median()):.5f}; mat != oracle decode: {bad} values; kernel _m0 != torch decode: {kb} values'); assert bad == 0 and kb == 0


def loop():
    import json
    m, Hk, Hb = 4, 4, 8; bA, bB = torch.tensor([2, 2, 3, 3, 4, 6, 8, 2]), torch.tensor([2, 3, 2, 3, 3, 6, 4, 8]); g = torch.Generator().manual_seed(0); wA, wB = torch.rand(Hb, K, generator=g) + .5, torch.rand(Hb, K, generator=g) + .5; raw = lambda t: t.contiguous().reshape(-1).view(torch.uint8)
    cA, cB = ((torch.rand(1, Hb, 3, generator=g) * torch.tensor([.004, .5, .5])).numpy().astype(np.float32) for _ in range(2)); UT = TS.tables(None, 1, Hb) if hasattr(TS, 'tables') else 1 / 0; per = GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))['auto_max']); d170.NLAY[0] = 1
    KEYS = ('codes', 'aux') + QN
    def run(pa, pb, ca, cb, copy, sw, n0=3, n1=3, sd=None, t0=37, first=0):
        """n0 steps, switch row 1 (if sw), n1 steps; returns outputs, stores per step; sd = start store"""
        S.COPY = copy; ss = engine({0: pa}); d = store(ss.lay[0], m); src = sd or TS.make_layer(pa[0].tolist(), m, CPU, 5)[1]; d.update({n: src[n].clone() for n in KEYS}); d['mode'] = torch.tensor([2, 2, 2, 1], dtype=torch.int32); C.CO = ca; C.CS.clear(); C.BUF.clear(); BN.S.ut = [UT[:, 0].contiguous()]; BN.S.st = torch.zeros(1, m, Hb, 3); ls126._C.clear(); KEEP.append(d)
        d170.TT = d170.SB = torch.arange(m, dtype=torch.int32) * 7 + t0; X = torch.zeros(m, Hb, K, V); fn = C.step_cmp
        if pb is not None: setup(ss, m, {0: pa}, {0: pb}, ca, cb); fn = S.step_sw
        O, D_, B_ = [], [], []
        for s in range(first, n0 + n1):
            if sw and s == n0: S.to_b(ss, {0: d}, 1)
            inp = TS.inputs(m, Hb, Hk, CPU, 100 + s); o = torch.zeros(m * Hb, V, dtype=torch.bfloat16); fn(GS, None, 0, *inp, o, ss.lay[0], d, X, True, m, Hb, Hk, K, V, 8, 4, {}, per); O.append(o.view(m, -1)); D_.append({n: d[n].clone() for n in KEYS}); B_.append({n: W.d[0][n].clone() for n in KEYS} if pb is not None else None)
        return O, D_, B_, C.CS[0][1].clone()
    ne = lambda x, y, r: sum(int((raw(x[n][r]) != raw(y[n][r])).sum()) for n in KEYS); pa, pb = (bA, wA), (bB, wB); O0, D0, _, cs0 = run(pa, None, cA, None, False, False)
    O1, D1, B1, cs1 = run(pa, pa, cA, cA, True, True); o = sum(int((x[:3] != y[:3]).sum()) for x, y in zip(O0, O1)); q = sum(ne(D0[s], D1[s], r) for s in range(6) for r in (0, 2, 3)) + sum(ne(D0[s], (D1 if s < 3 else B1)[s], 1) for s in range(6)); idle = sum(int((x[3] != y[3]).sum()) for x, y in zip(O0, O1))
    print(f'[loop] copy: against step_cmp without a switch, 6 steps, switch before step 3: {o} output values, {idle} of the idle row, {q} stored bytes differ; writes counted for the switched row: A {cs1[1, 0, 0]:.0f}, B {W.cs[0][1, 0, 0]:.0f}, graph counter {W.cnt.tolist()}', flush=True); assert o == q == idle == 0 and W.cnt.tolist() == [0, 3, 0, 0] and float(cs1[1, 0, 0]) == 3 == float(W.cs[0][1, 0, 0])
    O2, D2, B2, cs2 = run(pa, pb, cA, cB, False, True); o = sum(int((x[r] != y[r]).sum()) for x, y in zip(O0, O2) for r in (0, 2, 3)); q = sum(ne(D0[s], D2[s], r) for s in range(6) for r in (0, 2, 3)); fz = sum(int((D2[s][n][1] != D2[2][n][1]).sum()) for s in range(3, 6) for n in ('codes', 'aux')) + sum(int(B2[s][n][[0, 2, 3]].count_nonzero()) for s in range(6) for n in ('codes', 'aux'))
    qq = sum(int((D2[s][n][1] != B2[s][n][1]).sum()) for s in range(3, 6) for n in QN); csB = W.cs[0][1].clone()
    # reference for the switched row: the re-encoded store, run by the unchanged step_cmp as a plan-B row
    S.COPY = False; ss = engine({0: pa}); d = store(ss.lay[0], m); d.update({n: D2[2][n].clone() for n in KEYS}); d170.TT = d170.SB = torch.arange(m, dtype=torch.int32) * 7 + 40; setup(ss, m, {0: pa}, {0: pb}, cA, cB); E = S.to_b(ss, {0: d}, 1); S.report(E[None], '[loop] toy matrices,'); sb = {n: W.d[0][n].clone() for n in KEYS}
    O3, D3, _, cs3 = run(pb, None, cB, None, False, False, sd=sb, t0=40, first=3); o3 = sum(int((O2[3 + i][1] != O3[i][1]).sum()) for i in range(3)); q3 = sum(ne(B2[3 + i], D3[i], 1) for i in range(3))
    print(f'[loop] real B: other rows against the run without a switch: {o} output values, {q} bytes differ; switched row against a plain plan-B run from the re-encoded store: {o3} output values, {q3} bytes differ; bytes written where the mode must skip: {fz}; queue bytes that differ between the two stores: {qq}; comp statistics equal {torch.equal(csB, cs3[1])}'); assert o == q == o3 == q3 == fz == qq == 0 and torch.equal(csB, cs3[1])


def glue():
    import tempfile
    BR, EI, m, out = S.BR, S.EI, S.MF, tempfile.mkdtemp() + '/o'; ss = engine(PA); st = {j: store(ss.lay[j], m) for j in PA}; d170.TT = d170.SB = torch.full((m,), 50, dtype=torch.int32); d170.NLAY[0] = 24
    for j, d in st.items():
        d['mode'][:] = 1; d['f32'][:] = torch.randn(1, 32, K, V, generator=torch.Generator().manual_seed(j)); d170.CUR.update(layer=j, t=49); ls126._write(ss, {'S': {j: d}}, [torch.tensor([0])])
        for n in ('codes', 'aux'): d[n][1:] = d[n][:1]
    def m0(L, d, Y, mode, tt, j, dm):
        if j == 23:
            for r in (mode >= 2).nonzero()[:, 0].tolist(): Y[r] = mat(L, d, r, j, int(tt[r]) - 1)
    def comp(L, d, X, Y, k, g, b, co, cs, mode, *z): cs[mode >= 2, :, 0] += 1
    S.K9 = C.K9 = types.SimpleNamespace(m0=m0, comp=comp); S.G9 = BN.G9 = types.SimpleNamespace(step=lambda *z: None); nop = types.SimpleNamespace(step=lambda *z, **k: None); SS = torch.zeros(m, 32, K, V)
    eng = types.SimpleNamespace(state_store=ss, dev=CPU, graph_info=dict(captured=1, failed=None, replays=1)); inp = [None] * 5
    def fstep(sl, toks, mm=None):
        for j in range(24): ls126.step_ls(nop, None, j, *inp, None, ss.lay[j], st[j], SS, True, m, 32, 16, K, V, 8, 4, {}, {})
    eng.step = fstep; EI.build = lambda *z, **k: (eng, None); rows = [dict(rid=f'r{r}', sched=[[1, ['rsr']]] + ([[t, ['toB']]] if t else []), n_end=e) for r, (t, e) in enumerate([(3, 6), (0, 7), (4, 5), (5, 5)])]; assert m == 4
    def main():
        e, _ = EI.build(); sl = types.SimpleNamespace(state={'S': st}, items=[dict(x=x, _gen=[0]) for x in rows])
        while any(sl.items):
            todo = [(r, ac) for r, it in enumerate(sl.items) if it for t, ac in it['x']['sched'] if t == len(it['_gen'])]
            if todo: BR.apply185(e, sl, todo, None, None)
            e.step(sl, None, m)
            for r, it in enumerate(sl.items):
                if it: it['_gen'].append(0); sl.items[r] = it if len(it['_gen']) < it['x']['n_end'] else None
    spec = out + '.json'; import json; json.dump(dict(rows=rows), open(spec, 'w')); sys.argv += ['--spec', spec, '--out', out]; torch.cuda.synchronize = lambda *z: None; BR.main = main; BN.install = S.install; BN.main(); S.finish(out, rows)
    z = np.load(out + '.sw.npz'); print('[glue] switched', z['rids'].tolist(), 'at', z['t'].tolist(), 'writes A', z['writesA'].tolist(), 'B', z['writesB'].tolist(), 'err', z['err'].shape); assert z['rids'].tolist() == ['r0', 'r2'] and z['writesA'].tolist() == [2, 3] and z['writesB'].tolist() == [3, 1] and np.load(out + '.rsr.npz')['writes'].tolist() == [2, 6, 3, 4]


if a[0] == 'real': real(a[1:])
elif a[0] == 'glue': glue()
else: S.LIM = {}; loop()      # LIM belongs to the real matrices and plans; the toy has random codes and unrelated weights w in A and B, its errors are only printed
print(f'[test194sw] {a[0]} PASS', flush=True)
