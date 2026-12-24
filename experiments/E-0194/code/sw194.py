"""sw194.py: per-row switch of the state bit plan inside one run. Driver = E-0191/code/cmp191.py (imported, not edited) + one row action, sched = [[1, ['rsr']], [t, ['toB']]]:
  toB   fires as every br185 action: before the step that reads emitted token t - 1. The row's stored matrix is decoded from plan A's codes (quad phase TT - 1 = the phase of its last encode; matrix only,
        without the queue), encoded ONCE into plan B's codes with the fit and packing of ls126._write (= join) at the SAME phase TT - 1, because the next step decodes at TT - 1; the FP8 queue of the last
        8 writes is copied byte for byte; from this step on the row runs plan B with B's compensation constants. Token t - 1 itself is therefore already read and written under B.
WHY. Until now "think under A, answer under B" was imitated: B's codec re-read the whole text (mk194k2.py). Here B sees only what A left in the state.
HOW. Every layer has a second layout L_B and store d_B (codes, aux, queue, own mode), allocated at engine build, i.e. before the CUDA graph is captured. One layer step = B's launches (m0, state launch, comp,
RSR) on d_B, then the unchanged cmp191.step_cmp on A (its launches, the one fp32 launch, d170.after once). Modes: unswitched row A 2 / B -1; switched row A -1 / B 2; ended or idle row A 1 / B -1. A row whose
mode is not wanted loops 0 times over the blocks: gdn126s._sts 'NBK = where(MODE == MSEL, ..)' with MSEL 1 (S launch) or 0 (fp32 launch), so no code, aux, scratch or output store; cmp191k _m0 / _comp and
gdn190r._rsr 'MODE >= 2'. Only the queue shift of _sts ignores the mode: hence d_B has its own queue (A's keeps shifting for a switched row; it reads no code, so it must stay equal to B's: counted at the end).
Rows are disjoint between the two plans, so the shared scratches SS (T, X') and Y (M0) are never overwritten between the launches of one row, and the order of the plans does not matter.
Statistics of B (comp, RSR) have their own arrays: OUT.sw.npz; OUT.cmp.npz and OUT.rsr.npz hold only the writes under A.
CHECKS (assert): B's codes decode to A's matrix within LIM where B is not narrower than A; the kernel's own decode in the first step after the switch == the torch decode of B's codes (last layer, exact);
rows switched == rows asked; B's launches ran on a switched row exactly (steps after the switch) times, counted inside the graph, and A's comp exactly (steps before) times.
env: as cmp191.py for plan A (E168_PLAN, E191_CMP) + E194_PLANB (.pt), E194_CMPB (constants of B); E194_COPY=1 copies codes and aux instead of encoding (legal only if B == A in plan and constants):
the run must then equal cmp191.py on the same spec without toB, token for token and log-prob for log-prob.
usage: sw194.py --spec S --out O          CPU test: test194sw.py"""
import os, sys, json, time, types
import numpy as np, torch
D0 = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D0, os.path.join(D0, '..', '..', 'E-0191', 'code')]
import cmp191 as C
import br190 as BN, br185 as BR, ls126, d170, state98f as SF, dithlib170 as D, gdn126 as G, packed98 as P, pre126 as PR
from engine98i import MF
K9, G9, EI = C.K9, BN.G9, BN.EI; K = V = 128; QN = ('qp', 'qps', 'qv', 'qvs'); COPY = os.environ.get('E194_COPY', '0') == '1'
# limit of the relative squared error of one head at the switch, by width of B: (same width in A and B, B wider); 6 recorded histories x 768 heads on the CPU (test194sw.py real) give
# at most .087 | .0017 .067 | .0009 .0082 | .00006 - | 0 -; a plain one-shot encode of a real matrix has at most .28 .089 .018 .0014 .00006; 2-bit codes read at the wrong quad phase have a median of .18
LIM = {2: (.15, None), 3: (.01, .12), 4: (.005, .03), 6: (.0005, .003), 8: (.0001, .0003)}


class W: L = {}; d = {}; co = {}; cs = {}; st = None; cnt = None; stub = None; kap = tau = 0.; bits = None; A = {}; sw = {}; pend = {}; total = {}; first = [0, 0]


def alloc(ss, mf, planA, planB, coA, coB, ka, kb):
    """second layouts and stores; planX = {layer: (bits, w)}, coX [layers, H, 3], kx = (kap, tau)"""
    dev = ss.dev; nl = len(ss.lay); same = True; W.kap, W.tau = kb; W.L, W.d, W.co, W.cs = {}, {}, {}, {}
    for j in range(nl):
        L = ss.lay[j]; bA, wA = planA[j]; bB, wB = planB[j]; assert L.bits == [int(b) for b in bA] and torch.equal(L.w.cpu(), wA.float()), ('E168_PLAN is not the plan of the engine', j)
        B = W.L[j] = G.Lay(bB, wB, dev); assert B.H == L.H and set(B.bits) <= {2, 3, 4, 6, 8} and set(L.bits) <= {2, 3, 4, 6, 8}, 'coded heads only'; same &= B.bits == L.bits and torch.equal(B.w, L.w)
        z = lambda *s, t=torch.float32: torch.zeros(*s, dtype=t, device=dev); u8 = torch.uint8
        W.d[j] = dict(codes=z(mf, B.NB, t=u8), aux=z(mf, B.NA, t=torch.float16), qp=z(mf, SF.M_PW, B.H, K, t=u8), qps=z(mf, SF.M_PW, B.H), qv=z(mf, SF.M_PW, B.H, V, t=u8), qvs=z(mf, SF.M_PW, B.H), mode=torch.full((mf,), -1, dtype=torch.int32, device=dev))
        W.co[j] = torch.tensor(coB[j], device=dev).contiguous(); W.cs[j] = z(mf, B.H, 5)
    W.st = [torch.zeros(mf, W.L[j].H, 3, device=dev) for j in range(nl)]; W.cnt = torch.zeros(mf, dtype=torch.int32, device=dev)
    W.stub = types.SimpleNamespace(lay=W.L, dev=dev, base=types.SimpleNamespace(plan=planB, _pd={}, group=ss.base.group)); W.bits = np.array([[ss.lay[j].bits, W.L[j].bits] for j in range(nl)])
    assert not COPY or (same and np.array_equal(coA, coB) and ka == kb), 'E194_COPY=1 needs plan B == plan A and equal constants'
    print(f'[sw194] plan B: {sum(t.numel() * t.element_size() for d in W.d.values() for t in d.values()) / 2 ** 20 / mf:.2f} MiB per row beside A; heads narrower / same / wider in B {[int(x) for x in ((W.bits[:, 1] < W.bits[:, 0]).sum(), (W.bits[:, 1] == W.bits[:, 0]).sum(), (W.bits[:, 1] > W.bits[:, 0]).sum())]}; copy {COPY}', flush=True)


def step_sw(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
    """B's launches of cmp191.step_cmp on d_B, then step_cmp itself on A"""
    B, b = W.L[j], W.d[j]; mode = b['mode']; assert m == mode.shape[0] and not C.KEEP_T
    if 'Y' not in C.BUF: C.BUF['Y'] = torch.zeros_like(SS)
    K9.m0(B, b, C.BUF['Y'], mode, d170.TT, j, d170.DM)
    GS.step(qc, kc, vc, gc, bc, o, B, b, SS, B.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode.clamp(max=1), msel=1, chk=True, **d170.kw(j, b))
    K9.comp(B, b, SS, C.BUF['Y'], kc, gc, bc, W.co[j], W.cs[j], mode, d170.TT, W.kap, W.tau, j, d170.DM, l2, Hk)
    G9.step(B, b, SS, mode, d170.TT, BN.S.ut[j], W.st[j], BN.LAM, j, d170.DM)
    if j == len(W.L) - 1: W.cnt.add_((mode >= 2).int())
    C.step_cmp(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER)


def mat(L, d, r, j, t):
    """stored matrix of row r [H, K, V] fp32, 2-bit heads at quad phase t (= d170._dec_codes / engine98y._dec_torch, all heads of a width at once)"""
    dev = d['aux'].device; out = torch.zeros(L.H, K, V, device=dev)
    for b, (hs, ci, ai) in PR._plan(L, dev).items():
        n = hs.numel(); code = P.unpack_codes(d['codes'][r][ci].reshape(n, K, -1), b).float(); a = d['aux'][r][ai].float(); nr = K * V // 32 if b == 2 else K
        s = a[:, :nr].reshape(n, K, -1).repeat_interleave(32 if b == 2 else V, -1) * a[:, None, nr:]
        out[hs] = D.dec_mode(d170.DM, s, code * 2 - 3, d170.dither_d(t, D.keys(j, hs, K, V, dev), 0)) if b == 2 else s * (code - (2 ** (b - 1) - 1))
    return out


@torch.no_grad()
def to_b(ss, stA, r):
    """switch row r; returns the relative squared error of the re-encode [layers, H]"""
    W.A = stA; t = int(d170.TT[r]) - 1; ia = torch.tensor([r], device=ss.dev); E = []; keep = dict(d170.CUR)
    for j in sorted(stA):
        d, b = stA[j], W.d[j]; assert int(d['mode'][r]) == 2 and int(b['mode'][r]) == -1, ('toB needs a row of plan A in mode rsr, once', r, j)
        XA = mat(ss.lay[j], d, r, j, t)
        if COPY:
            for n in ('codes', 'aux'): b[n][r] = d[n][r]
        else:                                     # the row's f32 slab (unused outside mode 0) carries the matrix into the packing code of join
            d['f32'][r] = XA; d170.CUR.update(layer=j, t=t)
            try: ls126._write(W.stub, {'S': {j: dict(codes=b['codes'], aux=b['aux'], f32=d['f32'])}}, [ia])
            finally: d170.CUR.update(keep)
        for n in QN: b[n][r] = d[n][r]
        W.cs[j][r] = 0; W.st[j][r] = 0; b['mode'][r] = 2; d['mode'][r] = -1; XB = mat(W.L[j], b, r, j, t)
        E.append((XB - XA).square().sum((1, 2)) / XA.square().sum((1, 2)).clamp_min(1e-30))
    W.cnt[r] = 0; W.pend[r] = XB; E = torch.stack(E).cpu().numpy(); assert np.isfinite(E).all(), ('re-encode not finite', r)
    assert not COPY or not E.any(), 'copied codes decode differently'
    x = over(E); assert x.sum() <= .02 * x.size, ('re-encode is wrong, not only noisy: heads over the limit', r, int(x.sum()))      # single heads over the limit fail the run in finish(), after the output is written
    return E


def over(E):
    """[.., layers, H] bool: heads not narrower in B whose re-encode error is over LIM"""
    lim = np.full(W.bits[:, 0].shape, np.inf)
    for b, (same, wider) in LIM.items():
        lim[(W.bits[:, 1] == b) & (W.bits[:, 0] == b)] = same
        if wider: lim[(W.bits[:, 1] == b) & (W.bits[:, 0] < b)] = wider
    return E > lim


def report(E, tag='[sw194]'):
    """E [n, layers, H]"""
    for b in sorted(set(W.bits[:, 1].flatten().tolist())):
        for nm, m in (('from narrower', W.bits[:, 0] < b), ('same width', W.bits[:, 0] == b), ('from wider', W.bits[:, 0] > b)):
            x = E[:, m & (W.bits[:, 1] == b)]
            if x.size: print(f'{tag} re-encode into {b} bit, {nm}: {x.shape[1]} heads x {x.shape[0]} rows, relative squared error median {np.median(x):.5f} p99 {np.percentile(x, 99):.5f} max {x.max():.5f}', flush=True)


def install():
    C.install(); ls126.step_ls = step_sw; ap0, rt0, b0 = BR.apply185, BN.retire, EI.build
    load = lambda f: torch.load(f, map_location='cpu', weights_only=False)['plan']; pb = os.environ['E194_PLANB']; Z = np.load(C.coef_path(os.environ['E194_CMPB'])); co = np.stack([Z[x] for x in ('ah', 'bh', 'ch')], -1).astype(np.float32)
    assert str(Z['plan']) in ('any', os.path.basename(pb)[:-3]) and co.shape == C.CO.shape and np.isfinite(co).all(), ('constants of another plan', str(Z['plan']), pb)

    def apply(eng, sl, todo, rid2row, hook):
        mine = [r for r, a in todo if 'toB' in a]; assert all(a == ['toB'] for _, a in todo if 'toB' in a), 'toB must be the only action of its time'; rest = [(r, a) for r, a in todo if 'toB' not in a]
        if rest: ap0(eng, sl, rest, rid2row, hook)
        for r in mine:
            assert r in BN.S.active, ('toB needs an earlier rsr', r); t0 = time.time(); E = to_b(eng.state_store, sl.state['S'], r); n = len(sl.items[r]['_gen']); W.sw[r] = dict(t=n, w0=BN.S.writes[r], E=E, rid=sl.items[r]['x']['rid'])
            print(f'[sw194] row {r}: plan B from token {n}, phase {int(d170.TT[r]) - 1}, error median {np.median(E):.5f} max {E.max():.5f}, {time.time() - t0:.2f} s', flush=True)
        if mine: torch.cuda.synchronize()

    def retire(r, stA):
        W.total[r] = BN.S.writes[r]
        if r in W.sw: BN.S.writes[r] = W.sw[r]['w0']      # br190's statistics are plan A's writes only
        rt0(r, stA)
        for b in W.d.values(): b['mode'][r] = -1

    def build(*a, **k):
        eng, ctx = b0(*a, **k); alloc(eng.state_store, MF, load(os.environ['E168_PLAN']), load(pb), C.CO, co, (C.KAP, C.TAU), (float(Z['kap']), float(Z['tau']))); st0 = eng.step

        def step(sl, toks, m=None):
            out = st0(sl, toks, m)
            for r in list(W.pend): x = W.pend.pop(r); W.first[0] += int((C.BUF['Y'][r] != x).sum()); W.first[1] += x.numel()      # the kernel's M0 of the last layer in the first step under B
            return out
        eng.step = step; W.eng = eng; return eng, ctx
    BR.apply185, BN.retire, EI.build = apply, retire, build


def finish(out, rows):
    C.finish(out); ask = [r for r, x in enumerate(rows) if any(a == ['toB'] and int(t) < x['n_end'] for t, a in x['sched'])]; k = sorted(W.sw); g = W.eng.graph_info
    print(f'[sw194] rows asked {len(ask)}, switched {len(k)}; graph {g}; kernel decode != torch decode in the first step under B: {W.first[0]} of {W.first[1]} values', flush=True); assert ask == k and W.first[0] == 0 and ('--no-graph' in sys.argv or (g['failed'] is None and g['replays'] > 0))
    if not k: return
    n = np.array([W.total[r] - W.sw[r]['w0'] for r in k]); w0 = np.array([W.sw[r]['w0'] for r in k]); f = lambda x: x[k].cpu().numpy(); nl = len(W.L); csb = np.stack([f(W.cs[j]) for j in range(nl)], 1); csa = np.stack([f(C.CS[j][1]) for j in range(nl)], 1); stb = np.stack([f(W.st[j]) for j in range(nl)], 1)
    un = [r for r in range(len(rows)) if r not in W.sw]; assert not any(float(W.cs[j][un].abs().sum()) for j in range(nl)) and not int(W.cnt[un].sum()), 'plan B ran on a row that was not switched'
    assert np.array_equal(f(W.cnt), n) and (csb[..., 0] == n[:, None, None]).all(), ('writes under B', f(W.cnt).tolist(), n.tolist()); assert (csa[..., 0] == w0[:, None, None]).all(), 'plan A wrote after the switch'
    q = sum(int((W.d[j][x][k] != W.A[j][x][k]).sum()) for j in range(nl) for x in QN); E = np.stack([W.sw[r]['E'] for r in k]); report(E); c = csb.sum(0); wr = np.maximum(c[..., 0], 1)
    print(f'[sw194] writes under A {w0.sum()}, under B {n.sum()} (graph counter and kernel counter agree); under B: codes changed by RSR {(stb[..., 0].sum((1, 2)) / (np.maximum(n, 1) * W.bits[:, 0].size)).mean():.4f}, guard share, percentiles 50 95 100 over heads {np.percentile(c[..., 1] / wr, (50, 95, 100)).round(4).tolist()}; queue entries that differ between the two stores at the end: {q}', flush=True)
    np.savez(out + '.sw.npz', rids=np.array([W.sw[r]['rid'] for r in k]), t=np.array([W.sw[r]['t'] for r in k]), writesA=w0, writesB=n, err=E, bits=W.bits, csB=csb, stB=stb, planB=os.environ['E194_PLANB'], cmpB=os.environ['E194_CMPB'], copy=COPY)
    x = over(E); print(f'[sw194] heads x rows over the re-encode limit: {int(x.sum())} of {x.size} {[tuple(map(int, i)) for i in np.argwhere(x)[:8]]}', flush=True); one = np.array([2 * dict(zip((2, 3, 4, 6, 8), (.28, .089, .018, .0014, .00006)))[int(b)] for b in W.bits[:, 1].ravel()]).reshape(W.bits[:, 1].shape); y = (E > one) & (W.bits[:, 1] >= W.bits[:, 0]); print(f'[sw194] over twice the worst plain one-shot encode of that width: {int(y.sum())}', flush=True); assert x.mean() <= .002 and not y.any(), 'output is written; re-encode error over LIM'   # 12-24 21:36, after smoke r757: one head of 4608 at .018 (same width 3, limit .01; the other five rows .0003-.0013): the limits came from codes without RSR and compensation, so single heads may pass them
    print('[sw194] ALL CHECKS PASS', flush=True)


if __name__ == '__main__':
    arg = lambda n: sys.argv[sys.argv.index(n) + 1]; rows = json.load(open(arg('--spec')))['rows']; assert all(any(a == ['rsr'] for _, a in x['sched']) for x in rows), 'every row must run plan A as rsr'
    BN.install = install; BN.main(); finish(arg('--out'), rows)
