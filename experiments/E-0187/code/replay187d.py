"""E-0187 step 6d Stage M0 (step6d.md as AMENDED after review v7): (1) attribution of HX's matrix error to re-rounded old content and to the
increment, on the unaltered HX trajectory; (2) read error of the lazy layouts beside HX. Built on replay187.py: same records, codec, fp8 cast, inputs.

One write, matrix O behind the 8-slot fp8 queue (same operations as replay187's HX, bit for bit):
  om = a (O - beta k (k^T O)) + R_0 V_0^T = a O + delta,   delta = -a beta k (k^T O) + R_0 V_0^T,   O' = Q(om), phase TT0 + i.
The queue (R = fp8(A P) at every write, new slot fp8(beta k), fp8(v)) does not depend on the matrix, so ONE queue serves every layout.

ATTRIBUTION (state x width; accumulators, their inputs and their exact reference in fp64; HX itself in --fp64 / fp32 as replay187):
  e_con = Q(aO) - aO,   e_inc = Q(aO + delta) - Q(aO) - delta   (same phase in both calls), so e_con + e_inc = O' - om.
  C <- A C + e_con,   I <- A I + e_inc,   A = a (I - beta k k^T)
  P <- A P + sum_m (R_m - A P_m) V_m^T + [fp8(beta k) fp8(v)^T - beta k v^T]
  All zero at the boundary. The error of a queue slot stays in P after the slot has rolled into the matrix.
  C + I + P = (O' + queue) - S_exact, S_exact = exact GDN writes from HX's OWN effective boundary state (own width: the recorded one; other widths:
  after the one re-encode at that width). res2 / err2 = squared residual of this identity / squared error, summed over writes.
  Grid 'a': each Q call fits its own grid. Grid 'b': Q(aO) is encoded on the grid fitted by the full write Q(aO + delta).
  READ TIMING (hook187.py lines 3-7, _ref_step o_ref): the engine reads BEFORE the encode of the same step, with the re-rounded queue keys and the
  exact new write. So the parts seen by q_t are A C_{t-1}, A I_{t-1} and A P_{t-1} + sum_m (R_m - A P_m) V_m^T. The bf16 cast of the output is not
  part of the state error and is left out. Per read r: CC, II, PP squared norms; CI, CP, IP = 2<.,.> signed; MM = ||(C+I)^T q||^2; RR = the read
  error computed directly from the states (check: CC + II + PP + CI + CP + IP = RR). '_late' = writes i >= 16.

LAYOUTS (each with HX's queue): HX; HXB (diagnostic: HX started from the boundary encode that LAZY pays); LAZY, LAZYN, HOLDQ.
Lazy storage per head: integer codes at the codec's own legal levels ({-3,-1,1,3} for 2 bit, -qmax..qmax with qmax = 2^(w-1) - 1 otherwise), the
codec's fp16 row factors rf (one per row; one per row x 32 columns for 2 bit) and fp16 column factors c, and ONE new fp32 scalar g.
  decode O = g rf c z.  Level distance h = u g rf c, u = 2 for 2 bit, else 1.  Added bytes: 4 per head.
  write: g <- a g (a O is then exact up to fp32); y = z + delta / (g rf c) in code units, rounded to a legal level:
    LAZY  stochastic, P(up) = the fraction, uniform from the counter hash of dithlib170 'iid' (key(layer, head, i, j), write count, --seed): recomputed
    LAZYN nearest
    HOLDQ all elements re-encoded with the quad dither of the global write count at EVERY width and decoded subtractively, as step6d.md words it.
          At width 2 it differs from HX in the grid only. At widths >= 3 HX is nearest, so there LAZYN - HX is the grid-only contrast.
  saturation: re-encode of that BLOCK only (its row-factor block: 32 elements for 2 bit, 128 otherwise): rf grows just enough to hold the block's
    largest |y| (fp16, rounded up), the block is rounded on the new grid with the layout's own rule. No extra bytes: rf is stored per block already.
    LAZY / HOLDQ: triggered when y leaves the range (decided before the draw; triggering on the drawn code would bias the elements at the ends).
    LAZYN: when the nearest level is not legal.
  decay: g <= 1/2 -> full head re-encode: codec fit, codec rounding (nearest; HOLDQ quad), g = 1. Also when an element with zero scale must change
    (no row factor can represent it; counted as saturation, n_fullsat).
  boundary: the recorded deployed O0 re-encoded once the same way and charged (e2init). HX at its own width pays nothing there: HXB measures that.
Stats [heads, layouts, widths], summed over the T writes:
  rerr, rerr_late (replay187 convention: state AFTER the write, q of this step), rread, rread_late (engine timing), ferr, e2c = ||O' - om||^2,
  sp2 = mean h^2 of the stored grid after the write, chg (share of codes changed; writes 1.. since the boundary codes are not in the record), lt (share of |delta| / h < 0.092; r (1 - r) =
  1/12 at r = 0.0917, where stochastic rounding of the increment costs as much as a dithered re-encode), sch (writes 1.. where any stored factor rf c
  moved by > 1e-6 relative), sch_el (share of elements), n_decay (full, scalar), n_fullsat (full, zero scale), n_blk (saturated blocks), n_satw (writes
  with any saturation: what a head-level rule would re-encode on this trajectory), re_el (share of elements re-encoded, summed), e2init.
usage: replay187d.py --jobs specs/replay_calho.txt --only rec_cal_ --outdir out/replay_m0 [--max 1] [--heads all|FILE] [--chunk 96] [--dev cuda]
       [--fp64] [--seed 0] [--profile N]       jobs lines as replay187 (only the R0 record is used; the output keeps the job's base name)"""
import os, sys, json, time, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay187 as RP
K, V, M, GROUP, WIDTHS, TRANS, M32 = RP.K, RP.V, RP.M, RP.GROUP, RP.WIDTHS, RP.TRANS, RP.M32
LAYOUTS = ['HX', 'HXB', 'LAZY', 'LAZYN', 'HOLDQ']; REFIT = ('HX', 'HXB'); GRIDS = ['a', 'b']; LT = 0.092
STATS = ['rerr', 'rerr_late', 'rread', 'rread_late', 'ferr', 'e2c', 'sp2', 'chg', 'lt', 'sch', 'sch_el', 'n_decay', 'n_fullsat', 'n_blk', 'n_satw', 're_el', 'e2init']
PARTS = ['CC', 'II', 'PP', 'CI', 'CP', 'IP', 'MM', 'RR']
F64 = torch.float64


class CodecD(RP.Codec):
    """RP.Codec that also returns codes and factors"""
    def fitn(s, x, bits, w):
        """codec fit with nearest codes: (z, rf [n,K,V], c [n,1,V], decoded), fp32"""
        dec, z, rf, c, _ = s.fit(x.float()[None], bits, w, GROUP, None)
        return z[0].clone(), rf[0].clone(), c[0].clone(), dec[0].clone()

    def q(s, x, bits, w, t, psi):
        """= RP.Codec.qdq (same operations): (decoded in x's dtype, z, rf, c)"""
        z, rf, c, dec = s.fitn(x, bits, w); two = bits == 2
        if bool(two.any()):
            i2 = two.nonzero()[:, 0]; z[i2], dec[i2] = s.D.enc_mode(1, x[i2].float(), (rf * c)[i2], RP.quad(t[i2], psi[i2]))
        return dec.to(x.dtype), z, rf, c

    def on_grid(s, x, rf, c, bits, t, psi):
        """HX's rounding rule on a given grid (quad at width 2, nearest otherwise) -> decoded in x's dtype"""
        xf = x.float(); two = bits == 2; sp = rf * c; qm = levels(bits)[0]
        y = torch.where(sp != 0, xf / rf / c, torch.zeros_like(xf)); dec = sp * torch.round(y).maximum(-qm).minimum(qm)
        if bool(two.any()):
            i2 = two.nonzero()[:, 0]; dec[i2] = s.D.enc_mode(1, xf[i2], sp[i2], RP.quad(t[i2], psi[i2]))[1]
        return dec.to(x.dtype)


def levels(bits):
    """(qmax, level step u), [n,1,1] fp32"""
    b = bits.float(); return torch.where(bits == 2, torch.full_like(b, 3.0), 2.0 ** (b - 1) - 1)[:, None, None], torch.where(bits == 2, 2.0, 1.0)[:, None, None]


def lattice(y, qm, u, rule, U=None):
    """level nearest / stochastically chosen / quad-dithered for y in code units, NOT clamped. U: uniform [0,1) ('sr'), phase d in [-1/2,1/2) ('quad')"""
    k = (y + qm) / u
    if rule == 'near': n = torch.round(k)
    elif rule == 'quad': n = torch.floor(k + (U + 0.5))
    else: n = torch.floor(k); n = n + (U < k - n)              # exact comparison: floor(k + U) in fp32 moves codes that must stay (U near 1, large k)
    return n * u - qm


def split_write(aO, om, dl, qa, qo):
    """(e_con, e_inc) of one write; qa = Q(aO), qo = Q(aO + delta)"""
    return qa - aO, (qo - qa) - dl


def applyA(X, k, a, bk): return a[:, None, None] * (X - bk[:, :, None] * torch.einsum('nk,nkv->nv', k, X)[:, None, :])


class Lazy:
    """one lazy layout, batched over [n] states; every quantity kept between writes is in .z .rf .c .g (HOLDQ: + the global write count)"""
    def __init__(s, kind, cod, O0, bits, w, psi, t0, dt):
        s.rule = dict(LAZY='sr', LAZYN='near', HOLDQ='quad')[kind]; s.cod, s.bits, s.w, s.psi, s.dt = cod, bits, w, psi, dt
        s.qm, s.u = (x.to(dt) for x in levels(bits)); n = O0.shape[0]; dev = O0.device
        s.z = torch.zeros(n, K, V, dtype=dt, device=dev); s.rf = torch.ones_like(s.z); s.c = torch.ones(n, 1, V, dtype=dt, device=dev); s.g = torch.ones(n, dtype=dt, device=dev)
        s.d = None; s.full(torch.arange(n, device=dev), O0, s.phase(t0)); s.wide = bits != 2

    def phase(s, t): return RP.quad(torch.full((s.bits.numel(),), t, device=s.psi.device), s.psi).to(s.dt) if s.rule == 'quad' else None

    def full(s, i, x, d):
        """full re-encode of states i to x [n,K,V] (all states given, rows i used)"""
        z, rf, c, _ = s.cod.fitn(x[i], s.bits[i], s.w[i]); s.rf[i], s.c[i], s.g[i] = rf.to(s.dt), c.to(s.dt), 1.0
        if s.rule == 'quad':
            sp = s.rf[i] * s.c[i]; y = torch.where(sp != 0, x[i] / sp, torch.zeros_like(sp)); q = s.qm[i]; z = lattice(y, q, s.u[i], 'quad', d[i]).maximum(-q).minimum(q)
        s.z[i] = z.to(s.dt)
        if d is not None: s.d = d

    def lev(s): return (s.z - s.u * s.d).maximum(-s.qm).minimum(s.qm) if s.rule == 'quad' else s.z

    def dec(s): return (s.g[:, None, None] * s.rf * s.c) * s.lev()

    def write(s, a, dl, U, t):
        """O <- a O + delta. Returns (target = a O + delta before rounding, h, dict of counts [n])"""
        lv = s.lev(); s.g = s.g * a; sp = s.g[:, None, None] * s.rf * s.c; x = sp * lv + dl; zero = sp == 0
        r = torch.where(zero, torch.zeros_like(dl), dl / torch.where(zero, torch.ones_like(sp), sp)); y = lv + r; d = s.phase(t); U = d if s.rule == 'quad' else U
        h = s.u * sp; reach = (lattice(y, s.qm, s.u, 'near') if s.rule == 'near' else y).abs() > s.qm
        # saturated blocks: the row factor grows to hold the block's largest |y|
        def blk(t_): m = t_.view(-1, K, V // GROUP, GROUP).amax(-1); return torch.where(s.wide[:, None, None], m.amax(-1, keepdim=True).expand_as(m), m)
        sat = blk(reach.to(s.dt)) > 0; satE = sat.repeat_interleave(GROUP, -1)
        if bool(sat.any()):
            need = (blk(y.abs()) / s.qm).repeat_interleave(GROUP, -1).clamp_min(1.0)
            rn = torch.where(satE, (s.rf * need * (1 + 2.0 ** -10)).to(torch.float16).to(s.dt), s.rf); y = torch.where(satE, y * (s.rf / rn), y); s.rf = rn
        s.z = lattice(y, s.qm, s.u, s.rule, U).maximum(-s.qm).minimum(s.qm); s.d = d
        dec_ = s.g <= 0.5; bad = ((zero & (dl != 0)).flatten(1).any(1) | ~torch.isfinite(s.rf).flatten(1).all(1)) & ~dec_; f = dec_ | bad
        if bool(f.any()): s.full(f.nonzero()[:, 0], x, d)
        nb = torch.where(s.wide, sat[..., 0].sum(-1), sat.sum((-2, -1))); keep = ~f
        return x, h, dict(n_decay=dec_, n_fullsat=bad, n_blk=nb * keep, n_satw=(nb > 0) | bad, re_el=torch.where(f, 1.0, satE.double().mean((-2, -1))))


def run_chunk(R, heads, cod, dev, nw=LAYOUTS, prof=0, cdt=torch.float32, seed=0, attr=True, dbg=None):
    """one history, one chunk of heads -> dict of arrays. dbg (tests): dict receiving the final layout objects and per-write tensors"""
    T, NL, H, Hk = R['T'], R['NL'], R['H'], R['Hk']; nh = len(heads); NW = len(WIDTHS); n = nh * NW; rep = lambda t: t.repeat_interleave(NW, 0)
    X = RP.prep(R['inputs'], heads, Hk, H, dev, R['layers'][0]['l2'], cdt)
    w0 = torch.tensor([int(R['layers'][j]['bits'][h]) for j, h in heads], device=dev); wB = rep(torch.stack([R['layers'][j]['w'][h] for j, h in heads]).to(dev))
    O0 = rep(torch.stack([R['init'][j]['O0'][h] for j, h in heads]).to(dev).to(cdt))
    deq = lambda c, sc: (c.view(torch.float8_e4m3fn).float() * sc[..., None]).to(cdt)
    P = torch.stack([deq(R['init'][j]['qp'][:, h], R['init'][j]['qps'][:, h]) for j, h in heads]).to(dev)          # [nh, M, K]: the queue has no width
    Vq = torch.stack([deq(R['init'][j]['qv'][:, h], R['init'][j]['qvs'][:, h]) for j, h in heads]).to(dev)
    TT0 = R['init'][0]['TT0']; assert all(R['init'][j]['TT0'] == TT0 for j in range(NL))
    psi = rep(cod.psi(heads, dev)); bits = torch.tensor(WIDTHS, device=dev).repeat(nh); tt = lambda t: torch.full((n,), t, device=dev); u = levels(bits)[1].to(cdt)
    hkey = torch.stack([cod.D.keys(j, torch.tensor([h]), K, V, dev)[0] for j, h in heads]) if 'LAZY' in nw else None
    qsum = lambda P_, V_: torch.einsum('nmk,nmv->nkv', P_, V_)
    Sex = O0[::NW] + qsum(P, Vq)                                                                                   # replay187's exact reference (recorded state)
    st = {L: {k_: torch.zeros(n, dtype=F64, device=dev) for k_ in STATS} for L in nw}
    O, LZ, prev = {}, {}, {}
    if 'HX' in nw:
        O['HX'] = O0.clone(); i_ = (rep(w0) != bits).nonzero()[:, 0]
        if i_.numel(): O['HX'][i_] = cod.q(O0[i_], bits[i_], wB[i_], tt(TT0 - 1)[i_], psi[i_])[0]
    if 'HXB' in nw: O['HXB'] = cod.fitn(O0, bits, wB)[3].to(cdt); st['HXB']['e2init'] += (O['HXB'] - O0).pow(2).sum((-2, -1)).double()
    for L in nw:
        if L not in REFIT: LZ[L] = Lazy(L, cod, O0, bits, wB, psi, TT0 - 1, cdt); O[L] = LZ[L].dec(); st[L]['e2init'] += (O[L] - O0).pow(2).sum((-2, -1)).double()
    attr = attr and 'HX' in nw
    if attr:
        z0 = lambda: torch.zeros(n, K, V, dtype=F64, device=dev)
        C = [z0(), z0()]; I = [z0(), z0()]; PE = torch.zeros(nh, K, V, dtype=F64, device=dev)                       # grids a, b; the queue part has no width
        SxA = O['HX'].double() + rep(qsum(P.double(), Vq.double()))                                                # exact reference from HX's own effective boundary
        at = {k_ + s_: torch.zeros(2, n, dtype=F64, device=dev) for k_ in PARTS for s_ in ('', '_late')}; res2 = torch.zeros(2, n, dtype=F64, device=dev); err2 = torch.zeros(n, dtype=F64, device=dev)
    rd = lambda q_, S_: torch.einsum('nk,nkv->nv', q_, S_)
    tl = time.time()
    for i in range(T):
        q, k, v, a, b = (X[z][i] for z in ('q', 'k', 'v', 'a', 'b')); qB, kB, aB, bB = rep(q), rep(k), rep(a), rep(b); bk = b[:, None] * k; bkB = bB[:, None] * kB
        Sex, _ = RP.gdn(Sex, k, v, a, b); SexB = rep(Sex)
        Ap = a[:, None, None] * (P - bk[:, None, :] * (k[:, None, :] * P).sum(-1, keepdim=True)); Rv = RP.fp8_rows(Ap); p8, v8 = RP.fp8_rows(bk), RP.fp8_rows(v)
        Pn = torch.cat([Rv[:, 1:], p8[:, None]], 1); Vn = torch.cat([Vq[:, 1:], v8[:, None]], 1); roll = rep(Rv[:, 0, :, None] * Vq[:, 0, None, :])
        post = rep(qsum(Pn, Vn)); pre = rep(qsum(Rv[:, 1:], Vq[:, 1:]) + bk[:, :, None] * v[:, None, :])              # queue terms after the write / at the engine's read
        U = None
        if hkey is not None:
            s_ = cod.D.H(torch.tensor(seed ^ int(cod.D.H(torch.tensor(TT0 + i + 0x1234567))))); U = rep((cod.D.H(hkey ^ int(s_)) >> 8).to(cdt) * 2.0 ** -24)
        for L in nw:
            Oo = O[L]; kO = rd(kB, Oo); dl = roll - aB[:, None, None] * bkB[:, :, None] * kO[:, None, :]; s_ = st[L]
            if L in REFIT:
                om = aB[:, None, None] * (Oo - bkB[:, :, None] * kO[:, None, :]) + roll                             # replay187 HX, same operation order
                On, z, rf, c = cod.q(om, bits, wB, tt(TT0 + i), psi); grid = rf * c; h = hn = u * grid
            else:
                om, h, cnt = LZ[L].write(aB, dl, U, TT0 + i); On = LZ[L].dec(); z = LZ[L].z; grid = LZ[L].rf * LZ[L].c; hn = u * LZ[L].g[:, None, None] * grid      # h: before, hn: after a block's growth or a refit
                for k_, v_ in cnt.items(): s_[k_] += v_.double()
            if L == 'HX' and attr:
                kd, ad, bd, qd, Od = kB.double(), aB.double(), bkB.double(), qB.double(), Oo.double(); aO = ad[:, None, None] * Od
                Pd, Vd, Rd = P.double(), Vq.double(), Rv.double(); ka, aa, ba = k.double(), a.double(), b.double()[:, None] * k.double()
                bd = rep(ba); dld = rep(Rd[:, 0, :, None] * Vd[:, 0, None, :]) - ad[:, None, None] * bd[:, :, None] * rd(kd, Od)[:, None, :]
                nwr = ba[:, :, None] * v.double()[:, None, :]; SxA = applyA(SxA, kd, ad, bd) + rep(nwr)
                Apd = aa[:, None, None] * (Pd - ba[:, None, :] * (ka[:, None, :] * Pd).sum(-1, keepdim=True)); PE = applyA(PE, ka, aa, ba) + qsum(Rd - Apd, Vd)
                pr = rd(qd, rep(PE)); direct = rd(qd, aO + dld + rep(qsum(Rd[:, 1:], Vd[:, 1:]) + nwr) - SxA)
                PE = PE + p8.double()[:, :, None] * v8.double()[:, None, :] - nwr
                err = On.double() + rep(qsum(Pn.double(), Vn.double())) - SxA; err2 += err.pow(2).sum((-2, -1)); PB = rep(PE)
                for g_, qa in enumerate((cod.q(aO.to(cdt), bits, wB, tt(TT0 + i), psi)[0], cod.on_grid(aO.to(cdt), rf, c, bits, tt(TT0 + i), psi))):
                    C[g_] = applyA(C[g_], kd, ad, bd); I[g_] = applyA(I[g_], kd, ad, bd); cr, ir = rd(qd, C[g_]), rd(qd, I[g_]); dot = lambda x_, y_: (x_ * y_).sum(-1)
                    vals = dict(CC=dot(cr, cr), II=dot(ir, ir), PP=dot(pr, pr), CI=2 * dot(cr, ir), CP=2 * dot(cr, pr), IP=2 * dot(ir, pr), MM=dot(cr + ir, cr + ir), RR=dot(direct, direct))
                    for k_, v_ in vals.items():
                        at[k_][g_] += v_
                        if i >= TRANS: at[k_ + '_late'][g_] += v_
                    ec, ei = split_write(aO, None, dld, qa.double(), On.double()); C[g_] += ec; I[g_] += ei
                    res2[g_] += (C[g_] + I[g_] + PB - err).pow(2).sum((-2, -1))
            s_['e2c'] += (On - om).pow(2).sum((-2, -1)).double(); s_['sp2'] += (hn * hn).mean((-2, -1)).double(); s_['lt'] += (dl.abs() < LT * h).double().mean((-2, -1))
            if i:
                zp, gp = prev[L]; mv = (grid - gp).abs() > 1e-6 * gp.abs(); s_['chg'] += (z != zp).double().mean((-2, -1)); s_['sch'] += mv.flatten(1).any(1).double(); s_['sch_el'] += mv.double().mean((-2, -1))
            prev[L] = (z.clone(), grid.clone()); O[L] = On
            err_ = On + post - SexB; e1 = rd(qB, err_).pow(2).sum(-1).double(); e2 = rd(qB, om + pre - SexB).pow(2).sum(-1).double()
            s_['rerr'] += e1; s_['rread'] += e2; s_['ferr'] += err_.pow(2).sum((-2, -1)).double()
            if i >= TRANS: s_['rerr_late'] += e1; s_['rread_late'] += e2
        P, Vq = Pn, Vn
        if prof and i + 1 == prof:
            if dev.type == 'cuda': torch.cuda.synchronize()
            return dict(_prof=(time.time() - tl) / prof)
    out = {k_: torch.stack([st[L][k_].view(nh, NW) for L in nw], 1).cpu().numpy() for k_ in STATS}                      # [nh, layouts, widths]
    if attr:
        for k_, v_ in at.items(): out['at_' + k_] = v_.view(2, nh, NW).transpose(0, 1).cpu().numpy()                    # [nh, grids, widths]
        out['at_res2'] = res2.view(2, nh, NW).transpose(0, 1).cpu().numpy(); out['at_err2'] = err2.view(nh, NW).cpu().numpy()
    if dbg is not None: dbg.update(LZ=LZ, O=O)
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('--jobs', required=True); p.add_argument('--only', default='', help='keep job lines whose record path contains this')
    p.add_argument('--outdir', required=True); p.add_argument('--max', type=int, default=0); p.add_argument('--heads', default='all'); p.add_argument('--chunk', type=int, default=96)
    p.add_argument('--dev', default='cuda'); p.add_argument('--layouts', default=','.join(LAYOUTS)); p.add_argument('--fp64', action='store_true'); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--profile', type=int, default=0); a = p.parse_args(); dev = torch.device(a.dev); cod = CodecD(dev); cdt = F64 if a.fp64 else torch.float32; nw = a.layouts.split(',')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    jobs = [l.split() for l in open(a.jobs) if l.strip() and not l.startswith('#')]; jobs = [j for j in jobs if a.only in j[0]]; jobs = jobs[:a.max] if a.max else jobs
    assert jobs, 'no job line matches'; os.makedirs(a.outdir, exist_ok=True)
    for jb in jobs:
        out = os.path.join(a.outdir, os.path.basename(jb[1]))
        if os.path.exists(out) and not a.profile: print(f'[replay187d] skip {out} (exists)', flush=True); continue
        t0 = time.time(); R = torch.load(jb[0], map_location='cpu', weights_only=False); assert R['kind'] == 'R'
        heads = [(j, h) for j in range(R['NL']) for h in range(R['H'])] if a.heads == 'all' else [tuple(x) for x in json.load(open(a.heads))]; parts = []
        for c0 in range(0, len(heads), a.chunk):
            o = run_chunk(R, heads[c0:c0 + a.chunk], cod, dev, nw, a.profile, cdt, a.seed)
            if a.profile:
                print(json.dumps(dict(s_per_step=o['_prof'], est_s_per_history=o['_prof'] * R['T'] * -(-len(heads) // a.chunk), dev=str(dev), cdt=str(cdt),
                                      peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else None)), flush=True); return
            parts.append(o)
        res = {k_: np.concatenate([o_[k_] for o_ in parts]) for k_ in parts[0]}
        res.update(heads=np.array(heads), w0=np.array([int(R['layers'][j]['bits'][h]) for j, h in heads]), widths=np.array(WIDTHS), layouts=np.array(nw), grids=np.array(GRIDS), T=np.array(R['T']),
                   rid=np.array(R['rid']), cdt=np.array(str(cdt)), seed=np.array(a.seed), codec=np.array(cod.kind))
        tmp = out[:-4] + '.tmp.npz'; np.savez(tmp, **res); os.replace(tmp, out)
        rel = lambda n_, d_: float(np.sqrt(n_.sum() / d_.sum())); mem = f', peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB' if dev.type == 'cuda' else ''
        print(f'[replay187d] {R["rid"]} -> {out} {time.time() - t0:.0f}s' + (f', residual a {rel(res["at_res2"][:, 0], res["at_err2"]):.1e} b {rel(res["at_res2"][:, 1], res["at_err2"]):.1e}' if 'at_err2' in res else '') + mem, flush=True)


if __name__ == '__main__': main()
