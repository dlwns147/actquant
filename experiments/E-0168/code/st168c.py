"""E-0163 stage A: packed chain (gdn126s _sts via E-0159/E-0161 code) vs the FROZEN reference (ref163.py) from identical state + queue at checkpoints.
usage: st163.py cap plan out.pt layers T CK     (layers 'all' or 'a,b,c')
Per checkpoint t (state after t packed steps; resync from the packed state: O decoded + queue decoded are the reference input):
  E3 tile: packed pre-encode tile (chk=1 run) vs reference tile Om;  E1 same tile: reference fit (Triton P, parts) of the PACKED tile vs packed stored parts;
  E2 end to end: reference (own tile, own fit) vs packed stored parts;  Q queue bytes / scales after the step;  S decoded state;  O layer output.
Classification (float64) of every unequal factor / code: see classify()."""
import os, sys, time, torch
import ref163 as RF
import fq161 as fq125, gdn126s as G, gdn126 as G0, packed98 as P, gdn159 as G9
BEST = {4: 2, 6: 4, 8: 2}
DEP = {2: (dict(fq=1, fd=1), 2), 3: (dict(rc=1, wp=1, fq=1, fd=1), 4), 4: (dict(rc=1, wp=1, fq=1, fd=1), 2), 6: (dict(rc=1, wp=1, fq=1, fd=1), 4), 8: (dict(rc=1, wp=1, fq=1, fd=1), 2), 16: ({}, 4), 32: ({}, 4)}
def mkper(classes):
    per = {}
    for c in classes:
        z, nw = DEP[c]; z = dict(z); z['nw'] = nw
        if os.environ.get('RC0') == '1' and 'rc' in z: z['rc'] = 0     # diagnostic: pass 2 reloads the stored pass-1 tile instead of recomputing it
        if os.environ.get('E168_QUOT') == '1': z['fd'] = 0     # E-0168: IEEE quotient (reference arithmetic) in every class
        per[c] = z
    return per
PIV = dict(elements=0, neq=0, ref_vs_y64_half_neq=0, ref_check_n=0, adjacent=0, not_adjacent=0, dm_gt8=0, dm_max=0.0, dm_hist=[], samples=[])
U = 2.0 ** -24            # fp32 unit roundoff
dev = 'cuda'
DEBUGCOL = __import__('os').environ.get('DEBUGCOL') == '1'


def half_bounds(p):
    """p float64 > 0 -> relative distance of p (after the fp16 clamp of _half) to the nearest fp16 rounding midpoint."""
    p = p.clamp(5.960464477539063e-08, 65504.)
    h = p.half(); hd = h.double()
    lo = torch.nextafter(h, torch.full_like(h, -float('inf'))).double(); hi = torch.nextafter(h, torch.full_like(h, float('inf'))).double()
    ml = (hd + lo) / 2; mh = (hd + hi) / 2
    mh = torch.where(torch.isinf(hi), torch.full_like(mh, float('inf')), mh)
    return torch.minimum((p - ml).abs(), (p - mh).abs()) / p


def classify(xa, xb, w, bits, Pa, Pb, mode):
    """xa, xb [B,K,V] fp32 tiles (side a = packed, b = reference; same tile when mode == 'same'); w [B,K]; bits [B]; Pa, Pb = (rf [B,K,V], c [B,V], z [B,K,V]).
    Returns per head-item dict of counts; float64 locator. Tolerances in units of u = 2^-24 (relative), the named reduction-order / reciprocal-product bounds:
      row factor  : sum of <= 128 positive terms, 4 x 32 blocks or tree, then 1/n, sqrt, div, fp16 clamp:           12 u
      column fit  : num and den sums of positive terms and one division:                                           20 u
      codes       : y = x * (1/r) * (1/c) (two reciprocal products, each <= 1.5 u) against IEEE quotients:          8 u
    plus, for two different tiles, the observed relative tile difference of the quantity (row sum of |xa - xb| / row sum of |x|, element-wise |xa - xb| / |x|)."""
    B, K, V = xa.shape
    rfa, ca, za = Pa; rfb, cb, zb = Pb
    out = dict(code_mis=torch.zeros(B), code_expl_row=torch.zeros(B), code_expl_col=torch.zeros(B), code_expl_y=torch.zeros(B), code_unexpl=torch.zeros(B),
               row_mis=torch.zeros(B), row_unexpl=torch.zeros(B), col_mis=torch.zeros(B), col_unexpl=torch.zeros(B),
               maxd_row=torch.zeros(B), maxd_col=torch.zeros(B), maxd_y=torch.zeros(B))
    xad, xbd = xa.double(), xb.double()
    two = (bits == 2)
    # row units: (row, group) - 2-bit groups of 32 columns, else whole row (V)
    gs = torch.where(two, torch.full_like(bits, 32), torch.full_like(bits, V))
    rowmis_el = rfa != rfb                                                      # [B,K,V]
    code_mis = za != zb
    out['code_mis'] = code_mis.sum((1, 2)).float().cpu()
    rowexp_el = torch.zeros(B, K, V, dtype=torch.bool, device=xa.device); rowunexp_el = torch.zeros_like(rowexp_el)
    for i in range(B):
        g = int(gs[i]); n = V // g
        ax = xad[i].abs().reshape(K, n, g).sum(2) / g; bx = xbd[i].abs().reshape(K, n, g).sum(2) / g
        tdiff = ((xad[i] - xbd[i]).abs().reshape(K, n, g).sum(2) / g) / ax.clamp_min(1e-300) if mode != 'same' else torch.zeros_like(ax)
        wi = w[i].double()[:, None]
        pa = torch.sqrt(ax.clamp_min(1e-20) / wi); pb = torch.sqrt(bx.clamp_min(1e-20) / wi)
        da = half_bounds(pa); db = half_bounds(pb)
        tol = 12 * U + tdiff
        ok = (torch.minimum(da, db) <= tol)
        mis = (rfa[i] != rfb[i]).reshape(K, n, g).any(2)                          # [K,n]
        out['row_mis'][i] = mis.sum().item(); out['row_unexpl'][i] = (mis & ~ok).sum().item()
        if mis.any(): out['maxd_row'][i] = (torch.minimum(da, db) / U)[mis & ok].max().item() if (mis & ok).any() else 0.
        rowexp_el[i] = (mis & ok)[:, :, None].expand(K, n, g).reshape(K, V); rowunexp_el[i] = (mis & ~ok)[:, :, None].expand(K, n, g).reshape(K, V)
    # columns
    colexp = torch.zeros(B, V, dtype=torch.bool, device=xa.device); colunexp = torch.zeros_like(colexp)
    for i in range(B):
        b_ = int(bits[i]); qmax = 3.0 if b_ == 2 else float((1 << (b_ - 1)) - 1)
        cmis = ca[i] != cb[i]
        out['col_mis'][i] = cmis.sum().item()
        if not cmis.any(): continue
        tdc = ((xad[i] - xbd[i]).abs().sum(0) / xad[i].abs().sum(0).clamp_min(1e-300)) if mode != 'same' else torch.zeros(V, dtype=torch.float64, device=xa.device)
        lo_ = torch.tensor(5.960464477539063e-08, device=xa.device, dtype=torch.float64); hi_ = torch.tensor(65504., device=xa.device, dtype=torch.float64)
        best = torch.full((V,), float('inf'), dtype=torch.float64, device=xa.device); c0dist = best.clone(); z1dist = best.clone(); repro = torch.ones(V, dtype=torch.bool, device=xa.device)
        for x_, rf_, cst in ((xa[i], rfa[i], ca[i]), (xb[i], rfb[i], cb[i])):
            # exact (float64) evaluation of the column fit from THIS side's tile and row factors, first-pass codes from float64 quotients
            x64 = x_.double(); rf64 = rf_.double(); y0d = x64 / rf64
            c0d = y0d.abs().amax(0) / qmax
            c0h = torch.minimum(torch.maximum(c0d, lo_), hi_).half().double()
            y1 = y0d / c0h[None, :]
            z1 = (torch.where(y1 >= 0, 1., -1.) * torch.where(y1.abs() >= 2, 3., 1.)) if b_ == 2 else torch.clamp(torch.round(y1), -qmax, qmax)
            ww = (w[i].double() ** 2)[:, None]; vq = rf64 * z1
            num = (ww * vq * x64).sum(0); den = (ww * vq * vq).sum(0)
            cp = torch.where(den > 0, num / den.clamp_min(1e-300), c0h)
            best = torch.minimum(best, half_bounds(cp)); c0dist = torch.minimum(c0dist, half_bounds(c0d))
            dd_ = ((y1.abs() - 2).abs() / y1.abs().clamp_min(1e-300)) if b_ == 2 else ((y1.abs() - torch.floor(y1.abs()) - 0.5).abs() / y1.abs().clamp_min(1e-300))
            z1dist = torch.minimum(z1dist, dd_.amin(0))
            repro &= (torch.minimum(torch.maximum(cp, lo_), hi_).half().float() == cst)
        tolc = 20 * U + tdc
        rows_in_tile = bool((rfa[i] != rfb[i]).any())
        ok = (best <= tolc) | (c0dist <= 8 * U + tdc) | (z1dist <= 8 * U + tdc) | repro
        if DEBUGCOL and (cmis & ~ok).any():
            for v_ in (cmis & ~ok).nonzero()[:3, 0].tolist():
                print('DEBUGCOL bits', b_, 'col', v_, 'ca', float(ca[i][v_]), 'cb', float(cb[i][v_]), 'best/U', float(best[v_] / U), 'c0dist/U', float(c0dist[v_] / U), 'z1dist/U', float(z1dist[v_] / U), 'tdc', float(tdc[v_]) if mode != 'same' else 0., mode, 'rows_mis', rows_in_tile, flush=True)
        colexp[i] = cmis & ok; colunexp[i] = cmis & ~ok
        out['col_unexpl'][i] = (cmis & ~ok).sum().item(); out['maxd_col'][i] = (torch.minimum(torch.minimum(best, c0dist), z1dist) / U)[cmis & ok].max().item() if (cmis & ok).any() else 0.
    # codes
    cm = code_mis
    e_row = cm & rowexp_el; e_col = cm & colexp[:, None, :] & ~e_row
    rest = cm & ~e_row & ~e_col & ~rowunexp_el & ~colunexp[:, None, :]
    # remaining mismatches with equal factors: boundary of y = x / (r c)
    ys = torch.zeros(B, device=xa.device, dtype=torch.float64); expl_y = torch.zeros_like(cm)
    for i in range(B):
        if not rest[i].any(): continue
        b_ = int(bits[i]); qmax = 3.0 if b_ == 2 else float((1 << (b_ - 1)) - 1)
        den = (rfb[i] * cb[i][None, :]).double()
        tdy = ((xad[i] - xbd[i]).abs() / xad[i].abs().clamp_min(1e-300)) if mode != 'same' else 0.
        if mode == 'same':
            for x_ in (xad[i], xbd[i]):
                y = x_ / den.clamp_min(1e-300)
                if b_ == 2: d = ((y.abs() - 2).abs() / y.abs().clamp_min(1e-300))
                else:
                    fr = y.abs() - torch.floor(y.abs()); d = ((fr - 0.5).abs()) / y.abs().clamp_min(1e-300)
                e = rest[i] & (d <= 8 * U)
                expl_y[i] |= e
                if e.any(): out['maxd_y'][i] = max(float(out['maxd_y'][i]), float((d[e] / U).max()))
        else:   # two tiles: a rounding boundary lies between y_a = x_a / (r c) and y_b = x_b / (r c) (inclusive, widened by 8 u |y|)
            ya = xad[i] / den.clamp_min(1e-300); yb = xbd[i] / den.clamp_min(1e-300)
            wd = 8 * U * torch.maximum(ya.abs(), yb.abs())
            lo = torch.minimum(ya, yb) - wd; hi = torch.maximum(ya, yb) + wd
            if b_ == 2:
                e = ((lo.abs() <= 2) & (hi.abs() >= 2)) | (torch.minimum(ya.abs(), yb.abs()) <= 2) & (torch.maximum(ya.abs(), yb.abs()) >= 2) | ((lo <= 0) & (hi >= 0))
            else:
                e = torch.floor(hi - 0.5) >= torch.ceil(lo - 0.5)
            expl_y[i] = rest[i] & e
            if expl_y[i].any():
                dd_ = torch.minimum((ya.abs() - 2).abs(), (yb.abs() - 2).abs()) / ya.abs().clamp_min(1e-300) if b_ == 2 else torch.minimum(((ya.abs() - torch.floor(ya.abs()) - 0.5).abs()), ((yb.abs() - torch.floor(yb.abs()) - 0.5).abs())) / ya.abs().clamp_min(1e-300)
                out['maxd_y'][i] = min(float((dd_[expl_y[i]] / U).max()), 1e30)
    out['code_expl_row'] = e_row.sum((1, 2)).float().cpu(); out['code_expl_col'] = e_col.sum((1, 2)).float().cpu(); out['code_expl_y'] = expl_y.sum((1, 2)).float().cpu()
    out['code_unexpl'] = (cm & ~e_row & ~e_col & ~expl_y).sum((1, 2)).float().cpu()
    if DEBUGCOL:
        un = cm & ~e_row & ~e_col & ~expl_y
        for i in un.any(-1).any(-1).nonzero()[:, 0].tolist():
            for (kk_, vv_) in un[i].nonzero()[:3].tolist():
                y_a = float(xad[i, kk_, vv_] / (rfa[i, kk_, vv_].double() * ca[i, vv_].double())); y_b = float(xad[i, kk_, vv_] / (rfb[i, kk_, vv_].double() * cb[i, vv_].double()))
                print('DEBUGCODE', mode, 'bits', int(bits[i]), 'elem', kk_, vv_, 'x', float(xad[i, kk_, vv_]), 'xb', float(xbd[i, kk_, vv_]), 'rf_a', float(rfa[i, kk_, vv_]), 'rf_b', float(rfb[i, kk_, vv_]), 'c_a', float(ca[i, vv_]), 'c_b', float(cb[i, vv_]), 'z_a', float(za[i, kk_, vv_]), 'z_b', float(zb[i, kk_, vv_]), 'y_a(fp64, a factors)', y_a, 'y_b(fp64, b factors)', y_b, flush=True)
    return out


import triton, triton.language as tl


@triton.jit
def _inp(Qp, Kp, Gp, Bp, QN, KN, AA, BKo, scale, H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr):
    """the input lines of gdn126._head, verbatim: q, k l2 norm (tl.sqrt), q scale, a = tl.exp(g), bk = beta * k."""
    pid = tl.program_id(0); r = pid // H; h = pid % H
    kk = tl.arange(0, K); hk = r * HK + h // REP
    q = tl.load(Qp + hk * K + kk).to(tl.float32); k = tl.load(Kp + hk * K + kk).to(tl.float32)
    q = q * (1.0 / tl.sqrt(tl.sum(q * q, 0) + 1e-6)); k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    q = q * scale
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32)
    tl.store(QN + pid * K + kk, q); tl.store(KN + pid * K + kk, k); tl.store(BKo + pid * K + kk, beta * k); tl.store(AA + pid, a)


def probe_inputs(qc, kc, gc, bc, R, H, HK, K, nw):
    qn = torch.empty(R * H, K, device=qc.device); kn = torch.empty_like(qn); bk = torch.empty_like(qn); aa = torch.empty(R * H, device=qc.device)
    _inp[(R * H,)](qc, kc, gc, bc, qn, kn, aa, bk, K ** -0.5, H=H, HK=HK, REP=H // HK, K=K, num_warps=nw, enable_fp_fusion=False)
    return qn.view(R, H, K), kn.view(R, H, K), aa.view(R, H), bk.view(R, H, K)


_E4 = None
def e4m3_mids(dv):
    global _E4
    if _E4 is None:
        t = torch.arange(256, dtype=torch.uint8, device=dv).view(torch.float8_e4m3fn).double()
        t = torch.unique(t[torch.isfinite(t) & (t >= 0)]); _E4 = (t, (t[1:] + t[:-1]) / 2)
    return _E4


def sel_items(m):
    return m.nonzero()[:4].tolist() if m.any() else []


def gam(n): return n * U / (1 - n * U)


def classify_queue(Pdec, kf, a, beta, bk, rin, ref_codes, ref_scale, pk_codes, pk_scale):
    """Pdec [B,M,K] decoded old P rows (fp32 exact), kf [B,K] ref normalized k, a [B], beta [B], bk [B,K]; ref_* / pk_* codes uint8 [B,M,K], scales [B,M].
    rin = observed relative input difference (k, a, bk) between the packed expressions and the reference expressions (probe) per B.
    Float64: Ap64 = a (P - bk (k.P)); rigorous bound of an fp32 evaluation of this expression: |err_i| <= (n + 3) u a (|P_i| + |bk_i| sum_k |k_k P_k|) + rin * (same terms).
    scale: |amax_pk - amax_ref| <= 2 * max_i bound_i  -> explained.   byte: the e4m3 midpoint nearest to y64 = Ap64 / s_ref lies within (2 bound_i / |Ap_i| + 2 |ds| / s + 4 u) |y| -> explained."""
    B, M, K = Pdec.shape
    P64 = Pdec.double(); k64 = kf.double(); bk64 = bk.double(); a64 = a.double()[:, None, None]
    dot = (P64 * k64[:, None, :]).sum(-1, keepdim=True); Ap64 = a64 * (P64 - bk64[:, None, :] * dot)
    terms = a64 * (P64.abs() + bk64[:, None, :].abs() * (P64.abs() * k64[:, None, :].abs()).sum(-1, keepdim=True))
    bound = (gam(K + 3) + rin[:, None, None]) * terms
    return classify_bytes(Ap64, bound, ref_codes, ref_scale, pk_codes, pk_scale) | dict(bound_over_ap=((bound / Ap64.abs().clamp_min(1e-300)).median().item()))


def classify_bytes(Ap64, bound, ref_codes, ref_scale, pk_codes, pk_scale):
    """Ap64 [B,M,K] exact (float64) vectors, bound [B,M,K] absolute bound of the fp32 evaluation error of either side; codes uint8 / scales fp32 of the two sides."""
    B, M, K = Ap64.shape
    s_ref = ref_scale.double(); s_pk = pk_scale.double()
    smis = s_ref != s_pk
    amax_b = bound.amax(-1)
    s_ok = ((s_ref - s_pk).abs() * 448 <= 2 * amax_b + 4 * U * s_ref * 448) | ~smis
    t, mids = e4m3_mids(Ap64.device)
    bmis = ref_codes != pk_codes
    y64 = Ap64 / s_ref.clamp_min(1e-300)[..., None]
    ay = y64.abs().reshape(-1).clamp(max=448.)
    i = torch.searchsorted(mids, ay).clamp(1, len(mids) - 1)
    d = torch.minimum((ay - mids[i - 1]).abs(), (ay - mids[i]).abs()).reshape(B, M, K)
    ds = ((s_ref - s_pk).abs() / s_ref.clamp_min(1e-300))[..., None]
    tol = 2 * bound / Ap64.abs().clamp_min(1e-300) + 2 * ds + 4 * U
    rel = d / y64.abs().clamp_min(1e-300)
    b_ok = (rel <= tol) | ~bmis
    return dict(scale_mis=smis.sum((1,)).float().cpu(), scale_unexpl=(~s_ok).sum(1).float().cpu(), byte_mis=bmis.sum((1, 2)).float().cpu(), byte_unexpl=(~b_ok).sum((1, 2)).float().cpu(),
                maxd_byte=((rel / U)[bmis & b_ok].max().item() if (bmis & b_ok).any() else 0.), max_scale_ulp=(((s_ref - s_pk).abs() / (s_ref.clamp_min(1e-300) * 2 ** -23)).max().item()))


from gdn98k import _fp8 as _fp8k


@triton.jit
def _apq(Qp, Kp, Gp, Bp, QP, QPS, AP, RC, RS, scale, H: tl.constexpr, HK: tl.constexpr, REP: tl.constexpr, K: tl.constexpr, M: tl.constexpr):
    """queue lines of gdn126s._sts verbatim: P decode, Ap = a (P - bk (k.P)), R = fp8(Ap) (gdn98k._fp8)."""
    pid = tl.program_id(0); r = pid // H; h = pid % H
    kk = tl.arange(0, K); jj = tl.arange(0, M); hk = r * HK + h // REP
    k = tl.load(Kp + hk * K + kk).to(tl.float32)
    k = k * (1.0 / tl.sqrt(tl.sum(k * k, 0) + 1e-6))
    a = tl.exp(tl.load(Gp + pid).to(tl.float32)); beta = tl.load(Bp + pid).to(tl.float32)
    bk = beta * k
    qr = (r * M + jj) * H + h
    P = tl.load(QP + qr[:, None] * K + kk[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(QPS + qr)[:, None]
    Ap = a * (P - bk[None, :] * tl.sum(k[None, :] * P, 1)[:, None])
    Rc, Rs = _fp8k(Ap, 1)
    tl.store(AP + (pid * M + jj[:, None]) * K + kk[None, :], Ap)
    tl.store(RC + (pid * M + jj[:, None]) * K + kk[None, :], Rc.to(tl.uint8, bitcast=True)); tl.store(RS + pid * M + jj, Rs)


def probe_queue(kc, gc, bc, d, R, H, HK, K, M, nw):
    ap = torch.empty(R * H, M, K, device=kc.device); rc = torch.empty(R * H, M, K, dtype=torch.uint8, device=kc.device); rs = torch.empty(R * H, M, device=kc.device)
    _apq[(R * H,)](kc, kc, gc, bc, d['qp'], d['qps'], ap, rc, rs, 0.0, H=H, HK=HK, REP=H // HK, K=K, M=M, num_warps=nw, enable_fp_fusion=False)
    return ap.view(R, H, M, K), rc.view(R, H, M, K), rs.view(R, H, M)


def mid_dist_ulps(y):
    """distance of float64 y to the nearest e4m3 rounding midpoint, in fp32 ulps of y."""
    t, mids = e4m3_mids(y.device)
    ay = y.abs().reshape(-1).clamp(max=448.); i = torch.searchsorted(mids, ay).clamp(1, len(mids) - 1)
    d = torch.minimum((ay - mids[i - 1]).abs(), (ay - mids[i]).abs()).reshape(y.shape)
    return d / (torch.finfo(torch.float32).eps * y.abs().clamp_min(1e-300))


def ulps(a, b):
    return (a.double() - b.double()).abs() / (torch.finfo(torch.float32).eps * torch.maximum(a.abs(), b.abs()).double().clamp_min(1e-38))


def main():
    cap, planf, outf = sys.argv[1:4]; LAY = list(range(24)) if sys.argv[4] == 'all' else [int(x) for x in sys.argv[4].split(',')]; T = int(sys.argv[5]); CK = int(sys.argv[6])
    CLS = int(__import__('os').environ.get('CLASSIFY', '1'))
    C = torch.load(cap, map_location='cpu'); R = len(C['layers']); M = 8
    fq125.load_plan(planf); t0 = time.time()
    out = dict(plan=planf, T=T, CK=CK, items=C['items'], layers={})
    for j in LAY:
        bits, wt = fq125.S['plan'][j]; L = G0.Lay(bits, wt, dev); bw = torch.tensor(L.bits, device=dev, dtype=torch.int32)
        lay = [C['layers'][r][j] for r in range(R)]
        A_log = lay[0]['A_log'].to(dev); dtb = lay[0]['dt_bias'].to(dev)
        S0 = torch.stack([x['S0'] for x in lay]).to(dev).float().contiguous(); H, V, K = S0.shape[1:]
        st_ = lambda n: torch.stack([x[n][:T + 1].reshape(T + 1, *x[n].shape[1:]) for x in lay], 1).to(dev)
        qa, ka, va, aa, ba = st_('q'), st_('k'), st_('v'), st_('a').reshape(T + 1, R, H), st_('b').reshape(T + 1, R, H); HK = qa.shape[2]
        gg = (-A_log.float().exp() * torch.nn.functional.softplus(aa.float() + dtb.float())).contiguous(); bb = ba.float().sigmoid().contiguous()
        per = mkper([c for c, _ in L.xcls]); Xs = torch.empty(R * H, K, V, device=dev)
        def run_pk(d, t, chk=False):
            o = torch.empty(R * H, V, dtype=torch.bfloat16, device=dev)
            G.step(qa[t].reshape(R * HK, K).contiguous(), ka[t].reshape(R * HK, K).contiguous(), va[t].reshape(R * H, V).contiguous(), gg[t].reshape(-1), bb[t].reshape(-1), o, L, d, Xs, L.xcls, True, R, H, HK, K, V, M, per=per, chk=chk)
            return o.view(R, H, V)
        d = G9.new_state(L, R, dev); G9.init_state(S0, L, d, FD=(0 if os.environ.get('E168_QUOT') == '1' else 1))
        qm = bw < 16
        CKSET = set(range(0, 12)) | {15, 16, 17, 24, 32, 40, 48, 56} | set(range(CK, T, CK)) if os.environ.get('EARLY') == '1' else set(range(CK, T, CK))
        CHAIN = os.environ.get('CHAIN') == '1'
        m4_ = qm[None, :, None, None]
        # prompt end: packed whole-tile encode (init_state) against the repository fit of the same prompt-end state
        S0t = S0.transpose(-1, -2).contiguous(); dec0, rf0, cc0, zz0 = RF.fit_parts(S0t, bw, L.w)
        Zp0, RRp0, CCp0 = G9.dense_parts(L, d); Op0 = G9.dense_O(L, d)
        pe = dict(code=((zz0 != Zp0) & m4_).sum((2, 3)).cpu(), row=(((rf0 != RRp0) & m4_).float().amax(-1)).sum(2).cpu(), col=((cc0 != CCp0) & qm[None, :, None]).sum(2).cpu(), O=(((dec0 != Op0) & m4_)).sum((2, 3)).cpu(),
                  Opiv=(((S0t.half().float() != Op0) & (bw == 16)[None, :, None, None])).sum((2, 3)).cpu())
        if CLS:
            selp = ((pe['code'] > 0) | (pe['row'] > 0) | (pe['col'] > 0)).nonzero()
            if len(selp):
                ri, hi = selp[:, 0].to(dev), selp[:, 1].to(dev)
                pe['cls'] = classify(S0t[ri, hi], S0t[ri, hi], L.w[hi], bw[hi], (RRp0[ri, hi], CCp0[ri, hi], Zp0[ri, hi]), (rf0[ri, hi], cc0[ri, hi], zz0[ri, hi]), 'same'); pe['cls_idx'] = selp
        if CHAIN:
            Oc = torch.where(m4_, dec0, torch.where((bw == 16)[None, :, None, None], S0t.half().float(), S0t)); Pc = torch.zeros(R, M, H, K, device=dev); Vc = torch.zeros(R, M, H, V, device=dev)
            chq = dict(qp=torch.zeros(R, M, H, K, dtype=torch.uint8, device=dev), qps=torch.zeros(R, M, H, device=dev), qv=torch.zeros(R, M, H, V, dtype=torch.uint8, device=dev), qvs=torch.zeros(R, M, H, device=dev)); last = None
        rec = {k: [] for k in ('steps', 'tile_neq', 'e1_code', 'e1_row', 'e1_col', 'e2_code', 'e2_row', 'e2_col', 'q_bytes_P', 'q_bytes_V', 'q_scale', 'state_neq', 'o_neq', 'qfill')}
        cls_rec = []
        for t in range(T):
            if CHAIN and t in CKSET and last is not None:
                Zp_, RRp_, CCp_ = G9.dense_parts(L, d); Op_ = G9.dense_O(L, d)
                rec.setdefault('ch_code', []).append(((last['zz'] != Zp_) & m4_).sum((2, 3)).cpu()); rec.setdefault('ch_row', []).append((((last['rf'] != RRp_) & m4_).float().amax(-1)).sum(2).cpu()); rec.setdefault('ch_col', []).append(((last['cc'] != CCp_) & qm[None, :, None]).sum(2).cpu())
                rec.setdefault('ch_state', []).append((((Op_ != Oc) & m4_)).sum((2, 3)).cpu())
                qb_ = ((d['qp'] != chq['qp']).sum(-1) + (d['qv'] != chq['qv']).sum(-1)).float() ; qs_ = ((d['qps'] != chq['qps']).float() + (d['qvs'] != chq['qvs']).float())
                rec.setdefault('ch_q_bytes', []).append((qb_.sum(1) * qm[None, :]).cpu()); rec.setdefault('ch_q_scale', []).append((qs_.sum(1) * qm[None, :]).cpu())
                rec.setdefault('ch_qfill_neq', []).append((((d['qps'] != 0).sum(1) != min(t, M)) & qm[None, :]).int().cpu()); rec.setdefault('ch_t', []).append(t)
            if t in CKSET:
                O = G9.dense_O(L, d)                                              # decoded O (pivot / fp32 heads: their state)
                Pq = d['qp'].view(torch.float8_e4m3fn).float() * d['qps'][..., None]; Vq = d['qv'].view(torch.float8_e4m3fn).float() * d['qvs'][..., None]
                # (for quantised heads the logical state is O + queue; the reference keeps them apart)
                ref = RF.step(O, Pq, Vq, qa[t], ka[t], va[t], gg[t], bb[t], bw, L.w)
                d_c = {n_: v.clone() for n_, v in d.items()}; o_pk = run_pk(d_c, t)
                d_t = {n_: v.clone() for n_, v in d.items()}; run_pk(d_t, t, chk=True); tile = Xs.view(R, H, K, V).clone()
                Zp, RRp, CCp = G9.dense_parts(L, d_c); Op = G9.dense_O(L, d_c)
                # E1 same tile through the reference fit
                dec1, rf1, c1, z1 = RF.fit_parts(tile, bw, L.w)
                m4 = qm[None, :, None, None]
                rec['steps'].append(t)
                rec['tile_neq'].append(((tile != ref['Om']) & m4).sum((2, 3)).cpu())
                rec['e1_code'].append(((z1 != Zp) & m4).sum((2, 3)).cpu()); rec['e1_row'].append((((rf1 != RRp) & m4).float().amax(-1)).sum(2).cpu()); rec['e1_col'].append(((c1 != CCp) & qm[None, :, None]).sum(2).cpu())
                rec['e2_code'].append(((ref['zz'] != Zp) & m4).sum((2, 3)).cpu()); rec['e2_row'].append((((ref['rf'] != RRp) & m4).float().amax(-1)).sum(2).cpu()); rec['e2_col'].append(((ref['cc'] != CCp) & qm[None, :, None]).sum(2).cpu())
                qb = torch.zeros(R, H, device=dev); qbv = torch.zeros(R, H, device=dev); qsc = torch.zeros(R, H, device=dev)
                for jx in range(M):
                    if jx < M - 1: rc, rs = ref['Rr'][jx + 1][1], ref['Rr'][jx + 1][2]; vcode = d['qv'][:, jx + 1]; vsc = d['qvs'][:, jx + 1]
                    else: rc, rs = ref['pc'][1], ref['pc'][2]; vcode = ref['vc'][1]; vsc = ref['vc'][2]
                    qb += ((d_c['qp'][:, jx] != rc).sum(-1)).float(); qsc += (d_c['qps'][:, jx] != rs).float() + (d_c['qvs'][:, jx] != vsc).float()
                    qbv += ((d_c['qv'][:, jx] != vcode).sum(-1)).float()
                qm_ = qm[None, :]
                nwh = torch.tensor([DEP[b_][1] for b_ in L.bits], device=dev)
                pr = {nw: probe_inputs(qa[t].reshape(R * HK, K).contiguous(), ka[t].reshape(R * HK, K).contiguous(), gg[t].reshape(-1), bb[t].reshape(-1), R, H, HK, K, nw) for nw in (2, 4)}
                sel2 = (nwh == 2)[None, :, None]
                qn_p = torch.where(sel2, pr[2][0], pr[4][0]); kn_p = torch.where(sel2, pr[2][1], pr[4][1]); a_p = torch.where(sel2[..., 0], pr[2][2], pr[4][2]); bk_p = torch.where(sel2, pr[2][3], pr[4][3])
                rec.setdefault('in_q', []).append(((qn_p != ref['qf']).sum(-1)).cpu()); rec.setdefault('in_k', []).append(((kn_p != ref['kf']).sum(-1)).cpu())
                rec.setdefault('in_a', []).append((a_p != ref['a']).int().cpu()); rec.setdefault('in_bk', []).append(((bk_p != ref['bk']).sum(-1)).cpu())
                rin = torch.maximum(torch.maximum((kn_p.double() - ref['kf'].double()).abs().amax(-1) / ref['kf'].double().abs().amax(-1), (a_p.double() - ref['a'].double()).abs() / ref['a'].double().abs().clamp_min(1e-300)),
                                    (bk_p.double() - ref['bk'].double()).abs().amax(-1) / ref['bk'].double().abs().amax(-1).clamp_min(1e-300))
                rec.setdefault('in_rel', []).append(rin.float().cpu())
                if CLS:
                    sel_h = qm.nonzero()[:, 0]
                    Bq = R * len(sel_h); ri_ = torch.arange(R, device=dev)[:, None].expand(R, len(sel_h)).reshape(-1); hi_ = sel_h[None, :].expand(R, len(sel_h)).reshape(-1)
                    rc_ = torch.stack([ref['Rr'][jx + 1][1] if jx < M - 1 else ref['pc'][1] for jx in range(M)], 1)[ri_, :, hi_]          # [B,M,K]
                    rs_ = torch.stack([ref['Rr'][jx + 1][2] if jx < M - 1 else ref['pc'][2] for jx in range(M)], 1)[ri_, :, hi_]
                    # reference slot j of the NEW queue (j < 7) is R_{j+1} of the old queue: compare with Pdec rows 1..7 and the new bk row for slot 7 via the packed queue
                    Pold = Pq[ri_, :, hi_]                                                                                               # [B,M,K] old decoded P
                    pk_c = d_c['qp'][ri_, :, hi_]; pk_s = d_c['qps'][ri_, :, hi_]
                    cq = classify_queue(Pold[:, 1:], ref['kf'][ri_, hi_], ref['a'][ri_, hi_], bb[t][ri_, hi_], ref['bk'][ri_, hi_], rin[ri_, hi_], rc_[:, :M - 1], rs_[:, :M - 1], pk_c[:, :M - 1], pk_s[:, :M - 1])
                    rec.setdefault('cls_q', []).append(dict(t=t, **{k_: v_ for k_, v_ in cq.items()}))
                    # slot 7 = fp8(bk): exact bk64 = beta * k / sqrt(sum k^2 + 1e-6) in float64; the packed value is probed (bk_p)
                    kb = ka[t].double()[:, (torch.arange(H, device=dev) // (H // HK))]; kn64 = kb / torch.sqrt((kb * kb).sum(-1, keepdim=True) + 1e-6)
                    bk64 = bb[t].double()[..., None] * kn64
                    pcr = RF.enc8(bk_p)
                    cb7 = classify_bytes(bk64[ri_, hi_][:, None, :], torch.maximum((bk_p.double() - bk64).abs(), (ref['bk'].double() - bk64).abs())[ri_, hi_][:, None, :], ref['pc'][1][ri_, hi_][:, None, :], ref['pc'][2][ri_, hi_][:, None], d_c['qp'][ri_, M - 1, hi_][:, None, :], d_c['qps'][ri_, M - 1, hi_][:, None])
                    cb7['probe_bk_bytes_vs_packed'] = float((pcr[1][ri_, hi_] != d_c['qp'][ri_, M - 1, hi_]).sum()); cb7['probe_bk_scale_vs_packed'] = float((pcr[2][ri_, hi_] != d_c['qps'][ri_, M - 1, hi_]).sum())
                    rec.setdefault('cls_q7', []).append(dict(t=t, **cb7))
                if CLS:
                    # queue slots 0..6 with the packed expressions repeated by a probe kernel; reproduction check against the stored bytes
                    apk = {nw: probe_queue(ka[t].reshape(R * HK, K).contiguous(), gg[t].reshape(-1), bb[t].reshape(-1), d, R, H, HK, K, M, nw) for nw in (2, 4)}
                    sel2_ = (nwh == 2)[None, :, None, None]
                    ap_pk = torch.where(sel2_, apk[2][0], apk[4][0]); rc_pk = torch.where(sel2_, apk[2][1], apk[4][1]); rs_pk = torch.where(sel2_[..., 0], apk[2][2], apk[4][2])
                    qmask = qm[None, :, None, None].expand(R, H, M - 1, K)
                    rec.setdefault('probe_q_bytes', []).append(((rc_pk[:, :, 1:] != d_c['qp'][:, :M - 1].permute(0, 2, 1, 3)) & qmask).sum().cpu().view(1))
                    rec.setdefault('probe_q_scale', []).append(((rs_pk[:, :, 1:] != d_c['qps'][:, :M - 1].permute(0, 2, 1)) & qm[None, :, None]).sum().cpu().view(1))
                    ap_ref = torch.stack([ref['Ap'][jx] for jx in range(M)], 2)                              # [R,H,M,K] fp32 torch
                    rcr = torch.stack([ref['Rr'][jx][1] for jx in range(M)], 2); rsr = torch.stack([ref['Rr'][jx][2] for jx in range(M)], 2)
                    mis = (rc_pk != rcr) & qm[None, :, None, None]                                           # probe (= packed old-slot expression) vs reference
                    if mis.any():
                        k64 = ref['kf'].double()
                        P64 = Pq.permute(0, 2, 1, 3).double()
                        a64 = ref['a'].double()[:, :, None, None]; bk64 = ref['bk'].double()[:, :, None, :]
                        ap64 = a64 * (P64 - bk64 * (P64 * k64[:, :, None, :]).sum(-1, keepdim=True))
                        terms = a64 * (P64.abs() + bk64.abs() * (P64.abs() * k64[:, :, None, :].abs()).sum(-1, keepdim=True))
                        yp = ap_pk.double() / rs_pk.double().clamp_min(1e-300)[..., None]; yr = ap_ref.double() / rsr.double().clamp_min(1e-300)[..., None]
                        dmax = torch.maximum(mid_dist_ulps(yp), mid_dist_ulps(yr))[mis]
                        dap = (ap_pk.double() - ap_ref.double()).abs()[mis]; bnd = ((gam(K + 3) + rin[:, :, None, None]) * terms)[mis]
                        rec.setdefault('cls_qb', []).append(dict(t=t, n=int(mis.sum()), unexpl_bound=int((dap > 2 * bnd).sum()), d_le1=int((dmax <= 1).sum()), d_le4=int((dmax <= 4).sum()), d_le16=int((dmax <= 16).sum()), d_gt16=int((dmax > 16).sum()),
                                                                 dmax=float(dmax.max()), dap_over_bound=float((dap / bnd.clamp_min(1e-300)).max()), items=sel_items(mis)))
                # float64 locator of the pre-encode tile: T64 = a (O - bk (k.O)) + R_0 v_0^T from the exact normalised k (shared fp32 g, beta, O, queue)
                kb64 = ka[t].double()[:, (torch.arange(H, device=dev) // (H // HK))]; kn64 = kb64 / torch.sqrt((kb64 * kb64).sum(-1, keepdim=True) + 1e-6)
                bk64_ = bb[t].double()[..., None] * kn64; a64_ = gg[t].double().exp()[..., None, None]; O64 = O.double()
                R064 = ref['Rr'][0][0].double(); V064 = Vq[:, 0].double()
                T64 = a64_ * (O64 - bk64_[..., None] * (kn64[..., None] * O64).sum(2, keepdim=True)) + R064[..., None] * V064[..., None, :]
                rec.setdefault('t64_err_pk', []).append(((tile.double() - T64).abs().amax((2, 3))).float().cpu()); rec.setdefault('t64_err_ref', []).append(((ref['Om'].double() - T64).abs().amax((2, 3))).float().cpu())
                rec.setdefault('t64_absmax', []).append(T64.abs().amax((2, 3)).float().cpu()); rec.setdefault('O_absmax', []).append(O64.abs().amax((2, 3)).float().cpu())
                tb = (gam(K + 3) + rin)[..., None, None] * (a64_ * (O64.abs() + bk64_.abs()[..., None] * (kn64.abs()[..., None] * O64.abs()).sum(2, keepdim=True)) + R064.abs()[..., None] * V064.abs()[..., None, :])
                tbb = (((tile.double() - T64).abs() > tb) | ((ref['Om'].double() - T64).abs() > tb))
                r0m = (rc_pk[:, :, 0] != rcr[:, :, 0])[..., None]                      # rows whose R_0 fp8 byte differs (probe of the packed expression vs reference): the tile differs there by one e4m3 step x v_0
                rec.setdefault('tile_beyond_bound', []).append((tbb & ~r0m).sum((2, 3)).cpu()); rec.setdefault('tile_beyond_bound_R0row', []).append((tbb & r0m).sum((2, 3)).cpu())
                rec.setdefault('tile_below_bound', []).append((T64.abs() < tb).sum((2, 3)).cpu())
                if os.environ.get('A2') == '1':
                    ssm3 = torch.zeros(R + 1, H, V, K, device=dev); ssm3[1:] = tile.transpose(-1, -2); fq125.S['lay'].clear(); fq125.S['q'].pop(j, None)
                    fq125.apply_prefill_raw(ssm3, torch.arange(1, R + 1, dtype=torch.int32, device=dev), j); dfq = ssm3[1:].transpose(-1, -2)
                    rec.setdefault('a2_fq_vs_pk', []).append(((dfq != Op) & m4).sum((2, 3)).cpu()); rec.setdefault('a2_fq_vs_ref', []).append(((dfq != dec1) & m4).sum((2, 3)).cpu())
                    rec.setdefault('a2_ref_vs_pk', []).append(((dec1 != Op) & m4).sum((2, 3)).cpu())
                o_ref_b = ref['o'].bfloat16().float(); od = (o_pk.float() - o_ref_b).abs()
                rec.setdefault('o_gt1ulp', []).append((od > o_ref_b.abs() * 2 ** -7).sum(-1).cpu())
                rec['q_bytes_P'].append((qb * qm_).cpu()); rec['q_bytes_V'].append((qbv * qm_).cpu()); rec['q_scale'].append((qsc * qm_).cpu())
                rec['state_neq'].append(((Op != ref['On']).sum((2, 3))).cpu())
                pvm = (bw == 16)
                if bool(pvm.any()):
                    hp = pvm.nonzero()[:, 0]; Od = O[:, hp].double(); kfd = ref['kf'][:, hp].double(); bkd = ref['bk'][:, hp].double(); ad = ref['a'][:, hp].double(); vd = va[t][:, hp].float().double()
                    tk = torch.einsum('nhk,nhkv->nhv', kfd, Od); y64 = ad[..., None, None] * (Od - bkd[..., None] * tk[:, :, None, :]) + bkd[..., None] * vd[:, :, None, :]
                    pk16 = Op[:, hp]; rf16 = ref['On'][:, hp]; neq = pk16 != rf16
                    PIV['elements'] += int(neq.numel()); PIV['neq'] += int(neq.sum())
                    PIV['ref_vs_y64_half_neq'] += int((y64.float().half().float() != rf16).sum()) ; PIV['ref_check_n'] += int(neq.numel())
                    if bool(neq.any()):
                        a_ = pk16[neq].double(); b_ = rf16[neq].double(); y_ = y64[neq]; lo_ = torch.minimum(a_, b_); hi_ = torch.maximum(a_, b_)
                        adj = torch.nextafter(lo_.half(), torch.full_like(lo_.half(), float('inf'))).double() == hi_
                        mid = (lo_ + hi_) / 2; dm = (y_ - mid).abs() / (2.0 ** -23 * y_.abs().clamp_min(1e-300))
                        PIV['adjacent'] += int(adj.sum()); PIV['not_adjacent'] += int((~adj).sum()); PIV['dm_gt8'] += int((dm > 8).sum()); PIV['dm_max'] = max(PIV['dm_max'], float(dm.max()))
                        PIV['dm_hist'] = [x + y for x, y in zip(PIV['dm_hist'], torch.histc(dm.clamp(max=15.99).float(), 16, 0, 16).int().tolist())] if PIV['dm_hist'] else torch.histc(dm.clamp(max=15.99).float(), 16, 0, 16).int().tolist()
                        if len(PIV['samples']) < 12:
                            ix = neq.nonzero()[:3]
                            for q_ in ix.tolist(): PIV['samples'].append(dict(layer=j, t=t, item=q_[0], head=int(hp[q_[1]]), k=q_[2], v=q_[3], packed=float(pk16[tuple(q_)]), ref=float(rf16[tuple(q_)]), y64=float(y64[tuple(q_)]), O=float(Od[q_[0], q_[1], q_[2], q_[3]]), dm_fp32ulp=float((y64[tuple(q_)] - (pk16[tuple(q_)].double() + rf16[tuple(q_)].double()) / 2).abs() / (2.0 ** -23 * y64[tuple(q_)].abs()))))
                    torch.save(PIV, sys.argv[3] + '.piv')
                rec['o_neq'].append(((o_pk.float() != ref['o'].bfloat16().float()).sum(-1)).cpu())
                rec['qfill'].append((d_c['qps'] != 0).sum(1).cpu())
                if CLS:
                    sel = ((rec['e1_code'][-1] > 0) | (rec['e2_code'][-1] > 0) | (rec['e1_row'][-1] > 0) | (rec['e2_row'][-1] > 0) | (rec['e1_col'][-1] > 0) | (rec['e2_col'][-1] > 0)).nonzero()
                    if len(sel):
                        ri, hi = sel[:, 0].to(dev), sel[:, 1].to(dev)
                        wsel = L.w[hi]; bsel = bw[hi]
                        c1_ = classify(tile[ri, hi], tile[ri, hi], wsel, bsel, (RRp[ri, hi], CCp[ri, hi], Zp[ri, hi]), (rf1[ri, hi], c1[ri, hi], z1[ri, hi]), 'same')
                        c2_ = classify(tile[ri, hi], ref['Om'][ri, hi], wsel, bsel, (RRp[ri, hi], CCp[ri, hi], Zp[ri, hi]), (ref['rf'][ri, hi], ref['cc'][ri, hi], ref['zz'][ri, hi]), 'diff')
                        cls_rec.append(dict(t=t, item=sel[:, 0], head=sel[:, 1], e1=c1_, e2=c2_))
            if CHAIN:
                oc = RF.step(Oc, Pc, Vc, qa[t], ka[t], va[t], gg[t], bb[t], bw, L.w)
                live = (bw < 16).float()[None, :, None]
                Pc = torch.stack([oc['Rr'][jx + 1][0] for jx in range(M - 1)] + [oc['pc'][0] * live], 1); Vc = torch.cat([Vc[:, 1:], (oc['vc'][0] * live)[:, None]], 1)
                chq = dict(qp=torch.stack([oc['Rr'][jx + 1][1] for jx in range(M - 1)] + [oc['pc'][1]], 1), qps=torch.stack([oc['Rr'][jx + 1][2] for jx in range(M - 1)] + [oc['pc'][2] * live[..., 0]], 1),
                          qv=torch.cat([chq['qv'][:, 1:], oc['vc'][1][:, None]], 1), qvs=torch.cat([chq['qvs'][:, 1:], (oc['vc'][2] * live[..., 0])[:, None]], 1))
                Oc = torch.where(m4_, oc['On'], torch.where((bw == 16)[None, :, None, None], oc['On'], Oc)); last = oc
            run_pk(d, t)
        out['layers'][j] = dict(bits=list(L.bits), **{k: (torch.stack(v) if k not in ('steps', 'cls_q', 'cls_q7', 'cls_qb', 'ch_t') else v) for k, v in rec.items()}, cls=cls_rec, pe=pe)
        print(f'layer {j} done {time.time() - t0:.0f}s', flush=True); torch.save(out, outf)
        del qa, ka, va, aa, ba, d
    print('done', time.time() - t0, flush=True)


if __name__ == '__main__':
    main()
