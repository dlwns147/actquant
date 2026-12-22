"""E-0188 step 2 (review v2 item 3): BOUNDED-STATE QERA replay on one calibration history. Stage 1's ObQ (and every removal arm) carries a
DENSE accumulated correction D_t = A_t D_{t-1} - dE_t (hook188 l.250-252, 361), dE_t = rank-8 Omega_bar-QERA of the write's residual. Here
the accumulated correction itself is held at rank r in {2, 4}:
    D^b_t = T_r( A_t D^b_{t-1} - dE_t ),   T_r = truncation to rank r, then the factors are stored (fp32 or fp8 e4m3 + fp32 scales)
and read exactly like the dense channel (o_t += (A_t D^b_{t-1})^T q_t before the write). Every bounded row also carries the DENSE SHADOW
D^s_t = A_t D^s_{t-1} - dE_t of its own dE sequence (not applied), so the bounded state is compared to the dense one on the same writes.
Kinds (added to hook188; everything else of the stage-1 hook is unchanged and still available, e.g. ObQ and SC8c as references):
  ObQ   stage-1 dense row (record-query Omega_bar)                         ObQo  dense, Omega_bar from the row's OWN past-64 query ring
  B2f / B4f  rank 2 / 4, plain truncated SVD (Eckart-Young in Frobenius), fp32 factors (truncation effect alone)
  B2  / B4   the same with fp8 e4m3 factors (P per-column, C per-row fp32 scales)
  B2w / B4w  fp8, Omega_bar-weighted truncation (the QERA criterion on the accumulated D: L^-T SVD_r(L^T X), L L^T = Omega_bar + ridge)
  B2o / B4o  fp8, plain SVD, dE from the OWN past-64 query ring (the fully funded causal estimator; bytes counted)
Truncation T_r: X = A P C + (-dE) has rank <= r + 8; an orthonormal range basis Q of X (X @ Omega_rand, 12 extra columns, QR), a QR of
(Q^T X)^T and the SVD of its small (r + 12)^2 factor give the exact top-r SVD of X up to the fp32 tail of dE (test188b B1).
Per-write statistics of a bounded row (64 recorded future reads G of the write, as stage 1):
  rS = ||G D^s||^2, rDf = ||G (D^s - D^b)||^2  -> retained read content 1 - rDf / rS (cross terms included)
  fS = ||D^s||^2,  fDf = ||D^s - D^b||^2      -> retained Frobenius content;  fX = ||X||^2, fT = ||X - T_r X||^2 (truncation loss)
Bytes per value head (K = V = 128; reported by ana188b): dense D fp32 65,536 (bf16 32,768); rank-r fp32 factors 1,024 r; rank-r fp8 factors
264 r (r K + r V fp8 + 2 r fp32 scales) = 528 / 1,056; own-query ring 64 q x 128 fp16 per KEY head = 16,384 B, 8,192 per value head
(2 value heads share a key head); Omega_pool / NNLS weights are per-model constants (not per-sequence state)."""
import torch
import hook188 as H8
import lib188 as L8
from hook185 import K, V, HOR, l2n, apply_A, read_out, oracle_reads

BOUND = {'B2f': (2, 'svd', False, False), 'B4f': (4, 'svd', False, False), 'B2': (2, 'svd', True, False), 'B4': (4, 'svd', True, False),
         'B2w': (2, 'w', True, False), 'B4w': (4, 'w', True, False), 'B2o': (2, 'svd', True, True), 'B4o': (4, 'svd', True, True)}
OWN = {'ObQo'} | {k for k, v in BOUND.items() if v[3]}
NEW = ('ObQo',) + tuple(BOUND)
if 'ObQo' not in H8.DK:
    H8.DK = H8.DK + NEW; H8.ALL = H8.ALL + NEW
    for _k in NEW: H8.QK[_k] = ('OB', 1e-6)
OVER = 12; RING = 64
HOOK = None
_qpk0 = H8.qera_prep_kind


def qera_prep_kind(kind, E, B, rank, eb, gen):
    """hook188.qera_prep_kind; OWN kinds take Omega_bar from the row's own query ring (set by Hook.layer before the stage-1 layer runs)"""
    if kind in OWN: return L8.qera_prep(E.double(), HOOK._own[kind], rank, 1e-6, eb, gen)
    return _qpk0(kind, E, B, rank, eb, gen)


H8.qera_prep_kind = qera_prep_kind


def fp8q(X, dim):
    """fp8 e4m3 with one fp32 scale per slice along `dim` reduced (P: dim=-2 -> per column; C: dim=-1 -> per row); returns dequantised fp64"""
    s = (X.abs().amax(dim, keepdim=True) / 448.0).float(); safe = torch.where(s > 0, s, torch.ones_like(s))
    c = (X / safe).float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return torch.where(s > 0, c.float() * safe, torch.zeros_like(safe)).double()


def trunc(X, r, gen, Lc=None):
    """rank-r truncation of X [H, K, V] (fp64). Lc None: Frobenius (Eckart-Young); Lc = lower Cholesky factor of Omega': minimiser of
    tr((X - D)^T Omega' (X - D)) (QERA Thm 1): D = Lc^-T T_r(Lc^T X). Range finder with r + OVER columns (rank(X) <= r + 8).
    Returns P [H, K, r], C [H, r, V] with D = P C, sqrt(sigma) on both sides; and ||Y - T_r Y||^2 of the (weighted) matrix."""
    Y = X if Lc is None else Lc.transpose(-1, -2) @ X
    Om = torch.randn(Y.shape[0], Y.shape[-1], r + OVER, dtype=Y.dtype, device=Y.device, generator=gen)
    Q, _ = torch.linalg.qr(Y @ Om)                                     # range of Y, [H, K, r + OVER]
    Bm = Q.transpose(-1, -2) @ Y                                       # [H, r + OVER, V]
    Q2, R2 = torch.linalg.qr(Bm.transpose(-1, -2))                     # Bm = R2^T Q2^T (no Gram: no squared condition number)
    Us, sv, Wh = torch.linalg.svd(R2.transpose(-1, -2))                # small (r + OVER)^2 SVD
    U = Q @ Us[..., :r]; Vt = (Q2 @ Wh.transpose(-1, -2))[..., :r].transpose(-1, -2)
    sg = sv[..., :r]; s2 = sg * sg; rt = sg.sqrt()
    P = U * rt[..., None, :]; C = Vt * rt[..., :, None]
    tl = ((Y * Y).sum((-2, -1)) - s2.sum(-1)).clamp_min(0)
    if Lc is not None: P = torch.linalg.solve_triangular(Lc.transpose(-1, -2), P, upper=True)
    return P, C, tl


class Hook(H8.Hook):
    def __init__(s, *a, **kw):
        global HOOK
        super().__init__(*a, **kw); HOOK = s
        s._own = {}; s.ring = {}; s.ringn = {}; s.Bst = {}; s.P = {}; s.Cf = {}; s.Ds = {}; s.bon = {}

    def add_arm(s, slot, cfg):
        super().add_arm(slot, cfg)
        if cfg['kind'] in NEW: assert sum(c['kind'] == cfg['kind'] for c in s.arms.values()) == 1, 'one row per bounded / own kind'
        if cfg['kind'] in BOUND: s.Bst[slot] = dict(writes=0, rS=0.0, rDf=0.0, fS=0.0, fDf=0.0, fX=0.0, fT=0.0, rank=BOUND[cfg['kind']][0])

    def finalize(s, MF=None):
        super().finalize(MF)
        s.gb = torch.Generator(device=s.dev); s.gb.manual_seed(s.seed * 1315423911 & 0x7FFFFFFF)
        s.Bacc = {r: torch.zeros(6, dtype=torch.float64, device=s.dev) for r in s.Bst}

    def _q(s, qc, m):
        q = qc.view(m, s.Hk, K).float()
        return l2n(q) * (K ** -0.5)

    def layer(s, j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run_kernel, te_all):
        Lj = s.Lj.get(j)
        if Lj is None: return super().layer(j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run_kernel, te_all)
        assert l2, 'E-0188: q, k are l2-normalised in this model'
        q = s._q(qc, m)
        # (a) own-query rings (q_n included, = the record's convention) and the own Omega_bar of this write
        for r, c in s.arms.items():
            kd = c['kind']
            if kd not in OWN or r not in s.live: continue
            n = s.n[r]
            if n < c['t0'] - RING: continue
            R = s.ring.setdefault((r, j), torch.zeros(RING, s.Hk, K, dtype=torch.float16, device=s.dev))
            R[n % RING] = q[r].half(); s.ringn[(r, j)] = s.ringn.get((r, j), 0) + 1
            if c['t0'] <= n < c['t0'] + c['nw']:
                assert s.ringn[(r, j)] >= RING, ('own ring not full', r, j, n)
                ix = s.ix([(n - RING + 1 + i) % RING for i in range(RING)])            # chronological n-63 .. n (= the record's order)
                Qp = R[ix].double().repeat_interleave(s.REP, 1).transpose(0, 1)       # [H, 64, K]
                s._own[kd] = L8.omega_bar(Qp.transpose(-1, -2) @ Qp, s.Cd['Opool'][j], s.Cd['nnls'][j])
        # (b) bounded rows: the stage-1 layer must not carry / read their D (it only receives this write's -dE)
        bi = {r: Lj['dr'].index(r) for r in s.Bst}
        for r, i in bi.items(): Lj['D'][i].zero_(); Lj['Don'][i] = False
        super().layer(j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run_kernel, te_all)
        if not bi: return
        k = l2n(kc.view(m, s.Hk, K).float()); a = gc.view(m, s.H).float().exp(); be = bc.view(m, s.H).float(); ov = o.view(m, s.H, V)
        for r, i in bi.items():
            if r not in s.live: continue
            kx = k[r].repeat_interleave(s.REP, 0)[None].double(); ax = a[r][None].double(); bx = be[r][None].double()
            if s.bon.get((r, j)):
                AP = apply_A(s.P[(r, j)][None], kx, ax, bx)[0]; s.P[(r, j)] = AP                       # A P (C unchanged)
                rd = read_out((AP @ s.Cf[(r, j)])[None], q[r].repeat_interleave(s.REP, 0)[None].double())[0]
                ov[r] = (ov[r].float() + rd.float()).to(ov.dtype)
                s.Ds[(r, j)] = apply_A(s.Ds[(r, j)][None], kx, ax, bx)[0]
            if not bool(Lj['Don'][i]): continue                                                       # no write this step
            mdE = Lj['D'][i].double(); Lj['D'][i].zero_(); Lj['Don'][i] = False
            rank, how, f8, _ = BOUND[s.arms[r]['kind']]
            X = mdE if not s.bon.get((r, j)) else s.P[(r, j)] @ s.Cf[(r, j)] + mdE
            s.Ds[(r, j)] = mdE.clone() if not s.bon.get((r, j)) else s.Ds[(r, j)] + mdE
            F = s.fut[s.arms[r]['fut']]; n = s.n[r]; i0 = n + 1 - F['n0']
            Lc = None
            if how == 'w':
                Qp = F['q'][i0 - 64:i0, j].double().repeat_interleave(s.REP, 1).transpose(0, 1)
                Om = L8.omega_bar(Qp.transpose(-1, -2) @ Qp, s.Cd['Opool'][j], s.Cd['nnls'][j])
                tr = Om.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-300)
                Om = (Om + Om.transpose(-1, -2)) / 2 + (1e-6 * tr / K)[..., None, None] * torch.eye(K, dtype=Om.dtype, device=Om.device)
                Lc = torch.linalg.cholesky(Om)
            P, C, tl = trunc(X, rank, s.gb, Lc)
            if f8: P = fp8q(P, -2); C = fp8q(C, -1)
            s.P[(r, j)] = P; s.Cf[(r, j)] = C; s.bon[(r, j)] = True
            qf = F['q'][i0:i0 + HOR, j].float().repeat_interleave(s.REP, 1); kf = F['k'][i0:i0 + HOR, j].float().repeat_interleave(s.REP, 1)
            Gm = oracle_reads(qf, kf, F['a'][i0:i0 + HOR, j].float(), F['b'][i0:i0 + HOR, j].float()).double()
            Db = P @ C; Dsx = s.Ds[(r, j)]; Df = Dsx - Db
            g2 = lambda Z: torch.einsum('hsk,hkv->hsv', Gm, Z).pow(2).sum()
            s.Bacc[r] += torch.stack([g2(Dsx), g2(Df), (Dsx * Dsx).sum(), (Df * Df).sum(), (X * X).sum(), ((X - Db) * (X - Db)).sum()])
            s.Bst[r]['writes'] += 1

    def results(s):
        out = super().results()
        for r, St in s.Bst.items():
            v = s.Bacc[r].tolist(); St.update(dict(zip(('rS', 'rDf', 'fS', 'fDf', 'fX', 'fT'), v)))
            St['retained_read'] = 1 - St['rDf'] / St['rS'] if St['rS'] else None
            St['retained_frob'] = 1 - St['fDf'] / St['fS'] if St['fS'] else None
            out['arms'][str(r)]['bounded'] = St
        return out


def install(hook, ls126, d170, GS): return H8.install(hook, ls126, d170, GS)
