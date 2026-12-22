"""E-0186 h186: one simplified state-quantisation harness for GatedDeltaNet (Qwen3.5) and Mamba-2 hybrids (granite-4.0-h, Nemotron-3-Nano),
built on the transformers 5.26 torch reference paths (no fused kernels in the tf5 image). Generalises E-0185 hook185 (forced removal arms).

Patch points (module globals, looked up at call time by the mixers' forward):
  GDN    modeling_qwen3_5.torch_recurrent_gated_delta_rule      (seq_len == 1 decode step; prefill keeps the chunk path)
  Mamba2 modeling_{granitemoehybrid,nemotron_h}.mamba2_selective_state_update (called by mamba2_scan_forward for seq_len == 1)
A forward pre-hook on every recurrent mixer sets the current layer.

Common layout: every recurrent state is handled as S [b, H, Kr, Vd] with the READ contracting Kr: o = S^T g.
  GDN   S = HF state [b, Hv, K, V] (o = sum_k S[k, :] q[k]); Kr = K.
  Mamba S = HF state [b, H, P, N] transposed -> [b, H, N, P] (y = h C contracts N); Kr = N (d_state), Vd = P (head_dim).
Step semantics (both; = HF order): S'_t = A_t S_{t-1} + W_t (GDN A_t = a_t (I - beta_t k_t k_t^T), W = beta k v^T; Mamba-2 A_t = a_t I,
a_t = exp(dt_t A_h), W = dt x B^T); the read of step t uses the exact pre-store S'_t; the STORED state is Q(S'_t) (fake quant).
Residual of write t: E_t = Q(S'_t) - S'_t; first consumer step t+1: delta o_{t+1} = E_t^T A_{t+1} g ... ; a read at s > t sees
E_t^T g_{t,s}, g_{t,s} = A_{t+1} ... A_s r_s (GDN r = q (l2-normed, scaled K^-1/2); Mamba-2 g = (prod_{u=t+1..s} a_u) C_s, C of the head's group).
Removal channel (E-0185 decision C, idealised linear): S_arm = S_codec + D, D fp32 outside the codec: D <- A_t D (own row's A),
read uses S'_codec + A_t D_{t-1}; at window writes D <- D - dE_t. F (dE = E) reproduces EX by superposition. Corrections do NOT enter the
codec's next re-quantisation (the codec trajectory is the row's own R0-like path); stated deviation from a fold / error-feedback codec.
Quantiser: per (row, head, read-axis index) asymmetric min-max RTN over the value axis (group = one row of S in the common layout), b bits.
"""
import math, torch

RANKFRAC = 16          # primary rank r = Kr / 16 (E-0185: 8 / 128)
HOR = 64               # future reads per write (E-0185)
RING = 64              # causal ring (V arm, rho_k)
ARMS_MATCHED = ('X', 'R', 'Xw')     # share ONE attainable per-head per-write energy target
ARMS_D = ('F', 'X', 'R', 'Xw', 'V', 'Xa')


# ------------------------------------------------------------------ pure math (CPU-testable)
def rtn(S, bits):
    """asymmetric min-max RTN over the last axis (common layout [.., Kr, Vd]: one scale per read-axis index)"""
    if not bits: return S.clone()          # 0 = fp passthrough (sanity sweep)
    mn = S.amin(-1, keepdim=True); mx = S.amax(-1, keepdim=True); L = float(2 ** bits - 1)
    s = ((mx - mn) / L).clamp_min(1e-30)
    return (torch.round((S - mn) / s).clamp(0, L)) * s + mn


def cholqr(Y, passes=3):
    Y = Y.double(); Km, m = Y.shape[-2], Y.shape[-1]
    for p_ in range(passes):
        G = Y.transpose(-1, -2) @ Y
        if p_ == 0:
            sh = 11 * (Km * m + m * (m + 1)) * 1.1e-16 * G.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-300)
            G = G + sh[..., None, None] * torch.eye(m, dtype=G.dtype, device=G.device)
        L = torch.linalg.cholesky(G)
        Y = torch.linalg.solve_triangular(L, Y.transpose(-1, -2), upper=False).transpose(-1, -2)
    return Y


def gdn_reads(qf, kf, laf, bf):
    """transported future reads g_s = A_1 ... A_s q_s (s = 1..H, A_s = a_s (I - b_s k_s k_s^T)) as rows of [n, H, K];
    qf, kf [H, n, K] (fp32), laf (log a), bf [H, n]. Backward vector recursion (= hook185.oracle_reads)."""
    Hh, n, K = qf.shape; Gm = torch.zeros(n, Hh, K, device=qf.device, dtype=torch.float32)
    for s in range(Hh - 1, -1, -1):
        Gm[:, s] = qf[s]
        k = kf[s]; a = laf[s].exp()
        Gm = a[:, None, None] * (Gm - bf[s][:, None, None] * k[:, None, :] * (Gm * k[:, None, :]).sum(-1, keepdim=True))
    return Gm


def decay_reads(rf, laf):
    """reads transported by scalar decay only: g_s = (prod_{u=1..s} a_u) r_s; rf [H, n, K], laf [H, n] -> [n, H, K]
    (Mamba-2 exactly; for GDN = the erase-omitted Gramian of the review's cheap extra)"""
    cum = torch.cumsum(laf, 0)                       # [H, n]: sum_{u=1..s} log a_u
    return (rf * cum.exp()[..., None]).transpose(0, 1).contiguous()


def _eigh(M):
    """batched symmetric eigh; host LAPACK for CUDA batches (cuSOLVER loops per matrix: E-0185 profile)"""
    if M.is_cuda:
        lam, W = torch.linalg.eigh(M.cpu()); return lam.to(M.device), W.to(M.device)
    return torch.linalg.eigh(M)


def gram_eig(Gm):
    """Gm [n, H, K] (rows = read vectors) -> eigenvalues desc lam [n, H] and orthonormal read-space vectors U [n, K, H] (fp64; columns with
    lam <= 1e-10 lam_max are zero) of Omega = Gm^T Gm via the H x H Gram"""
    G = Gm.double(); M = G @ G.transpose(-1, -2)
    lam, W = _eigh((M + M.transpose(-1, -2)) / 2)
    lam = lam.flip(-1).clamp_min(0); W = W.flip(-1)
    ok = lam > 1e-10 * lam[:, :1].clamp_min(1e-300)
    U = G.transpose(-1, -2) @ W / lam.clamp_min(1e-300).sqrt()[:, None, :]
    U = U * ok[:, None, :]
    return lam, U, ok


def rank_frac(lam, frac=0.8):
    c = torch.cumsum(lam, -1); tot = c[..., -1:].clamp_min(1e-300)
    return ((c / tot) < frac - 1e-12).sum(-1) + 1


def null_basis(U, ok, r, gen):
    """r orthonormal directions orthogonal to span(U[:, :, ok]) (unread within the horizon): U [n, K, H]"""
    n, K, _ = U.shape
    Z = torch.randn(n, K, r, generator=gen, device=U.device, dtype=torch.float64)
    for _ in range(2): Z = Z - U @ (U.transpose(-1, -2) @ Z)
    Q = cholqr(Z)
    for _ in range(1): Q = Q - U @ (U.transpose(-1, -2) @ Q); Q = cholqr(Q)
    return Q.float()


def rand_basis(n, K, r, gen, dev):
    return cholqr(torch.randn(n, K, r, generator=gen, device=dev, dtype=torch.float64)).float()


FRAC = False       # addendum B2: scale the boundary column so the removed energy equals the target exactly (run186 --frac_match)


def matched_removal(E, B, target, perm):
    """hook185.matched_removal for general sizes: orthogonal projection of E [b, H, K, V] onto span{b_1 c_1^T, .., b_{k-1} c_{k-1}^T,
    b_k (c_k on a column prefix of perm)} with ||dE||^2 ~= target [b, H]; B [b|1, H, K, m] ordered basis. Returns dE, attained [b, H]."""
    Vd = E.shape[-1]
    c = B.transpose(-1, -2) @ E                                   # [b, H, m, V]
    ce = (c * c).sum(-1); cum = torch.cumsum(ce, -1)
    full = (cum <= target[..., None])
    kk = full.sum(-1).clamp(max=B.shape[-1] - 1)
    prev = torch.where(kk > 0, cum.gather(-1, (kk - 1).clamp_min(0)[..., None])[..., 0], torch.zeros_like(target))
    need = (target - prev).clamp_min(0)
    cp = c.gather(-2, kk[..., None, None].expand(*kk.shape, 1, Vd))[..., 0, :]
    cpp = cp[..., perm]; ccum = torch.cumsum(cpp * cpp, -1)
    ncol = (ccum < need[..., None]).sum(-1)
    lo = torch.where(ncol > 0, ccum.gather(-1, (ncol - 1).clamp_min(0)[..., None])[..., 0], torch.zeros_like(need))
    hi = ccum.gather(-1, ncol.clamp(max=Vd - 1)[..., None])[..., 0]
    take = torch.where((hi - need).abs() < (need - lo).abs(), ncol + 1, ncol)
    ar = torch.arange(Vd, device=E.device)
    if FRAC:
        f = ((need - lo) / (hi - lo).clamp_min(1e-30)).clamp(0, 1).sqrt()
        colmask_p = (ar < ncol[..., None]).float() + (ar == ncol[..., None]).float() * f[..., None]
    else:
        colmask_p = ar < take[..., None]
    colmask = torch.zeros_like(colmask_p); colmask[..., perm] = colmask_p
    w = full.float()[..., None].expand_as(c).clone()
    idx = torch.arange(B.shape[-1], device=E.device)
    part = (idx == kk[..., None]) & ~(full.gather(-1, kk[..., None]))
    w = torch.where(part[..., None], colmask[..., None, :].float().expand_as(c), w)
    cw = c * w
    return B @ cw, (cw * cw).sum((-2, -1))


def proj_energy(E, B):
    c = B.transpose(-1, -2) @ E; return (c * c).sum((-2, -1))


def gdn_apply_A(D, k, la, be):
    """A D = a (D - beta k (k^T D)); D [b, H, K, V], k [b, H, K], la/be [b, H]"""
    t = torch.einsum('bhk,bhkv->bhv', k, D)
    return la.exp()[..., None, None] * (D - be[..., None, None] * k[..., :, None] * t[..., None, :])


# ------------------------------------------------------------------ the hook
class Hook:
    """modes: 'native' (call the original HF function: parity reference), 'off' (own path, no quantisation), 'prefix' / 'record' (one R0 row,
    quantised, reads recorded when rec is on), 'arms' (rows = list of kinds; window writes n0 .. n0+W-1 get removals)."""

    def __init__(s, arch, layers, H, Kr, Vd, dev, G=1, Hk=None, bits=4):
        s.arch, s.layers, s.H, s.Kr, s.Vd, s.dev, s.G, s.Hk, s.bits = arch, list(layers), H, Kr, Vd, dev, G, Hk or H, bits
        s.j_of = {l: j for j, l in enumerate(s.layers)}; s.NL = len(s.layers)
        s.r = Kr // RANKFRAC; s.rho = s.r / Kr
        s.mode = 'off'; s.cur = None; s.n = 0; s.rec_on = False; s.rec = {}; s.orig = None
        s.rows = None; s.n0 = None; s.W = None; s.D = {}; s.B = None; s.stats = {}; s.expA = None; s.expA_every = 4; s.seed = 0
        s.calls = 0; s.capture = False; s.last_o = {}; s.probe = False; s._write = None; s._la = None
        s.accum = None; s._qkab = None          # addendum C (run186 --accum): accum186.Accum, None = off
        s.codec = 'rtn'; s.hx = None; s._hxQ = None        # addendum B: codec 'hx' = E-0185 deployed codec (codec186.HX), GDN only

    # ----- bookkeeping
    def set_mode(s, mode, rows=None):
        s.mode = mode; s.rows = rows
        if mode == 'arms':
            s.D = {}; s.stats = {k: torch.zeros(s.NL, 9, dtype=torch.float64, device=s.dev) for k in rows}
            s.expA = torch.zeros(s.NL, s.H, len(EXPA_KEYS), dtype=torch.float64, device=s.dev)
            s.unc = torch.zeros(s.NL, len(UNC_KEYS), dtype=torch.float64, device=s.dev)
            s.ser = {}
            s.pst = torch.zeros(s.NL, s.H, len(PROBE_KEYS), dtype=torch.float64, device=s.dev)

    def end_step(s): s.n += 1

    def in_window(s): return s.mode == 'arms' and s.n0 is not None and s.n0 <= s.n < s.n0 + s.W

    def _record(s, j, **kw):
        if not s.rec_on: return
        d = s.rec.setdefault(s.n, {})
        d[j] = {k: v.detach().float().clone() for k, v in kw.items()}

    def rec_stack(s, key, steps):
        """[len(steps), NL, ...] from the record"""
        return torch.stack([torch.stack([s.rec[t][j][key][0] for j in range(s.NL)]) for t in steps])

    # ----- per-step oracle / causal bases (window writes), all layers at once
    def begin_step(s):
        s.B = None
        if not s.in_window() or s.probe: return
        n = s.n; fut = list(range(n + 1, n + 1 + HOR)); past = list(range(n - RING + 1, n + 1))
        assert all(t in s.rec for t in fut + past), ('record does not cover', n)
        NL, H, Kr = s.NL, s.H, s.Kr
        if s.arch == 'gdn':
            q = s.rec_stack('q', fut); k = s.rec_stack('k', fut); la = s.rec_stack('la', fut); be = s.rec_stack('b', fut)   # [HOR, NL, H, K]
            rep = H // s.Hk
            q = q.repeat_interleave(rep, 2) if q.shape[2] != H else q; k = k.repeat_interleave(rep, 2) if k.shape[2] != H else k
            Gm = gdn_reads(q.reshape(HOR, NL * H, Kr), k.reshape(HOR, NL * H, Kr), la.reshape(HOR, NL * H), be.reshape(HOR, NL * H))
            Gn = decay_reads(q.reshape(HOR, NL * H, Kr), la.reshape(HOR, NL * H))          # erase omitted (descriptive only)
            rp = s.rec_stack('q', past); wp = s.rec_stack('k', past)
            rp = rp.repeat_interleave(rep, 2) if rp.shape[2] != H else rp; wp = wp.repeat_interleave(rep, 2) if wp.shape[2] != H else wp
        else:
            C = s.rec_stack('C', fut); la = s.rec_stack('la', fut)                          # [HOR, NL, G, N], [HOR, NL, H]
            grp = torch.arange(H, device=s.dev) // (H // s.G)
            Ch = C[:, :, grp]                                                                 # head -> its group's C
            Gm = decay_reads(Ch.reshape(HOR, NL * H, Kr), la.reshape(HOR, NL * H)); Gn = Gm
            rp = s.rec_stack('C', past)[:, :, grp]; wp = s.rec_stack('Bv', past)[:, :, grp]
        lam, U, ok = gram_eig(Gm)
        g = torch.Generator(device=s.dev); g.manual_seed(int(s.seed) * 100003 + n)
        r = s.r
        X = U[..., :r].float()
        Xw = null_basis(U, ok, r, g)
        R = rand_basis(NL * H, Kr, r, g, s.dev)
        r80 = rank_frac(lam)
        amask = (torch.arange(U.shape[-1], device=s.dev) < r80[:, None]).float()
        Xa = (U.float() * amask[:, None, :])
        # causal V: top-r of the last RING raw reads (queries up to n)
        lamV, UV, _ = gram_eig(rp.reshape(RING, NL * H, Kr).transpose(0, 1))
        Vb = UV[..., :r].float()
        sh = lambda t: t.reshape(NL, H, *t.shape[1:])
        s.B = dict(G=sh(Gm), X=sh(X), Xw=sh(Xw), R=sh(R), Xa=sh(Xa), V=sh(Vb), r80=sh(r80), lam=sh(lam.float()))
        if (n - s.n0) % s.expA_every == 0:
            lamn, _, _ = gram_eig(Gn)
            _, UW, okW = gram_eig(wp.reshape(RING, NL * H, Kr).transpose(0, 1))
            s.B.update(Gn=sh(Gn), r80n=sh(rank_frac(lamn)), lamn=sh(lamn.float()), UW=sh(UW.float()), rW=sh(okW.sum(-1)), la_mean=sh(la.reshape(HOR, NL * H).mean(0)))
        s.perm = torch.randperm(s.Vd, generator=g, device=s.dev)

    # ----- the per-layer state step (common layout), shared by both architectures
    def _store(s, j, Sp, applyA, readvec):
        """Sp: exact pre-store state of the codec path [b, H, Kr, Vd] (fp32, common layout); applyA(D) = A_t D for each row;
        returns (S_eff for the read, stored codec state)"""
        mode = s.mode
        if mode in ('off',): return Sp, Sp
        if mode in ('prefix', 'record'):
            if s.codec == 'hx':
                if mode == 'prefix': assert not s.bits, 'codec hx needs an exact pre-window history (--prefix_bits 0)'; return Sp, Sp
                return Sp, s._hxQ
            return Sp, rtn(Sp, s.bits)
        # arms
        b = Sp.shape[0]; rows = s.rows; win = s.in_window()
        D = s.D.get(j)
        if D is not None:
            AD = applyA(D); Seff = Sp + AD
        else:
            AD = None; Seff = Sp
        quant = [not (k == 'EX' and s.n >= s.n0) for k in rows]
        Q = s._hxQ if s.codec == 'hx' else rtn(Sp, s.bits)
        if not all(quant):
            qm = torch.tensor(quant, device=Sp.device)[:, None, None, None]; Q = torch.where(qm, Q, Sp)
            if s.codec == 'hx': s.hx.set_exact(j, ~qm[:, 0, 0, 0], Sp)
        if s.accum is not None: s.accum.read(j, s.n, *s._qkab)
        if not win: return Seff, Q
        E = Q - Sp
        if s.probe:     # swamping / stagnation probe (R0 row only; frozen definitions in log.md)
            i = rows.index('R0'); Wr = s._write[i]; step = ((Sp[i].amax(-1, keepdim=True) - Sp[i].amin(-1, keepdim=True)) / float(2 ** s.bits - 1)).clamp_min(1e-30)
            ratio = (Wr.abs() / step).reshape(s.H, -1)
            e2h = (E[i] * E[i]).sum((-2, -1)); a = s._la[i].exp()
            st = torch.stack([torch.ones_like(e2h), ratio.median(-1).values, a, e2h, (ratio < 0.5).float().mean(-1), (Wr * Wr).sum((-2, -1)), step.mean((-2, -1)),
                              (E[i].sum(-1).pow(2).sum(-1) / (E[i].shape[-1] * e2h.clamp_min(1e-30))), (Sp[i] * Sp[i]).sum((-2, -1))], -1)
            s.pst[j] += st.double()
            s.ser.setdefault(s.n, [0.0, 0.0]); s.ser[s.n][0] += float(e2h.sum()); s.ser[s.n][1] += float((Sp[i] * Sp[i]).sum())
            return Seff, Q
        Bj = {k: s.B[k][j] for k in ('X', 'Xw', 'R', 'Xa', 'V', 'G')}
        e2 = (E * E).sum((-2, -1))                                       # [b, H]
        ix = {k: i for i, k in enumerate(rows)}
        T = None
        for k in ARMS_MATCHED:
            if k in ix:
                i = ix[k]; t_ = torch.minimum(s.rho * e2[i], proj_energy(E[i], Bj[k]))
                T = t_ if T is None else torch.minimum(T, t_)
        dE = torch.zeros_like(E); tgt = torch.zeros_like(e2)
        for k, i in ix.items():
            if k == 'F': dE[i] = E[i]; tgt[i] = e2[i]
            elif k in ('X', 'R', 'Xw', 'V'):
                d_, _ = matched_removal(E[i:i + 1], Bj[k][None], T[None], s.perm); dE[i] = d_[0]; tgt[i] = T
            elif k == 'Xa':
                Ua = Bj['Xa']; dE[i] = Ua @ (Ua.transpose(-1, -2) @ E[i]); tgt[i] = (dE[i] * dE[i]).sum((-2, -1))
        # stats: e2, target, removed, read energy of E, of dE, of E - dE (recorded R0 future reads), shortfall heads, heads
        Gj = Bj['G']                                                    # [H, HOR, Kr]
        rd = lambda Z: torch.einsum('hsk,bhkv->bhsv', Gj, Z).pow(2).sum((-2, -1))
        rE, rdE, rRem = rd(E), rd(dE), rd(E - dE)
        rem = (dE * dE).sum((-2, -1))
        for k, i in ix.items():
            st = s.stats[k][j]
            st += torch.stack([e2[i].sum(), tgt[i].sum(), rem[i].sum(), rE[i].sum(), rdE[i].sum(), rRem[i].sum(),
                               (rem[i] < 0.98 * tgt[i]).sum(), torch.tensor(float(s.H), device=Sp.device), torch.tensor(1.0, device=Sp.device)]).double()
        if (s.n - s.n0) % s.expA_every == 0 and 'R0' in ix: s._expA(j, E[ix['R0']], Sp[ix['R0']], Gj)
        if 'R0' in ix:      # review v2: UNTRUNCATED fixed-rank projections of the R0 residual (descriptive; rank vs energy cap separable)
            E0 = E[ix['R0']]; un = [e2[ix['R0']].sum(), rE[ix['R0']].sum()]
            for kb in ('X', 'R', 'Xw'):
                P0 = Bj[kb] @ (Bj[kb].transpose(-1, -2) @ E0)
                un += [(P0 * P0).sum(), rd((E0 - P0)[None])[0].sum()]
            s.unc[j] += torch.stack(un).double()
        if s.accum is not None: s.accum.write(j, E, dE, Bj, s.rho, s.perm)
        # D update (rows with a removal arm)
        newD = (AD if AD is not None else torch.zeros_like(Sp)) - dE
        keep = torch.tensor([k in ARMS_D for k in rows], device=Sp.device)[:, None, None, None]
        s.D[j] = torch.where(keep, newD, torch.zeros_like(newD))
        return Seff, Q

    def _expA(s, j, E, Sp, Gj):
        """descriptive Exp A at sampled window writes (R0 row): per head"""
        B = s.B; r = s.r; Kr = s.Kr
        lam = B['lam'][j]; tr = lam.sum(-1).clamp_min(1e-30)
        e2 = (E * E).sum((-2, -1)).clamp_min(1e-30)
        X = B['X'][j]; Vb = B['V'][j]
        evr = proj_energy(E, X) / e2
        rE = torch.einsum('hsk,hkv->hsv', Gj, E).pow(2).sum((-2, -1))
        align = rE / (e2 * tr / Kr)
        Gn = B['Gn'][j]; trn = B['lamn'][j].sum(-1).clamp_min(1e-30)
        rEn = torch.einsum('hsk,hkv->hsv', Gn, E).pow(2).sum((-2, -1))
        alignn = rEn / (e2 * trn / Kr)
        UW = B['UW'][j]; rW = B['rW'][j].float().clamp_min(1)
        rho_k = proj_energy(E, UW) / e2 / (rW / Kr)
        Sd = Sp.double(); _, Ws = _eigh(Sd @ Sd.transpose(-1, -2)); Us = Ws.flip(-1)[..., :r].float()   # top-r left singular (read-axis) vectors of the state
        ovS = (Us.transpose(-1, -2) @ X).pow(2).sum((-2, -1)) / r
        ovV = (Vb.transpose(-1, -2) @ X).pow(2).sum((-2, -1)) / r
        top1 = lam[:, 0] / tr
        vals = torch.stack([torch.ones_like(e2), B['r80'][j].float(), B['r80n'][j].float(), evr, align, alignn, rho_k, ovS, ovV,
                            B['la_mean'][j], top1, rE, e2], -1)
        s.expA[j] += vals.double()

    # ----- architecture adapters
    def gdn_step(s, query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kw):
        if s.mode == 'native': return s.orig(query, key, value, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state,
                                             use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
        s.calls += 1
        j = s.j_of[s.cur]
        initial_dtype = query.dtype
        b, L, nk, K = key.shape; nv, V = value.shape[-2:]
        assert L == 1 and initial_state is not None
        if nk != nv:
            query = query.repeat_interleave(nv // nk, dim=2); key = key.repeat_interleave(nv // nk, dim=2)
        query, key, value, beta, decay = [x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format) for x in (query, key, value, beta, g)]
        if use_qk_l2norm_in_kernel:
            inv = torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6); query = query * inv
            inv = torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6); key = key * inv
        query = query / (query.shape[-1] ** 0.5)
        S = initial_state.to(value)
        q_t, k_t, v_t = query[:, :, 0], key[:, :, 0], value[:, :, 0]
        decay_t = decay[:, :, 0].exp()[..., None, None]
        S = S * decay_t
        beta_t = beta[:, :, 0].unsqueeze(-1)
        kv_mem = (S * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        S = S + k_t.unsqueeze(-1) * delta.unsqueeze(-2)                                  # S'_t (codec path), [b, H, K, V]
        la_t, be_t = decay[:, :, 0], beta[:, :, 0]
        s._record(j, q=q_t, k=k_t, la=la_t, b=be_t)
        s._write = k_t.unsqueeze(-1) * delta.unsqueeze(-2); s._la = la_t
        if s.accum is not None: s._qkab = (q_t, k_t, la_t, be_t)
        if s.codec == 'hx' and s.mode in ('record', 'arms'):          # deployed write from the hook-held O + PW queue (codec186.HX)
            if j not in s.hx.st: s.hx.init(j, initial_state.to(torch.float32))
            s._hxQ = s.hx.write(j, k_t, v_t, la_t.exp(), be_t, s.n + 1)
        Seff, St = s._store(j, S, lambda D: gdn_apply_A(D, k_t, la_t, be_t), q_t)
        out = (Seff * q_t.unsqueeze(-1)).sum(dim=-2)
        if s.capture: s.last_o[j] = out.detach().clone()
        core = out[:, :, None].transpose(1, 2).contiguous().to(initial_dtype)
        return core, (St if output_final_state else None)

    def mamba_step(s, state, hidden_states, dt, A, B, C, D=None, dt_bias=None, dt_softplus=False, z=None, **kw):
        if s.mode == 'native': return s.orig(state, hidden_states, dt, A, B, C, D, dt_bias=dt_bias, dt_softplus=dt_softplus, z=z, **kw)
        assert s.codec == 'rtn', 'codec hx is GDN-only (Mamba-2 layout: see prereg addendum B design note)'
        s.calls += 1
        import torch.nn.functional as F
        j = s.j_of[s.cur]
        batch_size, num_heads, head_dim = hidden_states.shape
        num_groups = B.shape[1]; state_size = B.shape[-1]
        if dt_bias is not None: dt = dt + dt_bias.to(dt.dtype)
        if dt_softplus: dt = F.softplus(dt)
        dt = dt[..., None]
        dA = torch.exp(dt.float() * A.float()).to(device=state.device)                     # [b, H, P, N]
        Bv = B
        B = B.reshape(batch_size, num_groups, 1, state_size)
        B = B.expand(batch_size, num_groups, num_heads // num_groups, state_size).contiguous()
        B = B.reshape(batch_size, num_heads, 1, state_size)
        dB = dt * B
        dBx = (dB * hidden_states[..., None]).to(device=state.device)
        ssm = state * dA + dBx                                                             # S'_t (codec path), HF layout [b, H, P, N]
        la_t = (dt.float() * A.float())[..., 0, 0]                                         # log a [b, H] (A, dt constant over P, N)
        s._record(j, C=C.float(), Bv=Bv.float(), la=la_t)
        s._write = dBx.transpose(-1, -2); s._la = la_t
        Seff_c, St_c = s._store(j, ssm.transpose(-1, -2), lambda Dc: dA[..., :1, :1] * Dc, None)
        Seff = Seff_c.transpose(-1, -2); St = St_c.transpose(-1, -2)
        state.copy_(St.to(state.dtype))
        Cr = C.reshape(batch_size, num_groups, 1, state_size)
        Cr = Cr.expand(batch_size, num_groups, num_heads // num_groups, state_size).contiguous()
        Cr = Cr.reshape(batch_size, num_heads, state_size)
        ssm_r = Seff.to(device=Cr.device, dtype=Cr.dtype)
        out = torch.bmm(ssm_r.reshape(batch_size * num_heads, head_dim, state_size), Cr.view(batch_size * num_heads, state_size, 1))
        out = out.view(batch_size, num_heads, head_dim)
        if s.capture: s.last_o[j] = out.detach().float().clone()
        if D is not None: out = (out + hidden_states * D).to(out.dtype)
        if z is not None: out = out * F.silu(z)
        return out.to(hidden_states.dtype)


EXPA_KEYS = ['n', 'r80', 'r80_noerase', 'ev_r', 'align', 'align_noerase', 'rho_k', 'ovS', 'ovV', 'loga_mean', 'top1', 'readE', 'e2']
PROBE_KEYS = ['n', 'r_med', 'a', 'e2', 'frac_below_half', 'w2', 'step', 'row_bias', 's2']
UNC_KEYS = ['e2', 'readE', 'rem_Xu', 'readrem_Xu', 'rem_Ru', 'readrem_Ru', 'rem_Xwu', 'readrem_Xwu']
STAT_KEYS = ['e2', 'target', 'removed', 'readE', 'read_dE', 'read_rem', 'shortfall_heads', 'heads', 'writes']


# ------------------------------------------------------------------ model glue
def mixers(model):
    out = []
    for _, m in model.named_modules():
        tn = type(m).__name__
        if tn == 'Qwen3_5GatedDeltaNet': out.append(('gdn', m))
        elif tn in ('GraniteMoeHybridMambaLayer', 'NemotronHMamba2Mixer'): out.append(('mamba', m))
    return out


def install(model, dev, bits=4):
    import importlib
    mx = mixers(model); assert mx, 'no recurrent mixers'
    arch = mx[0][0]; mods = sorted([m for _, m in mx], key=lambda m: m.layer_idx)
    m0 = mods[0]
    if arch == 'gdn':
        hk = Hook('gdn', [m.layer_idx for m in mods], m0.num_v_heads, m0.head_k_dim, m0.head_v_dim, dev, Hk=m0.num_k_heads, bits=bits)
        mod = importlib.import_module(type(m0).__module__); hk.orig = mod.torch_recurrent_gated_delta_rule; mod.torch_recurrent_gated_delta_rule = hk.gdn_step
    else:
        hk = Hook('mamba', [m.layer_idx for m in mods], m0.num_heads, m0.ssm_state_size, m0.head_dim, dev, G=m0.n_groups, bits=bits)
        mod = importlib.import_module(type(m0).__module__); hk.orig = mod.mamba2_selective_state_update; mod.mamba2_selective_state_update = hk.mamba_step
    hk.module = mod
    for m in mods:
        m.register_forward_pre_hook(lambda mod_, args, kwargs=None, _l=m.layer_idx: setattr(hk, 'cur', _l), with_kwargs=False)
    return hk


def rec_states(cache, hk):
    """the cache's recurrent state tensors of the hooked layers (in layer order)"""
    return [cache.layers[l].recurrent_states[0] for l in hk.layers]


def quantise_cache(cache, hk, bits):
    for st in rec_states(cache, hk):
        if hk.arch == 'gdn': st.copy_(rtn(st.float(), bits).to(st.dtype))
        else: st.copy_(rtn(st.float().transpose(-1, -2), bits).transpose(-1, -2).to(st.dtype))
