"""E-0188 lib188: pure math for the stage-1 arms (CPU-testable, no engine imports).
Layout (as hook185 / gdn126s): a head's state S is [K, V] (rows = key index, columns = value index); read o = S^T q (contracts K);
transition A = a (I - beta k k^T) acts on the ROWS (K side); write beta k v^T. Residual E [.., K, V].
"""
import torch

K = V = 128


def proj(B, E):
    """orthogonal projection of E [.., K, V] onto the column span of the orthonormal B [.., K, r] (K side)"""
    return B @ (B.transpose(-1, -2) @ E)


def _chol(G, sink=None):
    """Cholesky factor. sink None: torch.linalg.cholesky (raises at once; on CUDA its error check is a host sync). sink = list: cholesky_ex
    (the same factorisation kernel, bitwise the same factor) with the info tensor appended to sink and checked later in one sync
    (check_sink). v2 speed fix: the v1 hook paid one host sync per Cholesky (688 per layer-step in the CAL job)."""
    if sink is None: return torch.linalg.cholesky(G)
    L, info = torch.linalg.cholesky_ex(G); sink.append(info.reshape(-1)); return L


def check_sink(sink, flag=None):
    """reduce a sink of Cholesky infos to one device bool (no sync); returns the running flag (or None)"""
    if sink:
        f = torch.cat(sink).ne(0).any(); sink.clear(); flag = f if flag is None else flag | f
    return flag


def cholqr(Y, passes=3, sink=None):
    """= hook185.cholqr arithmetic (shifted Cholesky-QR then plain passes), Cholesky through _chol"""
    Y = Y.double(); Km, m = Y.shape[-2], Y.shape[-1]
    for p_ in range(passes):
        G = Y.transpose(-1, -2) @ Y
        if p_ == 0:
            sh = 11 * (Km * m + m * (m + 1)) * 1.1e-16 * G.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-300)
            G = G + sh[..., None, None] * torch.eye(m, dtype=G.dtype, device=G.device)
        L = _chol(G, sink)
        Y = torch.linalg.solve_triangular(L, Y.transpose(-1, -2), upper=False).transpose(-1, -2)
    return Y


def rand_basis(n, H, m, gen, dev, sink=None):
    """= hook185.rand_basis (exclude=None, GPU_BASES): random orthonormal K x m basis per (row, head) by CholQR3; same draws, fp32 out"""
    G = torch.randn(n, H, K, m, generator=gen, device=dev, dtype=torch.float64)
    return cholqr(G, sink=sink).float()


class EigBatch:
    """top-r eigenvectors of many symmetric PSD [B, n, n] problems solved in ONE batched block subspace iteration (v2 speed fix).
    add() draws the start block from its generator AT ONCE (the same torch.randn call, size and order as v1's top_eig_sub, so every
    generator stream - and every later draw from it, e.g. the random bases - is unchanged); run() iterates all queued problems together
    (hook185.top_eig_sub arithmetic: shift mu = 1e-6 tr / n, iters x CholQR2(M Y), Rayleigh-Ritz eigh, fp32 rounding of the result);
    get() returns [B, n, r] fp64. exact (CPU tests) or n <= r + over: LAPACK eigh per problem as v1 (no draw)."""
    def __init__(s, exact=False, sink=None): s.exact, s.sink, s.q, s.res = exact, sink, [], None

    def add(s, M, r, gen=None, iters=20, over=8):
        M = M.double()
        if s.exact or M.shape[-1] <= r + over:
            s.q.append(('x', M, r, None, None)); return len(s.q) - 1
        B, Kk = M.shape[0], M.shape[-1]
        mu = 1e-6 * M.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-300) / Kk
        Ms = M + mu[:, None, None] * torch.eye(Kk, dtype=M.dtype, device=M.device)
        Y = torch.randn(B, Kk, r + over, dtype=torch.float64, device=M.device, generator=gen)
        s.q.append(('s', Ms, r, Y, iters)); return len(s.q) - 1

    def run(s):
        s.res = [None] * len(s.q); grp = {}
        for i, (t, M, r, Y, it) in enumerate(s.q):
            if t == 'x':
                lam, W = torch.linalg.eigh(((M + M.transpose(-1, -2)) / 2).cpu()); s.res[i] = W.flip(-1)[..., :r].to(M.device)
            else: grp.setdefault((M.shape[-1], Y.shape[-1], it, M.device), []).append(i)
        for (n, w, it, dv), ids in grp.items():
            M = torch.cat([s.q[i][1] for i in ids]); Y = torch.cat([s.q[i][3] for i in ids])
            for _ in range(it): Y = cholqr(M @ Y, passes=2, sink=s.sink)
            T = Y.transpose(-1, -2) @ M @ Y; ev, W = torch.linalg.eigh((T + T.transpose(-1, -2)) / 2)
            Z = (Y @ W.flip(-1)).float().double(); o = 0
            for i in ids:
                b = s.q[i][1].shape[0]; s.res[i] = Z[o:o + b, :, :s.q[i][2]]; o += b
        return s

    def get(s, h): return s.res[h]


def topk_eig(M, r, exact=False, gen=None, iters=20, over=8, sink=None):
    """top-r eigenvectors of symmetric PSD M [B, n, n], descending (one-problem EigBatch; v1 arithmetic)"""
    eb = EigBatch(exact, sink); h = eb.add(M, r, gen, iters, over); return eb.run().get(h)


def qera_prep(E, Om, r, ridge=1e-6, eb=None, gen=None, iters=20):
    """first half of qera: Om' = sym(Om) + ridge tr/K I = L L^T, M = L^T E, queue SVD_r(M) (top-r eigvecs of M M^T) in eb"""
    E = E.double(); Om = Om.double(); Kk = Om.shape[-1]
    tr = Om.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-300)
    Om = (Om + Om.transpose(-1, -2)) / 2 + (ridge * tr / Kk)[..., None, None] * torch.eye(Kk, dtype=Om.dtype, device=Om.device)
    L = _chol(Om, eb.sink)
    M = L.transpose(-1, -2) @ E                                         # L^T E
    return (L, M, eb.add(M @ M.transpose(-1, -2), r, gen, iters))


def qera_finish(pr, eb):
    L, M, h = pr; U = eb.get(h)                                         # top-r left singular vectors of L^T E
    C = U.transpose(-1, -2) @ M                                         # [B, r, V]
    P = torch.linalg.solve_triangular(L.transpose(-1, -2), U, upper=True)          # L^-T U
    return P @ C, (P, C)


def qera(E, Om, r, ridge=1e-6, exact=False, gen=None, iters=20, sink=None):
    """rank-r minimiser of tr((E - D)^T Om (E - D)) (QERA 2410.06040 Thm 1, any square root of Om): Om' = Om + ridge tr(Om)/K I = L L^T,
    D* = L^-T SVD_r(L^T E). E [B, K, V], Om [B, K, K] PSD. Returns D [B, K, V] (fp64) and the stored factors (P [B, K, r], C [B, r, V]),
    D = P C (2 r (K + V) numbers: the same storage as an orthogonal rank-r correction B, B^T E)."""
    eb = EigBatch(exact, sink); pr = qera_prep(E, Om, r, ridge, eb, gen, iters); return qera_finish(pr, eb.run())


def wnorm2(Om, Z):
    """tr(Z^T Om Z) per batch"""
    return ((Om.double() @ Z.double()) * Z.double()).sum((-2, -1))


def tracenorm(M):
    return M / M.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)[..., None, None]


def omega_bar(Cp, Opool, w):
    """Omega_bar = w0 Cp/tr + w1 Opool/tr + w2 I/K (w [.., 3] >= 0; NNLS weights fitted on calibration reads)"""
    Kk = Cp.shape[-1]; I = torch.eye(Kk, dtype=Cp.dtype, device=Cp.device)
    return w[..., 0, None, None] * tracenorm(Cp) + w[..., 1, None, None] * tracenorm(Opool) + w[..., 2, None, None] * I / Kk


def nnls_small(G, b):
    """min_w w^T G w - 2 b^T w, w >= 0, for a small p (exact: every active set; G [.., p, p] PSD, b [.., p]) -> w [.., p]"""
    p = G.shape[-1]; G = G.double(); b = b.double()
    best_w = torch.zeros_like(b); best_f = torch.zeros(b.shape[:-1], dtype=b.dtype, device=b.device)
    for mask in range(1, 2 ** p):
        idx = [i for i in range(p) if mask >> i & 1]
        Gs = G[..., idx, :][..., :, idx]; bs = b[..., idx]
        Gs = Gs + 1e-12 * Gs.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-300)[..., None, None] * torch.eye(len(idx), dtype=G.dtype, device=G.device)
        ws = torch.linalg.solve(Gs, bs[..., None])[..., 0]
        w = torch.zeros_like(b); w[..., idx] = ws
        f = (w[..., None, :] @ G @ w[..., :, None])[..., 0, 0] - 2 * (b * w).sum(-1)
        ok = (ws >= 0).all(-1) & (f < best_f)
        best_w = torch.where(ok[..., None], w, best_w); best_f = torch.where(ok, f, best_f)
    return best_w


def vmatched(E, U, target, permK):
    """value-side orthogonal projection of E [.., K, V] onto span{columns c_i u_i^T}, U [.., V, m] ordered, with removed energy ~= target
    (hook185.matched_removal on E^T: whole directions in order, the last one restricted to a random K-row prefix permK)"""
    import hook185 as H5
    dEt, att = H5.matched_removal(E.transpose(-1, -2).contiguous(), U, target, permK)
    return dEt.transpose(-1, -2), att


def vproj(E, U):
    """value-side projection E U U^T, U [.., V, m] orthonormal"""
    return (E @ U) @ U.transpose(-1, -2)


def sidecar_step(M, k, a, be, v, U):
    """exact value-side sidecar M = S U [.., K, m] through one GDN step: M <- a (I - be k k^T) M + be k (U^T v)^T
    (k [.., K] l2-normalised, a, be [..], v [.., V], U [.., V, m])"""
    t = (k[..., :, None] * M).sum(-2)                                    # k^T M [.., m]
    AM = a[..., None, None] * (M - be[..., None, None] * k[..., :, None] * t[..., None, :])
    vU = (v[..., None, :] @ U)[..., 0, :]                                # [.., m]
    return AM + be[..., None, None] * k[..., :, None] * vU[..., None, :]


def sidecar_corr(M, U, q, o):
    """read correction U (M^T q - U^T o) [.., V]: replaces the U-component of the read by the sidecar's"""
    mq = (M * q[..., :, None]).sum(-2)                                   # [.., m]
    uo = (o[..., None, :] @ U)[..., 0, :]
    return (U @ (mq - uo)[..., :, None])[..., 0]


def q8(M, cdim=-2):
    """realisable 8-bit sidecar storage: symmetric RTN int8, one fp16 scale per column (reduction over K = dim cdim); returns the
    dequantised tensor. Bytes per head: K m (int8) + 2 m (fp16 scales)."""
    s = (M.abs().amax(cdim, keepdim=True) / 127.0).half().float()
    safe = torch.where(s > 0, s, torch.ones_like(s))
    return torch.where(s > 0, torch.round(M / safe).clamp(-127, 127) * safe, torch.zeros_like(M))


def sidecar_bytes(m, Kk=K): return Kk * m + 2 * m


def h3_corr(kind, z, c, gamma=None):
    """H3 read-time corrections [.., V]: z = (A O_prev)^T q (historical codec read, no PW / current write), c = (A D^F)^T q (full-removal
    shadow read). 'H3g' / 'H3pool': gamma z (frozen per head / pooled); 'H3par': parallel component of c on z (oracle); 'H3perp': c - par."""
    if kind in ('H3g', 'H3pool'): return gamma[..., None] * z
    zz = (z * z).sum(-1, keepdim=True)
    par = torch.where(zz > 0, (z * c).sum(-1, keepdim=True) / zz.clamp_min(1e-30), torch.zeros_like(zz)) * z
    if kind == 'H3par': return par
    if kind == 'H3perp': return c - par
    raise ValueError(kind)


def vscale_opt(ge_gd, gd2):
    """s* = argmax_s g(s), g(s) = 2 s <GE, GD> - s^2 ||GD||^2 (aggregated signed cross terms) = (a + b) / (2 a) in the review's notation"""
    return ge_gd / gd2
