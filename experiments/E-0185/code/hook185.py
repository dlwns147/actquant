"""E-0185 hook185 (v2, after review v1): per-write residual instrumentation (Exp 0), matched-energy residual removal with causal and
ORACLE directions (Exp 1), and recording of the read inputs (q, k, a, beta) for the oracle, inside the br184q quad engine.

Engine facts (codeq/gdn126s._sts, E-0184): per step and (row, head) the kernel decodes the stored O (2-bit: subtractive quad decode, phase
TT - 1), forms S = O + sum_j p_j v_j^T (8 fp8 PW terms) and st = a S + k delta^T, reads o = st^T q (FQ form a S^T q + delta (k.q): the
same linear map of S), then writes O' = a (I - beta k k^T) O + R0 v0^T and encodes it. Residual of write t: E_t = dec(Q(O'_t)) - O'_t,
O'_t read from the kernel scratch X (CHK = 1 on the S-plan launch; other classes write X with RC = 0). First consumer: step t+1 through
A_{t+1}: delta o_{t+1} = E_t^T r_{t+1}, r = a (I - beta k k^T) q (q, k l2-normalised, q scaled by K^-1/2). A later read at step s sees
(A_s ... A_{t+1} E_t)^T q_s = E_t^T g_{t,s},  g_{t,s} = A_{t+1} ... A_s q_s  (A symmetric).

Removal channel (Exp 1): S_arm = S_codec + D, D fp32 outside the codec: per step D <- A_t D, o_t += (A_t D_{t-1})^T q_t; at window writes
D <- D - dE_t.  dE_t = an ORTHOGONAL PROJECTION of E_t (so removed energy + remaining energy = ||E_t||^2 exactly) onto a subspace built
from an ordered K-side basis B (greedy: whole directions b_i b_i^T E in order, the last one restricted to a random subset of V-columns) so
that ||dE||^2 = target = rho ||E_t||^2, rho = r / K (r = 8 fixed): every arm removes the same energy and leaves the same energy per write.
Bases (rank r for the read-subspace arms; a basis with too little energy removes what it has and the shortfall is recorded):
  V  causal: top-r left singular vectors of the head's last 64 queries (queries up to t only)
  O  causal-orthogonal: random orthonormal basis of the complement of the V subspace (K - r directions)
  R  random: random orthonormal basis of R^K
  X  ORACLE: top-r eigenvectors of Omega_t = sum_{s=t+1}^{t+H} g_{t,s} g_{t,s}^T from the RECORDED future reads of the same history
     (R0 forced record pass; H = 64) - forced rows only (diagnosis)
  Xw oracle weakly visible: bottom-r eigenvectors of Omega_t (least read)
  F  all of E (no matching; the ceiling of the channel);  G  no removal (D only from dinit / qdinit: gates)
IN-CODEC variant (cfg fold=True; review/coordinator decision C, the error-feedback family): the removed part dE_t is NOT carried in D but
folded into the NEXT write's pre-encode state and re-quantised by the real codec: X'_{t+1} = X_{t+1} - A_{t+1} dE_t, codes_{t+1} = Q(X'_{t+1})
(s.reenc: the engine's own fit_codes + packing, dither phase of this step). The read at t+1 still sees E_t. Kind Z = fold path with dE = 0
(control: every window write is re-encoded through the same path; its bytes vs the kernel's are counted).
"""
import os, math, torch

K = V = 128
RANKS = (4, 8, 16, 32)
NLAG = 32
GROUP = int(os.environ.get('E185_GROUP', '32'))
PROF = os.environ.get('E185_PROF', '0') == '1'
_PT = {}


class _T:
    """E185_PROF=1: wall time per hook section (cuda synchronised), printed at exit"""
    def __init__(s, name): s.name = name
    def __enter__(s):
        if PROF: torch.cuda.synchronize(); s.t = __import__('time').time()
    def __exit__(s, *a):
        if PROF: torch.cuda.synchronize(); _PT[s.name] = _PT.get(s.name, 0.0) + __import__('time').time() - s.t


if PROF:
    import atexit; atexit.register(lambda: print('[hook185 prof] ' + ' '.join(f'{k} {v:.1f}s' for k, v in sorted(_PT.items(), key=lambda z: -z[1])), flush=True))
CG_EPS = (0.01, 0.1)        # codec-gain perturbation sizes (relative to the head's state rms)
PSUB = int(os.environ.get('E185_PSUB', '8'))   # probe: the causal subspace (SVD) is refreshed at writes n % PSUB == 0 and the subspace reads
                                              # (resV / resR / rcap, vs vis2s) are taken at n % PSUB == 1 only (cost; e0probe smoke 0.16 steps/s at 16 rows)
SW = 16; HOR = 64            # Exp 0 oracle: a sampled write every SW steps, tracked over HOR future reads
SER_KEYS = ['a', 'bk2', 'live', 'has', 'e2', 'r2', 'vis2', 'visq2', 'iso', 'vis2s'] + [f'{p}{r}' for r in (4, 8, 16, 32) for p in ('resV', 'resR', 'rcap')] + ['e2w'] + [f'ev{r}' for r in (4, 8, 16, 32)]
# read-side keys (vis2, resV.., ...) refer to the PREVIOUS write's residual read by this step; write-side keys (e2w, ev<r>) to THIS write
PHI32 = 0x9E3779B9; M32 = 0xFFFFFFFF


# ------------------------------------------------------------------ pure math (CPU-testable)
def l2n(x): return x * (1.0 / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6))


def read_vec(q, k, a, be):
    """r = a (q - beta k (k.q)): q, k [..., K], a, be [...]"""
    return a[..., None] * (q - be[..., None] * k * (k * q).sum(-1, keepdim=True))


def apply_A(D, k, a, be):
    """A D = a (D - beta k (k^T D)): D [n, H, K, V], k [n, H, K], a, be [n, H]"""
    t = torch.einsum('nhk,nhkv->nhv', k, D)
    return a[..., None, None] * (D - be[..., None, None] * k[..., :, None] * t[..., None, :])


def AMA(M, k, a, be):
    """A M A for symmetric M [.., K, K], A = a (I - beta k k^T)"""
    Mk = (M @ k[..., None])[..., 0]; kMk = (k * Mk).sum(-1)
    bb = be[..., None, None]
    out = M - bb * (k[..., :, None] * Mk[..., None, :] + Mk[..., :, None] * k[..., None, :]) + (be ** 2 * kMk)[..., None, None] * (k[..., :, None] * k[..., None, :])
    return (a ** 2)[..., None, None] * out


def oracle_reads(qf, kf, af, bf):
    """the future read vectors g_s = A_1 ... A_s q_s, s = 1..H, as rows of Gm [n, H, K] (vector backward recursion: at s = H..1 put q_s in slot s,
    then apply A_s to every slot >= s; slots < s are still 0 and stay 0). O(H^2 K) per head instead of O(H K^3) for the A M A recursion."""
    Hh, n = qf.shape[0], qf.shape[1]; Gm = torch.zeros(n, Hh, K, device=qf.device, dtype=torch.float32)
    for s in range(Hh - 1, -1, -1):
        Gm[:, s] = qf[s].float()
        k = kf[s].float(); Gm = af[s].float()[:, None, None] * (Gm - bf[s].float()[:, None, None] * k[:, None, :] * (Gm * k[:, None, :]).sum(-1, keepdim=True))
    return Gm


def oracle_omega(qf, kf, af, bf):
    """Omega_t = sum_{s=1..H} g_s g_s^T, g_s = A_1 ... A_s q_s, from future reads ordered s = 1..H: qf, kf [H, n, K], af, bf [H, n] -> [n, K, K]"""
    Hh = qf.shape[0]; M = torch.zeros(qf.shape[1], K, K, device=qf.device, dtype=torch.float64)
    for s in range(Hh - 1, -1, -1):
        q = qf[s].double(); M = AMA(M + q[:, :, None] * q[:, None, :], kf[s].double(), af[s].double(), bf[s].double())
    return M


def read_out(D, q): return torch.einsum('nhk,nhkv->nhv', q, D)


GPU_BASES = os.environ.get('E185_GPU_BASES', '1') == '1'   # forced-row bases + random bases by batched GPU CholQR / subspace iteration
LINALG_CPU = os.environ.get('E185_LINALG_CPU', '1') == '1'   # batched SVD / QR of 128-row matrices: cuSOLVER loops per matrix (~ms each); LAPACK on the
                                                                # host is ~10x faster for these batches (smoke: 0.2 steps/s with GPU linalg)


def _svd(A, full=False):
    if LINALG_CPU and A.is_cuda:
        U, S, Vh = torch.linalg.svd(A.cpu(), full_matrices=full); return U.to(A.device), S.to(A.device), Vh.to(A.device)
    return torch.linalg.svd(A, full_matrices=full)


def _qr(A):
    if LINALG_CPU and A.is_cuda:
        Q, R = torch.linalg.qr(A.cpu()); return Q.to(A.device), R.to(A.device)
    return torch.linalg.qr(A)


def subspace(qbuf, r):
    """qbuf [n, Hk, Wq, K] -> U [n, Hk, K, r] (top-r left singular vectors of the K x Wq matrix, descending)"""
    U, S, _ = _svd(qbuf.transpose(-1, -2).double())
    return U[..., :r].float()


def cholqr(Y, passes=3):
    """orthonormal basis of the columns of Y [..., K, m] (fp64): shifted Cholesky-QR then plain passes; batched matmul + potrfBatched + trsm
    only (no per-matrix cuSOLVER / LAPACK loop). Near-rank-deficient Y: the shift keeps it defined; the extra columns span noise directions."""
    Y = Y.double(); Km, m = Y.shape[-2], Y.shape[-1]
    for p_ in range(passes):
        G = Y.transpose(-1, -2) @ Y
        if p_ == 0:
            sh = 11 * (Km * m + m * (m + 1)) * 1.1e-16 * G.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-300)
            G = G + sh[..., None, None] * torch.eye(m, dtype=G.dtype, device=G.device)
        L = torch.linalg.cholesky(G)
        Y = torch.linalg.solve_triangular(L, Y.transpose(-1, -2), upper=False).transpose(-1, -2)
    return Y


def top_eig_sub(M, r, iters=12, over=8, gen=None):
    """top-r eigenvectors of symmetric PSD M [B, K, K] (descending) by block subspace iteration + Rayleigh-Ritz (fp64, GPU-batched; the final
    (r + over)-size eigh is cuSOLVER's batched Jacobi). Tested against the exact eigenspace (T3)."""
    M = M.double(); B, Kk = M.shape[0], M.shape[-1]
    mu = 1e-6 * M.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-300) / Kk          # shift: same eigenvectors, M + mu I positive definite
    M = M + mu[:, None, None] * torch.eye(Kk, dtype=M.dtype, device=M.device)
    Y = torch.randn(B, Kk, r + over, dtype=torch.float64, device=M.device, generator=gen)
    for _ in range(iters): Y = cholqr(M @ Y, passes=2)
    T = Y.transpose(-1, -2) @ M @ Y; ev, W = torch.linalg.eigh((T + T.transpose(-1, -2)) / 2)
    return (Y @ W.flip(-1))[..., :r].float()


def rand_basis(n, H, m, gen, dev, exclude=None):
    """random orthonormal K x m basis per (row, head); exclude [n, H, K, r]: orthogonal to it"""
    G = torch.randn(n, H, K, m, generator=gen, device=dev, dtype=torch.float64)
    if exclude is not None:
        Ex = exclude.double(); G = G - Ex @ (Ex.transpose(-1, -2) @ G)
    Q = cholqr(G) if GPU_BASES else _qr(G)[0]
    if exclude is not None:
        Ex = exclude.double(); Q = Q - Ex @ (Ex.transpose(-1, -2) @ Q); Q = cholqr(Q) if GPU_BASES else _qr(Q)[0]
    return Q.float()


def matched_removal(E, B, target, perm):
    """orthogonal projection of E [n, H, K, V] onto span{b_1 c_1^T, ..., b_{k-1} c_{k-1}^T, b_k (c_k restricted to a column prefix of perm)}
    with ||dE||^2 ~= target [n, H] (greedy over the ordered basis B [n, H, K, m]; perm [V] random column order).
    Returns dE, attained energy [n, H]. If the basis has less energy than target, all of it is removed (shortfall)."""
    c = B.transpose(-1, -2) @ E                                   # [n, H, m, V]
    ce = (c * c).sum(-1); cum = torch.cumsum(ce, -1)             # [n, H, m]
    full = (cum <= target[..., None])                             # whole directions inside the target
    kk = full.sum(-1).clamp(max=B.shape[-1] - 1)                  # index of the partial direction
    prev = torch.where(kk > 0, cum.gather(-1, (kk - 1).clamp_min(0)[..., None])[..., 0], torch.zeros_like(target))
    need = (target - prev).clamp_min(0)
    cp = c.gather(2, kk[..., None, None].expand(*kk.shape, 1, c.shape[-1]))[..., 0, :]     # [n, H, V]
    cpp = cp[..., perm]; ccum = torch.cumsum(cpp * cpp, -1)
    ncol = (ccum < need[..., None]).sum(-1)                       # columns strictly below need, +1 reaches it
    lo = torch.where(ncol > 0, ccum.gather(-1, (ncol - 1).clamp_min(0)[..., None])[..., 0], torch.zeros_like(need))
    hi = ccum.gather(-1, ncol.clamp(max=V - 1)[..., None])[..., 0]
    take = torch.where((hi - need).abs() < (need - lo).abs(), ncol + 1, ncol)
    colmask_p = torch.arange(V, device=E.device)[None, None, :] < take[..., None]
    colmask = torch.zeros_like(colmask_p); colmask[..., perm] = colmask_p
    w = full.float()[..., None].expand_as(c).clone()
    idx = torch.arange(B.shape[-1], device=E.device)[None, None, :]
    part = (idx == kk[..., None]) & ~(full.gather(-1, kk[..., None]))   # partial direction only if it is not a full one
    w = torch.where(part[..., None], colmask[..., None, :].float().expand_as(c), w)
    cw = c * w
    dE = B @ cw
    return dE, (cw * cw).sum((-2, -1))


def removal_F(E): return E, (E * E).sum((-2, -1))


def quad_dither(t, psi):
    """E-0170 quad phase for per-row counts t [n] (int64), psi [K, V] -> [n, K, V] (dithlib170.dither_quad arithmetic)"""
    t = t.long()[:, None, None]
    P = (((t * t) & M32) * PHI32 & M32) + ((t * psi[None]) & M32)
    return ((P & M32) >> 8).float() * (2.0 ** -24) - 0.5


# ------------------------------------------------------------------ engine glue
_PSI = {}


def psi_of(j, h, dev):
    if (j, h, dev) not in _PSI:
        import dithlib170 as D
        _PSI[(j, h, dev)] = D.psi32(D.keys(j, torch.tensor([h]), K, V, dev))[0]
    return _PSI[(j, h, dev)]


def dec_O(L, d, ia, te, j, quad=True):
    """stored O of every head of rows ia as the NEXT step decodes it: [n, H, K, V] fp32 (2-bit: phase te = this step's encode count)."""
    import packed98 as P
    n = ia.numel(); out = torch.empty(n, L.H, K, V, device=ia.device)
    for h, (b, co, ao, nb, na) in enumerate(L.heads):
        if b == 32: out[:, h] = d['aux'][ia, ao:ao + na].contiguous().view(torch.float32).reshape(n, K, V); continue
        if b == 16: out[:, h] = d['aux'][ia, ao:ao + na].float().reshape(n, K, V); continue
        code = P.unpack_codes(d['codes'][ia, co:co + nb].reshape(n, K, -1), b).float()
        if b == 2:
            nr = K * V // 32
            rr = d['aux'][ia, ao:ao + nr].float().reshape(n, K, -1).repeat_interleave(32, -1); cc = d['aux'][ia, ao + nr:ao + na].float()[:, None, :]
            z = code * 2 - 3; s = rr * cc
            out[:, h] = s * (z - 2 * quad_dither(te, psi_of(j, h, ia.device))).clamp(-3, 3) if quad else s * z
        else:
            z = code - (2 ** (b - 1) - 1)
            out[:, h] = (d['aux'][ia, ao:ao + K].float()[:, :, None] * d['aux'][ia, ao + K:ao + na].float()[:, None, :]) * z
    return out


def gauss_D(seed, j, H, f32_layer):
    """N(0,1) * rms of the row-layer state [H, K, V] (CPU generator (seed, j))"""
    g = torch.Generator().manual_seed(int(seed) * 100 + j)
    return torch.randn(H, K, V, generator=g) * float(f32_layer.float().pow(2).mean().sqrt().cpu())


def gauss_v(seed, j, H, v_layer):
    """N(0,1) * rms of the newest PW value vectors [H, V] (CPU generator)"""
    g = torch.Generator().manual_seed(int(seed) * 100 + 50 + j)
    return torch.randn(H, V, generator=g) * float(v_layer.float().pow(2).mean().sqrt().cpu())


class Hook:
    def __init__(s, NL, H, Hk, dev, seed=185, rank=8):
        s.NL, s.H, s.Hk, s.REP, s.dev, s.seed, s.rank = NL, H, Hk, H // Hk, dev, seed, rank
        s.arms = {}; s.probe = []; s.record = {}; s.n = {}; s.live = set(); s.step_no = 0
        s.L = {}; s.P = {}; s.astats = {}; s.wq = 64; s._L = {}
        s.G = None; s.Gsc = None; s.Gn0 = 0; s.fut = {}; s.recs = {}; s.orec = {}; s._hbc = {}

    def add_arm(s, slot, cfg):
        s.arms[slot] = dict(cfg); s.astats[slot] = dict(writes=0, target=0.0, rem=0.0, e2=0.0, avail=0.0, shortfall_heads=0, heads=0)

    def add_probe(s, slot): s.probe.append(slot)

    def add_record(s, slot, n0): s.record[slot] = int(n0); s.recs[slot] = []

    def finalize(s, MF):
        for j in range(s.NL):
            rows = sorted(r for r, c in s.arms.items() if j in c['layers'])
            if rows:
                s.L[j] = dict(rows=torch.tensor(rows, device=s.dev), idx={r: i for i, r in enumerate(rows)}, D=torch.zeros(len(rows), s.H, K, V, device=s.dev),
                              qbuf=torch.zeros(len(rows), s.Hk, s.wq, K, device=s.dev), on=torch.zeros(len(rows), dtype=torch.bool),
                              fold=torch.tensor([bool(s.arms[r].get('fold')) for r in rows], dtype=torch.bool, device=s.dev))
            if s.probe:
                n = len(s.probe); assert s.wq >= max(RANKS)
                s.P[j] = dict(rows=torch.tensor(s.probe, device=s.dev), E=torch.zeros(n, s.H, K, V, device=s.dev), U=torch.zeros(n, s.Hk, K, max(RANKS), device=s.dev),
                              has=torch.zeros(n, dtype=torch.bool, device=s.dev), qbuf=torch.zeros(n, s.Hk, s.wq, K, device=s.dev), qn=torch.zeros(n, dtype=torch.long),
                              rbuf=torch.zeros(n, s.H, s.wq, K, device=s.dev), abuf=torch.zeros(n, s.H, s.wq, device=s.dev),
                              xr=torch.zeros(n, s.H, NLAG, V, device=s.dev), xn=torch.zeros(n, dtype=torch.long),
                              lag=torch.zeros(n, s.H, NLAG + 1, dtype=torch.float64, device=s.dev), lagc=torch.zeros(n, s.H, NLAG + 1, dtype=torch.float64, device=s.dev),
                              lagn=torch.zeros(n, s.H, NLAG + 1, dtype=torch.float64, device=s.dev), slots=[],
                              om=torch.zeros(s.H, K, dtype=torch.float64, device=s.dev), omn=torch.zeros((), dtype=torch.float64, device=s.dev))
                s.orec[j] = []
        s.ser = {j: [] for j in s.P}
        for r, c in s.arms.items():
            if c.get('fut') and c['fut'] not in s.fut:
                import numpy as np
                z = np.load(c['fut']); s.fut[c['fut']] = dict(n0=int(z['n0']), q=torch.tensor(z['q']).to(s.dev), k=torch.tensor(z['k']).to(s.dev),
                                                              a=torch.tensor(z['a']).to(s.dev), b=torch.tensor(z['b']).to(s.dev))   # [T, NL, Hk|H, (K)]
        s.need_half = any(c.get('kind') in ('XA', 'XB') for c in s.arms.values())
        s.active = bool(s.L) or bool(s.P) or bool(s.record)

    def load_sens(s, path_by_slot, n0):
        """Exp 0: G [S, steps, NL, H, V] per probe row (sens185.py, fp16), stacked [n_probe, S, steps, NL, H, V] on the GPU"""
        import numpy as np
        def ld(fn):
            z = np.load(fn)
            if 'G' in z.files: return torch.tensor(z['G']).half(), torch.ones(z['G'].shape[2])
            return torch.tensor(z['G16']), torch.tensor(z['sc']).float()             # sens185 storage: G = G16 * sc[layer] (fp16 range kept)
        gs = [ld(path_by_slot[r]) for r in s.probe]
        T = min(g.shape[1] for g, _ in gs); s.G = torch.stack([g[:, :T] for g, _ in gs]).to(s.dev); s.Gsc = torch.stack([c for _, c in gs]).to(s.dev); s.Gn0 = n0

    def init_D(s, slot, D_by_layer):
        for j, Dj in D_by_layer.items():
            Lj = s.L[j]; i = Lj['idx'][slot]; Lj['D'][i] = Dj.to(s.dev); Lj['on'][i] = True

    # ---- per GDN layer call
    def layer(s, j, qc, kc, gc, bc, o, d, SS, l2, m, run_kernel, te_all):
        Lj = s.L.get(j); Pj = s.P.get(j)
        if Lj is None and Pj is None and not s.record: return run_kernel()
        Hh, Hk = s.H, s.Hk
        assert qc.numel() == m * Hk * K, 'E185_HK mismatch'
        q = qc.view(m, Hk, K).float(); k = kc.view(m, Hk, K).float()
        if l2: q = l2n(q); k = l2n(k)
        q = q * (K ** -0.5)
        a = gc.view(m, Hh).float().exp(); be = bc.view(m, Hh).float()
        with _T('kernel'): run_kernel()
        s.mode_c = d['mode'].tolist()
        X = SS[:m].reshape(m, Hh, K, V); ov = o.view(m, Hh, V)
        for r, n0 in s.record.items():
            if r in s.live and s.n[r] >= n0: s.recs[r].append((s.n[r], j, q[r].half().cpu(), k[r].half().cpu(), a[r].cpu(), be[r].cpu()))
        with _T('arms_total'):
            if Lj is not None: s._arms_layer(j, Lj, q, k, a, be, ov, X, d, te_all)
        with _T('probe_total'):
            if Pj is not None: s._probe_layer(j, Pj, q, k, a, be, X, d, te_all)

    def _oracle(s, slots, j, n_now):
        """recorded future reads of each row's history for the write at n_now: Gm [n, H, HOR, K] (Omega = Gm^T Gm) and the full eigenbasis
        U [n, H, K, K] of Omega, descending (columns beyond HOR span its null space)"""
        Q, Kx, Aa, Bb = [], [], [], []
        for r in slots:
            F = s.fut[s.arms[r]['fut']]; i0 = n_now[r] + 1 - F['n0']
            q = F['q'][i0:i0 + HOR, j].float(); kk = F['k'][i0:i0 + HOR, j].float()
            assert i0 >= 0 and q.shape[0] == HOR, ('future record does not cover the reads', r, n_now[r], F['n0'], F['q'].shape)
            Q.append(q.repeat_interleave(s.REP, 1)); Kx.append(kk.repeat_interleave(s.REP, 1)); Aa.append(F['a'][i0:i0 + HOR, j].float()); Bb.append(F['b'][i0:i0 + HOR, j].float())
        Gm = oracle_reads(torch.cat(Q, 1), torch.cat(Kx, 1), torch.cat(Aa, 1), torch.cat(Bb, 1))      # [len(slots) * H, HOR, K]
        U, sv, _ = _svd(Gm.transpose(-1, -2), full=True)
        return Gm.reshape(len(slots), s.H, HOR, K), U.float().reshape(len(slots), s.H, K, K)

    def _hist_bases(s, futs, j, n, g):
        """per-history bases at write n of layer j (forced rows share the history's tokens): X / Xw from the recorded future reads, V = top-r subspace of
        the history's own recorded queries up to n (the last wq; the record starts wq before t_b), O = random basis of V's complement, R = random
        basis; one random draw per history and step (shared by its arms). Returns (dict of [n_hist, H, K, *]), row -> history index."""
        u = sorted(set(futs)); hi = torch.tensor([u.index(f) for f in futs], device=s.dev)
        key = (tuple(u), j, n, s.step_no)
        if s._hbc.get('key') == key: return s._hbc['B'], hi
        Q, Kx, Aa, Bb, QV = [], [], [], [], []
        for f in u:
            F = s.fut[f]; i0 = n + 1 - F['n0']
            assert i0 >= 1 and F['q'].shape[0] >= i0 + HOR, ('future record does not cover the reads', f, n, F['n0'], F['q'].shape)
            Q.append(F['q'][i0:i0 + HOR, j].float().repeat_interleave(s.REP, 1)); Kx.append(F['k'][i0:i0 + HOR, j].float().repeat_interleave(s.REP, 1))
            Aa.append(F['a'][i0:i0 + HOR, j].float()); Bb.append(F['b'][i0:i0 + HOR, j].float())
            QV.append(F['q'][max(0, i0 - s.wq):i0, j].float())                                       # queries up to n (inclusive), [<=wq, Hk, K]
        nh = len(u)
        with _T('b_oracle_reads'): Gm = oracle_reads(torch.cat(Q, 1), torch.cat(Kx, 1), torch.cat(Aa, 1), torch.cat(Bb, 1)).reshape(nh, s.H, HOR, K)
        if GPU_BASES:      # batched GPU path (profile 12-21: host LAPACK SVD/QR took 85 % of a forced step)
            with _T('b_oracle_eig'):
                Gf = Gm.reshape(nh * s.H, HOR, K).double(); Om = Gf.transpose(-1, -2) @ Gf
                Xb = top_eig_sub(Om, s.rank, gen=g).reshape(nh, s.H, K, s.rank)
                # unread directions: remove the read range with the soft projector P = G^T (G G^T + mu I)^-1 G (Cholesky of the HOR x HOR Gram,
                # always PD); after 3 passes a read direction of energy lam keeps lam (mu/(lam+mu))^6 <= mu/... of its energy, mu = 1e-10 tr
                assert HOR < K, 'Xw needs a nonempty null space of the reads'
                Gg = Gf @ Gf.transpose(-1, -2); mu = 1e-10 * Gg.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-300)
                Lg = torch.linalg.cholesky(Gg + mu[:, None, None] * torch.eye(HOR, dtype=Gg.dtype, device=Gg.device))
                Yw = torch.randn(nh * s.H, K, s.rank, dtype=torch.float64, device=s.dev, generator=g)
                for _ in range(3): Yw = Yw - Gf.transpose(-1, -2) @ torch.cholesky_solve(Gf @ Yw, Lg)
                Xwb = cholqr(Yw).float().reshape(nh, s.H, K, s.rank)                     # unread within the horizon (null space of the reads)
            with _T('b_V_eig'):
                Qv = torch.stack(QV).permute(0, 2, 1, 3).double()                        # [nh, Hk, wq, K]
                Vq = top_eig_sub((Qv.transpose(-1, -2) @ Qv).reshape(-1, K, K), s.rank, gen=g).reshape(nh, s.Hk, K, s.rank).repeat_interleave(s.REP, 1)
        else:
            with _T('b_oracle_svd'): U, _, _ = _svd(Gm.reshape(nh * s.H, HOR, K).transpose(-1, -2), full=True); U = U.float().reshape(nh, s.H, K, K)
            Xb, Xwb = U[..., :s.rank], U[..., -s.rank:]
            with _T('b_V_svd'): Vq = subspace(torch.stack(QV).permute(0, 2, 1, 3), s.rank).repeat_interleave(s.REP, 1)          # [nh, H, K, r]
        with _T('b_OR_qr'): O_, R_ = rand_basis(nh, s.H, K - s.rank, g, s.dev, exclude=Vq), rand_basis(nh, s.H, K, g, s.dev)
        Bh = dict(Gm=Gm, X=Xb, Xw=Xwb, V=Vq, O=O_, R=R_)
        if getattr(s, 'need_half', False):     # oracle circularity test (consult 1221-2330): XA / XB = top-r of Omega from the future reads at
            # absolute positions p = n + 1 + s with half(p) = (p // 2) % 2 == 0 (A) / == 1 (B) only; one global mask for every write and history
            with _T('b_half_eig'):
                p_ = n + 1 + torch.arange(HOR, device=s.dev); mA = ((p_ // 2) % 2 == 0).double()
                Gf = Gm.reshape(nh * s.H, HOR, K).double()
                for nm, mk in (('XA', mA), ('XB', 1.0 - mA)):
                    Gh = Gf * mk[None, :, None]
                    Bh[nm] = top_eig_sub(Gh.transpose(-1, -2) @ Gh, s.rank, gen=g).reshape(nh, s.H, K, s.rank)
        s._hbc = dict(key=key, B=Bh)
        return Bh, hi

    def _omega(s, slots, j, n_now, low=False):
        """oracle basis: top-r eigenvectors of Omega (X), or the last r (Xw: unread within the horizon)"""
        _, U = s._oracle(slots, j, n_now)
        return U[..., -s.rank:] if low else U[..., :s.rank]

    def _arms_layer(s, j, Lj, q, k, a, be, ov, X, d, te_all):
        rows = Lj['rows']; slots = rows.tolist(); REP = s.REP
        live = torch.tensor([r in s.live for r in slots], device=s.dev)
        if not bool(live.any()): return
        i_live = live.nonzero()[:, 0].tolist()
        inw = lambda i: s.arms[slots[i]]['t0'] <= s.n[slots[i]] < s.arms[slots[i]]['t0'] + s.arms[slots[i]]['nw']
        rec = [i for i in i_live if (s.arms[slots[i]]['kind'] in ('V', 'O') or s.arms[slots[i]].get('common')) and s.arms[slots[i]]['t0'] - s.wq <= s.n[slots[i]] < s.arms[slots[i]]['t0'] + s.arms[slots[i]]['nw']]
        if rec:
            ri = torch.tensor(rec, device=s.dev)
            Lj['qbuf'][ri] = torch.cat([Lj['qbuf'][ri][:, :, 1:], q[rows[ri]][:, :, None]], 2)
        on = (Lj['on'].to(s.dev) & live & ~Lj['fold']).nonzero()[:, 0]
        _dc = _T('dcarry'); _dc.__enter__()
        if on.numel():
            ro = rows[on]
            AD = apply_A(Lj['D'][on], k[ro].repeat_interleave(REP, 1), a[ro], be[ro])
            ov[ro] = (ov[ro].float() + read_out(AD, q[ro].repeat_interleave(REP, 1))).to(ov.dtype)
            Lj['D'][on] = AD
        _dc.__exit__()
        isf = lambda i: bool(s.arms[slots[i]].get('fold'))
        inwf = lambda i: s.arms[slots[i]]['t0'] <= s.n[slots[i]] <= s.arms[slots[i]]['t0'] + s.arms[slots[i]]['nw']     # fold rows: one more write folds the last dE
        win = [i for i in i_live if (inwf(i) if isf(i) else inw(i)) and s.mode_c[slots[i]] == 1 and s.arms[slots[i]]['kind'] != 'G']
        if not win: return
        wi = torch.tensor(win, device=s.dev); Xw_ = X[rows[wi]].clone()
        fi = [x for x, i in enumerate(win) if isf(i)]
        if fi:      # in-codec fold: X' = X - A dE_prev, re-encoded by the engine codec (bytes vs the kernel counted for the zero-correction check)
            fx = torch.tensor(fi, device=s.dev); fr = wi[fx]; ro = rows[fr]
            Xw_[fx] = Xw_[fx] - apply_A(Lj['D'][fr], k[ro].repeat_interleave(REP, 1), a[ro], be[ro])
            c0, a0 = d['codes'][ro].clone(), d['aux'][ro].clone()
            with _T('reenc'): s.reenc(j, s._L[j], d, ro, Xw_[fx], te_all[ro])
            dc = (c0 != d['codes'][ro]).flatten(1).sum(1) + (a0.view(torch.uint8) != d['aux'][ro].view(torch.uint8)).flatten(1).sum(1)
            nb = c0[0].numel() + a0[0].numel() * a0.element_size()
            for z, x in enumerate(fi):
                A_ = s.astats[slots[win[x]]]; A_['reenc_bytes'] = A_.get('reenc_bytes', 0) + nb; A_['reenc_differ'] = A_.get('reenc_differ', 0) + int(dc[z])
            Lj['D'][fr] = 0
        with _T('decE'): E = dec_O(s._L[j], d, rows[wi], te_all[rows[wi]], j) - Xw_
        win_rm = [x for x, i in enumerate(win) if inw(i) and s.arms[slots[i]]['kind'] != 'Z']    # writes whose residual is (partly) removed
        byk = {}
        for x in win_rm:
            i = win[x]; c_ = s.arms[slots[i]]; byk.setdefault((c_['kind'], bool(c_.get('common')), bool(c_.get('fut')), bool(c_.get('fold')), s.n[slots[i]]), []).append((x, i))
        g = torch.Generator(device=s.dev); g.manual_seed((s.seed * 1000003 + j * 7919 + s.step_no) & 0x7FFFFFFF)
        perm = torch.randperm(V, generator=g, device=s.dev)
        # shared fold budget (check c1, matched-energy fold replay): rows with cfg 'share' (fold + common + fut) of the same history and write get ONE
        # per-head target = min over those rows of (r/K ||E_row||^2, energy each basis X / Xw / V / O / R can remove from that row's own residual)
        shT = {}
        shx = [x for x in win_rm if s.arms[slots[win[x]]].get('share')]
        if shx:
            sel = torch.tensor(shx, device=s.dev); Es = E[sel]; sls = [slots[win[x]] for x in shx]
            with _T('bases'): Bh, hi = s._hist_bases([s.arms[r]['fut'] for r in sls], j, s.n[sls[0]], g)
            t_ = (Es * Es).sum((-2, -1)) * (s.rank / K)
            shk = sorted({s.arms[r]['kind'] for r in sls} - {'F', 'Z', 'G'})
            kds = tuple(shk) if any(x_ in ('XA', 'XB') for x_ in shk) else ('X', 'Xw', 'V', 'O', 'R')    # circularity test: budget over its own arms
            for kd in kds:
                cB = Bh[kd][hi].transpose(-1, -2) @ Es; t_ = torch.minimum(t_, (cB * cB).sum((-2, -1)))
            grp = {}
            for z, r in enumerate(sls): grp.setdefault(s.arms[r]['fut'], []).append(z)
            for f_, zs in grp.items():
                m_ = t_[zs].min(0).values
                for z in zs: shT[shx[z]] = m_
        for (kind, common, hasfut, fold, _n), xs in byk.items():
            sel = torch.tensor([x for x, _ in xs], device=s.dev); it = torch.tensor([i for _, i in xs], device=s.dev); Ek = E[sel]; nk = len(xs)
            sl_ = [slots[i] for _, i in xs]
            e2 = (Ek * Ek).sum((-2, -1)); target = e2 * (s.rank / K)
            Gm = None; B = {}
            if hasfut:      # forced rows: every basis is computed ONCE per history (shared future record) and step, then gathered per row
                with _T('bases'): Bh, hi = s._hist_bases([s.arms[r]['fut'] for r in sl_], j, s.n[sl_[0]], g)
                Gm = Bh['Gm'][hi]
                for kd in Bh:
                    if kd != 'Gm': B[kd] = Bh[kd][hi]
            def basis(kd):
                if kd in B: return B[kd]
                if kd in ('V', 'O') and 'U' not in B: B['U'] = subspace(Lj['qbuf'][it], s.rank).repeat_interleave(REP, 1)
                if kd == 'V': B[kd] = B['U']
                elif kd == 'O': B[kd] = rand_basis(nk, s.H, K - s.rank, g, s.dev, exclude=B['U'])
                elif kd == 'R': B[kd] = rand_basis(nk, s.H, K, g, s.dev)
                else: raise ValueError(kd)
                return B[kd]
            assert not common or hasfut, 'common target needs the future record'
            if kind == 'F': dE, att = removal_F(Ek); target = e2; avail = e2
            else:
                if common:      # common attainable target: the energy every compared basis can remove from THIS residual (review v2)
                    for kd in ('X', 'Xw', 'V', 'O', 'R'):
                        cB = basis(kd).transpose(-1, -2) @ Ek; target = torch.minimum(target, (cB * cB).sum((-2, -1)))
                if shT and all(x in shT for x, _ in xs): target = torch.stack([shT[x] for x, _ in xs])
                Bs = basis(kind)
                dE, att = matched_removal(Ek, Bs, target, perm)
                cB = Bs.transpose(-1, -2) @ Ek; avail = torch.minimum((cB * cB).sum((-2, -1)), target)   # attainable energy in the basis
            if Gm is not None:      # manipulation check: future-read energy of the residual and of the removed part (recorded reads, HOR)
                rr_ = torch.einsum('nhsk,nhkv->nhsv', Gm, dE).pow(2).sum((-2, -1))
                re_ = torch.einsum('nhsk,nhkv->nhsv', Gm, Ek).pow(2).sum((-2, -1))
            if fold: Lj['D'][it] = dE            # pending: folded into the next write's pre-encode state
            else: Lj['D'][it] -= dE; Lj['on'][it.cpu()] = True
            for z, (_, i) in enumerate(xs):
                A_ = s.astats[slots[i]]; A_['writes'] += 1; A_['heads'] += s.H
                A_['target'] += float(target[z].sum()); A_['rem'] += float(att[z].sum()); A_['e2'] += float(e2[z].sum()); A_['avail'] += float(avail[z].sum())
                A_['shortfall_heads'] += int((att[z] < 0.98 * target[z]).sum())
                A_['target_rho'] = s.rank / K
                if Gm is not None: A_['read_rem'] = A_.get('read_rem', 0.0) + float(rr_[z].sum()); A_['read_e'] = A_.get('read_e', 0.0) + float(re_[z].sum())

    def _probe_layer(s, j, Pj, q, k, a, be, X, d, te_all):
        rows = Pj['rows']; slots = rows.tolist(); REP = s.REP; n = len(slots)
        live = torch.tensor([r in s.live and s.mode_c[r] == 1 for r in slots], device=s.dev)
        if not bool(live.any()): return
        qx = q[rows].repeat_interleave(REP, 1); kx = k[rows].repeat_interleave(REP, 1); ar = a[rows]; br = be[rows]
        r = read_vec(qx, kx, ar, br)
        Pj['om'] += torch.where(live[:, None, None], r.double() ** 2, torch.zeros_like(r.double())).sum(0); Pj['omn'] += live.double().sum()     # STEPQuant omega = E[g_i^2]
        rec = {}
        h_ok = Pj['has'] & live
        if bool(h_ok.any()):
            E = Pj['E']; r2 = (r * r).sum(-1)
            x = torch.einsum('nhk,nhkv->nhv', r, E); xq = torch.einsum('nhk,nhkv->nhv', qx, E); e2 = (E * E).sum((-2, -1))
            rec.update(e2=e2, r2=r2, vis2=(x * x).sum(-1), visq2=(xq * xq).sum(-1), iso=e2 * r2 / K)
            n_any = s.n[slots[live.nonzero()[0, 0].item()]]
            samp = (n_any % PSUB == 1 % PSUB)
            if samp: rec['vis2s'] = rec['vis2']
            Ux = Pj['U'].repeat_interleave(REP, 1)
            g = torch.Generator(device=s.dev); g.manual_seed((s.seed * 7 + j * 104729 + s.step_no) & 0x7FFFFFFF)
            Wr = rand_basis(n, s.H, max(RANKS), g, s.dev) if samp else None
            for rk in (RANKS if samp else ()):
                Ur = Ux[..., :rk]; rres = r - (Ur @ (Ur.transpose(-1, -2) @ r[..., None]))[..., 0]
                xr_ = torch.einsum('nhk,nhkv->nhv', rres, E); rec[f'resV{rk}'] = (xr_ * xr_).sum(-1)
                rec[f'rcap{rk}'] = ((Ur.transpose(-1, -2) @ r[..., None])[..., 0] ** 2).sum(-1) / r2.clamp_min(1e-30)
                Wk = Wr[..., :rk]; wres = r - (Wk @ (Wk.transpose(-1, -2) @ r[..., None]))[..., 0]
                xw = torch.einsum('nhk,nhkv->nhv', wres, E); rec[f'resR{rk}'] = (xw * xw).sum(-1)
            xr = Pj['xr']; nx = Pj['xn']
            for l in range(0, NLAG + 1):
                prev = x if l == 0 else xr[:, :, NLAG - l]
                valid = h_ok & (nx.to(s.dev) >= l)
                dot = (x * prev).sum(-1).double(); nrm = torch.sqrt((x * x).sum(-1) * (prev * prev).sum(-1)).double().clamp_min(1e-30)
                Pj['lag'][:, :, l] += torch.where(valid[:, None], dot, torch.zeros_like(dot))
                Pj['lagc'][:, :, l] += torch.where(valid[:, None], dot / nrm, torch.zeros_like(dot))
                Pj['lagn'][:, :, l] += valid[:, None].double().expand_as(dot)
            Pj['xr'] = torch.where(h_ok[:, None, None, None], torch.cat([xr[:, :, 1:], x[:, :, None]], 2), xr)
            Pj['xn'] = Pj['xn'] + h_ok.long().cpu()
        rec.update(a=ar, bk2=br * (kx * kx).sum(-1), live=live[:, None].expand(-1, s.H).float(), has=h_ok[:, None].expand(-1, s.H).float())
        # oracle slots: propagate each tracked residual one more step and accumulate its read (and the Fisher-weighted read)
        keep = []
        for sl in Pj['slots']:
            sl['P'] = apply_A(sl['P'], kx, ar, br); c = read_out(sl['P'], qx)                     # [n, H, V]
            m_ = sl['live'] & live
            sl['oracle'] += torch.where(m_[:, None], (c * c).sum(-1), torch.zeros_like(sl['oracle']))
            if s.G is not None:
                nraw = torch.tensor([s.n[rr] - s.Gn0 for rr in slots], device=s.dev); gv = (nraw >= 0) & (nraw < s.G.shape[2])
                nn_ = nraw.clamp(0, s.G.shape[2] - 1)
                Gs = s.G[torch.arange(n, device=s.dev), :, nn_, j].float()                         # [n, S, H, V]
                if s.Gsc is not None: Gs = Gs * s.Gsc[:, j, None, None, None]
                w = ((Gs * c[:, None]).sum(-1) ** 2).mean(1)
                sl['oraclew'] += torch.where((m_ & gv)[:, None], w, torch.zeros_like(w)); sl['wcov'] += (m_ & gv).long()   # wcov: reads with G coverage
            sl['live'] = m_; sl['steps'] += 1
            if sl['steps'] >= HOR:
                s.orec[j].append({kk: (v.cpu() if torch.is_tensor(v) else v) for kk, v in sl.items() if kk != 'P'})
            else: keep.append(sl)
        Pj['slots'] = keep
        # this step's write
        Pj['qbuf'] = torch.where(live[:, None, None, None], torch.cat([Pj['qbuf'][:, :, 1:], q[rows][:, :, None]], 2), Pj['qbuf'])
        Pj['rbuf'] = torch.where(live[:, None, None, None], torch.cat([Pj['rbuf'][:, :, 1:], r[:, :, None]], 2), Pj['rbuf'])
        Pj['abuf'] = torch.where(live[:, None, None], torch.cat([Pj['abuf'][:, :, 1:], ar[:, :, None]], 2), Pj['abuf'])
        Pj['qn'] += live.long().cpu()
        E = dec_O(s._L[j], d, rows, te_all[rows], j) - X[rows]
        Pj['E'] = torch.where(live[:, None, None, None], E, Pj['E'])
        full = (Pj['qn'] >= s.wq).to(s.dev)
        n_w = s.n[slots[live.nonzero()[0, 0].item()]]; refresh = (n_w % PSUB == 0)
        if refresh: Pj['U'] = torch.where((live & full)[:, None, None, None], subspace(Pj['qbuf'], max(RANKS)), Pj['U'])
        Pj['has'] = live & full & (Pj['U'].abs().sum((1, 2, 3)) > 0)
        Ux = Pj['U'].repeat_interleave(REP, 1); UE = Ux.transpose(-1, -2) @ E
        nanv = torch.full_like(rec['a'], float('nan'))
        if refresh:
            rec['e2w'] = torch.where((live & full)[:, None], (E * E).sum((-2, -1)), nanv)
            for rk in RANKS: rec[f'ev{rk}'] = torch.where((live & full)[:, None], (UE[:, :, :rk] ** 2).sum((-2, -1)), nanv)
        s.ser[j].append(torch.stack([rec.get(kk, nanv).float() for kk in SER_KEYS]).bfloat16())
        # new oracle slot every SW writes (rows with a full query ring): predictors known at write time + the residual to propagate
        nrow = s.n[slots[live.nonzero()[0, 0].item()]]
        if bool((live & full).any()) and nrow % SW == 0:
            mm = live & full
            abar = Pj['abuf'].mean(-1)                                                              # [n, H]
            heff = sum(abar ** (2 * i) for i in range(HOR))
            caus = torch.einsum('nhwk,nhkv->nhwv', Pj['rbuf'], E).pow(2).sum((-2, -1)) * heff / s.wq   # causal full-rank estimate of the oracle
            cg = s.cgain(j, s._L[j], X[rows], te_all[rows]) if getattr(s, 'cgain', None) else {}      # codec gain per head (coordinator 12-21)
            s_ = dict(n=nrow, j=j, live=mm.clone(), P=E.clone(), **{f'cg{e_}': v_ for e_, v_ in cg.items()}, e2=(E * E).sum((-2, -1)), erow=(E * E).sum(-1).half(),
                      ev={rk: (UE[:, :, :rk] ** 2).sum((-2, -1)) for rk in RANKS}, causal=caus, oracle=torch.zeros(n, s.H, device=s.dev),
                      oraclew=torch.zeros(n, s.H, device=s.dev), wcov=torch.zeros(n, dtype=torch.long, device=s.dev), steps=0, rows=list(slots))
            Pj['slots'].append(s_)

    def results(s):
        out = dict(arms={str(r): s.astats[r] for r in s.astats})
        for j, Lj in s.L.items():
            for r, i in Lj['idx'].items(): s.astats[r].setdefault('dnorm', {})[j] = float(Lj['D'][i].norm())
        return out

    def probe_arrays(s):
        out = dict(ser_keys=SER_KEYS)
        for j, ser in s.ser.items():
            if ser: out[f'L{j}_ser'] = torch.stack(ser).float().cpu().numpy()
            Pj = s.P[j]
            for nm in ('lag', 'lagc', 'lagn'): out[f'L{j}_{nm}'] = Pj[nm].cpu().numpy()
            out[f'L{j}_omega'] = (Pj['om'] / Pj['omn'].clamp_min(1)).float().cpu().numpy()
            sl = s.orec[j]
            if sl:
                out[f'L{j}_or_n'] = torch.tensor([x['n'] for x in sl]).numpy()
                for nm in ('live', 'e2', 'causal', 'oracle', 'oraclew', 'wcov'): out[f'L{j}_or_{nm}'] = torch.stack([x[nm].float() for x in sl]).numpy()
                for nm in [k_ for k_ in sl[0] if k_.startswith('cg')]: out[f'L{j}_or_{nm}'] = torch.stack([x[nm].float().cpu() for x in sl]).numpy()
                out[f'L{j}_or_erow'] = torch.stack([x['erow'] for x in sl]).float().numpy()
                for rk in RANKS: out[f'L{j}_or_ev{rk}'] = torch.stack([x['ev'][rk].float().cpu() for x in sl]).numpy()
        out['probe_slots'] = torch.tensor(s.probe).numpy()
        return out

    def record_arrays(s, r):
        """record row r: q, k [T, NL, Hk, K], a, b [T, NL, H] indexed by step n0 .. n0 + T - 1"""
        import numpy as np
        R = s.recs[r]; ns = sorted({x[0] for x in R}); n0 = ns[0]; T = len(ns)
        q = np.zeros((T, s.NL, s.Hk, K), np.float16); k = np.zeros_like(q); a = np.zeros((T, s.NL, s.H), np.float32); b = np.zeros_like(a)
        for (nn, j, qq, kk, aa, bb) in R:
            i = nn - n0; q[i, j] = qq.numpy(); k[i, j] = kk.numpy(); a[i, j] = aa.numpy(); b[i, j] = bb.numpy()
        assert ns == list(range(n0, n0 + T))
        return dict(n0=n0, q=q, k=k, a=a, b=b)


HOOK = None


def install(hook, ls126, d170, GS):
    """replace ls126.step_ls by the br184q quad step with CHK = 1 on the S-plan launch (scratch X; codes / o unchanged) + the hook; eager only"""
    global HOOK
    HOOK = hook

    def step_ls_h(GS_, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
        hook._L[j] = L
        te_all = d170.TT.clone() if d170.TT is not None else torch.zeros(m, dtype=torch.int32, device=qc.device)

        def run():
            mode = d['mode']
            GS_.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode, msel=1, chk=True, **d170.kw(j, d))
            L32, d32 = ls126.lay32(L, d, mode.shape[0])
            GS_.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
            d170.after(j)
        hook.layer(j, qc, kc, gc, bc, o, d, SS, l2, m, run, te_all)

    ls126.step_ls = step_ls_h

    @torch.no_grad()
    def reenc(j, L, d, ro, Xp, te):
        """engine codec re-encode of the pre-encode states Xp [n, H, K, V] of rows ro (ls126._write arithmetic: statecodecs.fit_codes as patched
        by d170 for the quad dither, phase = this step's encode count te per row; packed98 packing); queue untouched"""
        import statecodecs as C, packed98 as P, pre126 as PR
        bits = torch.tensor(list(L.bits), dtype=torch.int32, device=Xp.device); w = L.w.to(Xp.device)
        for t in sorted(set(te.tolist())):
            sel = (te == t).nonzero()[:, 0]; g = ro[sel]; x = Xp[sel]; R = g.numel()
            d170.CUR['layer'] = j; d170.CUR['t'] = int(t)
            _, z, r_full, c, _i = C.fit_codes(x, bits, w, GROUP, None)
            for b, (hs, cidx, aidx) in PR._plan(L, x.device).items():
                n = hs.numel()
                if b == 32: d['aux'][g[:, None, None], aidx[None]] = x[:, hs].float().contiguous().view(torch.float16).reshape(R, n, -1); continue
                if b == 16: d['aux'][g[:, None, None], aidx[None]] = x[:, hs].half().reshape(R, n, -1); continue
                zz = z[:, hs]; off = (zz + 3) / 2 if b == 2 else zz + (2 ** (b - 1) - 1)
                d['codes'][g[:, None, None], cidx[None]] = P.pack_codes(off.reshape(R * n, *off.shape[2:]), b).reshape(R, n, -1)
                rr = r_full[:, hs][..., ::32] if b == 2 else r_full[:, hs][..., :1]
                d['aux'][g[:, None, None], aidx[None]] = torch.cat([rr.half().reshape(R, n, -1), c[:, hs].half().reshape(R, n, -1)], 2)
    hook.reenc = reenc

    @torch.no_grad()
    def cgain(j, L, X, te):
        """codec gain per (row, head): ||dec(Q(X + delta)) - dec(Q(X))||_F / ||delta||_F, delta = eps rms_head(X) N(0,1) (fixed seed per layer),
        eps in CG_EPS; the engine codec (fit_codes as patched by d170, phase te per row). Nothing is written."""
        import statecodecs as C
        bits = torch.tensor(list(L.bits), dtype=torch.int32, device=X.device); w = L.w.to(X.device); out = {}
        gen = torch.Generator(device=X.device); gen.manual_seed(185000 + j)
        nz = torch.randn(X.shape, generator=gen, device=X.device); rms = X.float().pow(2).mean((-2, -1), keepdim=True).sqrt()
        res = {e: torch.zeros(X.shape[0], X.shape[1], device=X.device) for e in CG_EPS}
        for t in sorted(set(te.tolist())):
            sel = (te == t).nonzero()[:, 0]; d170.CUR['layer'] = j; d170.CUR['t'] = int(t)
            x = X[sel].float(); d0 = C.fit_codes(x, bits, w, GROUP, None)[0].float()
            for e in CG_EPS:
                dl = e * rms[sel] * nz[sel]; d1 = C.fit_codes(x + dl, bits, w, GROUP, None)[0].float()
                res[e][sel] = (d1 - d0).pow(2).sum((-2, -1)).sqrt() / dl.pow(2).sum((-2, -1)).sqrt().clamp_min(1e-30)
        return {str(e): v for e, v in res.items()}
    hook.cgain = cgain
