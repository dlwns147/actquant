"""E-0185 hook185: per-write residual instrumentation (Exp 0) and equal-energy residual-removal arms (Exp 1) inside the br184q quad engine.

Engine facts this module relies on (read from codeq/gdn126s._sts, E-0184): per decode step and (row, head) the kernel
  1. decodes the stored O (2-bit heads: subtractive quad decode with the phase of the previous encode count, TT - 1),
  2. forms the effective state S = O + sum_j p_j v_j^T (8 fp8 PW terms) and st = a S + k delta^T, delta = beta (v - a S^T k),
  3. reads o = st^T q  (FQ form: a S^T q + delta (k.q); the same linear map of S),
  4. writes O' = a (I - beta k k^T) O + R0 v0^T (the oldest queue item rolls into O) and encodes it: stored O_new = Q(O').
So the per-write residual is E_t = dec(Q(O'_t)) - O'_t (K x V per head), and its FIRST consumer is step t+1 THROUGH A_{t+1}:
the output of step t+1 changes by (A_{t+1} E_t)^T q_{t+1} = E_t^T r_{t+1},  r_{t+1} = a_{t+1} (I - beta_{t+1} k_{t+1} k_{t+1}^T) q_{t+1}
(A symmetric; q, k as the kernel uses them: l2-normalised, q scaled by K^-1/2). The kernel's own O' is read from the scratch X, which the
kernel writes for every quantised class when CHK = 1 (2-bit) / RC = 0 (other classes; E163_RC0 = 1 in the env).

Exp 1 removal (additive correction channel, exact superposition of the linear GDN state map): the state of an arm row is
S_arm = S_codec + D with D kept in fp32 outside the codec:  per step  D <- A_t D  (propagation),  o_t += (A_t D_{t-1})^T q_t  (read),
and at each write t inside the arm's window  D <- D - dE_t,  dE_t = the removed component of the actual residual E_t of that write:
  V: dE = U U^T E            U = top-r left singular vectors of the K x Wq matrix of the head's last Wq queries (queries up to t only)
  O: dE = alpha (I - U U^T) E, alpha = sqrt(e_V / ||(I - U U^T) E||^2)     (orthogonal to the read subspace, equal energy)
  R: dE = alpha W W^T E,       W = uniform random rank-r subspace (fresh per write), alpha = sqrt(e_V / ||W W^T E||^2)   (equal energy)
  F: dE = E                  (all of the residual: the window ceiling of this channel; F to the end ~ stopq up to the PW fp8 terms)
with e_V = ||U U^T E||_F^2 per (row, head, write): every arm removes the same Frobenius energy as V at that write (F excepted).
The codec itself never sees D (its later residuals are computed on S_codec): the arms remove the residual of each write from the state
and let it propagate linearly; under dithered encoding later residuals depend on the input only through the fitted scales.
"""
import os, math, torch

K = V = 128
RANKS = (4, 8, 16, 32)          # Exp 0 capture ranks
NLAG = 32                       # Exp 0 lag-correlation horizon
SER_KEYS = ['a', 'bk2', 'live', 'has', 'e2', 'r2', 'vis2', 'visq2', 'iso'] + [f'{p}{r}' for r in (4, 8, 16, 32) for p in ('resV', 'resR', 'rcap')] + ['e2w'] + [f'ev{r}' for r in (4, 8, 16, 32)]
# read-side keys (vis2, resV.., ...) refer to the PREVIOUS write's residual read by this step; write-side keys (e2w, ev<r> = ||U_r U_r^T E_t||^2,
# U_r from queries up to t) refer to THIS step's write
PHI32 = 0x9E3779B9; M32 = 0xFFFFFFFF


# ------------------------------------------------------------------ pure math (CPU-testable)
def l2n(x): return x * (1.0 / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6))


def read_vec(q, k, a, be):
    """r = a (q - beta k (k.q)) for value heads: q, k [n, H, K] (already expanded to value heads), a, be [n, H] -> [n, H, K]"""
    return a[..., None] * (q - be[..., None] * k * (k * q).sum(-1, keepdim=True))


def apply_A(D, k, a, be):
    """A D = a (D - beta k (k^T D)): D [n, H, K, V], k [n, H, K], a, be [n, H]"""
    t = torch.einsum('nhk,nhkv->nhv', k, D)
    return a[..., None, None] * (D - be[..., None, None] * k[..., :, None] * t[..., None, :])


def read_out(D, q):
    """o-contribution D^T q: [n, H, V]"""
    return torch.einsum('nhk,nhkv->nhv', q, D)


def subspace(qbuf, r):
    """qbuf [n, Hk, Wq, K] (rows = queries) -> U [n, Hk, K, r] orthonormal columns (top-r left singular vectors of the K x Wq matrix)"""
    Mx = qbuf.transpose(-1, -2).double()
    U, S, _ = torch.linalg.svd(Mx, full_matrices=False)
    return U[..., :r].float()


def rand_subspace(n, H, r, gen, dev):
    G = torch.randn(n, H, K, r, generator=gen, device=dev, dtype=torch.float64)
    Q, _ = torch.linalg.qr(G)
    return Q.float()


def proj(U, E):
    """U U^T E: U [n, H, K, r], E [n, H, K, V]"""
    return U @ (U.transpose(-1, -2) @ E)


def removal(E, U, kind, W=None):
    """removed component dE of the residual E [n, H, K, V] for arm kind in V / O / R / F; U [n, H, K, r] (value-head expanded).
    returns dE and per-(row, head) stats: eV (target energy), rem (||dE||^2), e2 (||E||^2), d2 (||E - dE||^2 - ||E||^2), alpha"""
    e2 = (E * E).sum((-2, -1))
    if kind == 'F':
        dE = E; eV = e2; al = torch.ones_like(e2)
    else:
        PV = proj(U, E); eV = (PV * PV).sum((-2, -1))
        if kind == 'V':
            dE = PV; al = torch.ones_like(e2)
        else:
            B = (E - PV) if kind == 'O' else proj(W, E)
            b2 = (B * B).sum((-2, -1))
            al = torch.where(b2 > 0, torch.sqrt(eV / b2.clamp_min(1e-30)), torch.zeros_like(b2))
            dE = al[..., None, None] * B
    rem = (dE * dE).sum((-2, -1)); R = E - dE
    return dE, dict(eV=eV, rem=rem, e2=e2, d2=(R * R).sum((-2, -1)) - e2, alpha=al)


def quad_dither(t, psi):
    """E-0170 quad phase d in [-1/2, 1/2) for per-row encode counts t [n] (int64) and psi [K, V] (int64): [n, K, V]
    (same integer arithmetic as dithlib170.dither_quad with a python int t: (t*t*PHI mod 2^32) + (t*psi mod 2^32), mod 2^32)"""
    t = t.long()[:, None, None]
    P = (((t * t) & M32) * PHI32 & M32) + ((t * psi[None]) & M32)
    P = P & M32
    return (P >> 8).float() * (2.0 ** -24) - 0.5


# ------------------------------------------------------------------ engine glue
_PSI = {}


def psi_of(j, h, dev):
    if (j, h, dev) not in _PSI:
        import dithlib170 as D
        _PSI[(j, h, dev)] = D.psi32(D.keys(j, torch.tensor([h]), K, V, dev))[0]
    return _PSI[(j, h, dev)]


def dec_O(L, d, ia, te, j, quad=True):
    """stored O of every head of rows ia decoded as the NEXT kernel step decodes it: [n, H, K, V] fp32.
    2-bit heads: s clamp(z - 2 d(te), -3, 3) with te = this step's encode count per row (= the next step's TT - 1); other widths plain."""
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
            if quad: out[:, h] = s * (z - 2 * quad_dither(te, psi_of(j, h, ia.device))).clamp(-3, 3)
            else: out[:, h] = s * z
        else:
            z = code - (2 ** (b - 1) - 1)
            rr = d['aux'][ia, ao:ao + K].float()[:, :, None]; cc = d['aux'][ia, ao + K:ao + na].float()[:, None, :]
            out[:, h] = (rr * cc) * z
    return out


class Hook:
    """rows: slot -> cfg. Arm cfg: dict(kind in V/O/R/F, layers, t0, nw, rank, wq). Probe rows (Exp 0): every layer."""

    def __init__(s, NL, H, Hk, dev, seed=185):
        s.NL, s.H, s.Hk, s.REP, s.dev, s.seed = NL, H, Hk, H // Hk, dev, seed
        s.arms = {}; s.probe = []; s.dinit = {}; s.n = {}; s.live = set(); s.step_no = 0
        s.L = {}       # layer -> dict(rows=tensor, idx={slot: i}, D, qbuf, qn, cfg list)
        s.P = {}       # probe state per layer
        s.astats = {}  # slot -> accumulated arm stats
        s.pstats = {}  # probe outputs
        s.wq = 64

    # ---- registration (after admission, before the first step)
    def add_arm(s, slot, cfg):
        s.arms[slot] = dict(cfg); s.astats[slot] = dict(writes=0, eV=0.0, rem=0.0, e2=0.0, d2=0.0, alpha_gt1=0, heads=0, dnorm_end=None)

    def add_probe(s, slot): s.probe.append(slot)

    def finalize(s, MF):
        for j in range(s.NL):
            rows = sorted(r for r, c in s.arms.items() if j in c['layers'])
            if rows:
                wq = max(s.arms[r].get('wq', 64) for r in rows)
                s.L[j] = dict(rows=torch.tensor(rows, device=s.dev), idx={r: i for i, r in enumerate(rows)}, D=torch.zeros(len(rows), s.H, K, V, device=s.dev),
                              qbuf=torch.zeros(len(rows), s.Hk, wq, K, device=s.dev), qn=torch.zeros(len(rows), dtype=torch.long), wq=wq, on=torch.zeros(len(rows), dtype=torch.bool))
            if s.probe:
                n = len(s.probe); assert s.wq >= max(RANKS), 'probe query window must hold the largest capture rank'
                s.P[j] = dict(rows=torch.tensor(s.probe, device=s.dev), E=torch.zeros(n, s.H, K, V, device=s.dev), U=torch.zeros(n, s.Hk, K, max(RANKS), device=s.dev),
                              has=torch.zeros(n, dtype=torch.bool, device=s.dev), qbuf=torch.zeros(n, s.Hk, s.wq, K, device=s.dev), qn=torch.zeros(n, dtype=torch.long),
                              xr=torch.zeros(n, s.H, NLAG, V, device=s.dev), xn=torch.zeros(n, dtype=torch.long),
                              lag=torch.zeros(n, s.H, NLAG + 1, dtype=torch.float64, device=s.dev), lagc=torch.zeros(n, s.H, NLAG + 1, dtype=torch.float64, device=s.dev),
                              lagn=torch.zeros(n, s.H, NLAG + 1, dtype=torch.float64, device=s.dev))
        s.ser = {j: [] for j in s.P}      # per-step probe series (stride 1, fp16 on CPU at the end)
        s.active = bool(s.L) or bool(s.P)

    def init_D(s, slot, seed, eps, layers, f32):
        """G0 gate: D := eps * rms(f32 state of the row, per layer) * N(0,1) (CPU generator: the same tensor as the 'perturb' action)."""
        for j in layers:
            Lj = s.L[j]; i = Lj['idx'][slot]
            Lj['D'][i] = gauss_D(seed, j, s.H, f32[j]).to(s.dev) * eps
            Lj['on'][i] = True

    # ---- per GDN layer call (eager), wraps the engine's step for layer j
    def layer(s, j, qc, kc, gc, bc, o, d, SS, l2, m, run_kernel, te_all):
        Lj = s.L.get(j); Pj = s.P.get(j)
        if Lj is None and Pj is None: return run_kernel()
        Hh, Hk, REP = s.H, s.Hk, s.REP
        q = qc.view(m, Hk, K).float(); k = kc.view(m, Hk, K).float()
        if l2: q = l2n(q); k = l2n(k)
        q = q * (K ** -0.5)
        a = gc.view(m, Hh).float().exp(); be = bc.view(m, Hh).float()
        run_kernel()
        s.mode_c = d['mode'].tolist()
        X = SS[:m].reshape(m, Hh, K, V)
        ov = o.view(m, Hh, V)
        if Lj is not None: s._arms_layer(j, Lj, q, k, a, be, ov, X, d, te_all)
        if Pj is not None: s._probe_layer(j, Pj, q, k, a, be, X, d, te_all)

    def _arms_layer(s, j, Lj, q, k, a, be, ov, X, d, te_all):
        rows = Lj['rows']; slots = rows.tolist(); REP = s.REP
        live = torch.tensor([r in s.live for r in slots], device=s.dev)
        if not bool(live.any()): return
        # query ring (queries up to and including this step): only rows that will need U
        i_live = live.nonzero()[:, 0]
        rec = [i for i in i_live.tolist() if s.arms[slots[i]]['kind'] != 'F' and s.arms[slots[i]]['t0'] - Lj['wq'] <= s.n[slots[i]] < s.arms[slots[i]]['t0'] + s.arms[slots[i]]['nw']]
        if rec:
            ri = torch.tensor(rec, device=s.dev)
            Lj['qbuf'][ri] = torch.cat([Lj['qbuf'][ri][:, :, 1:], q[rows[ri]][:, :, None]], 2); Lj['qn'][ri.cpu()] += 1
        # propagation + read of the correction (rows whose D is on)
        on = (Lj['on'].to(s.dev) & live).nonzero()[:, 0]
        if on.numel():
            ro = rows[on]
            kx = k[ro].repeat_interleave(REP, 1); qx = q[ro].repeat_interleave(REP, 1)
            AD = apply_A(Lj['D'][on], kx, a[ro], be[ro])
            corr = read_out(AD, qx)
            ov[ro] = (ov[ro].float() + corr).to(ov.dtype)
            Lj['D'][on] = AD
        # removals at writes inside the window (mode-1 rows)
        win = [i for i in i_live.tolist() if s.arms[slots[i]]['t0'] <= s.n[slots[i]] < s.arms[slots[i]]['t0'] + s.arms[slots[i]]['nw']
               and s.mode_c[slots[i]] == 1]
        if not win: return
        wi = torch.tensor(win, device=s.dev); ia = rows[wi]
        E = dec_O(s._L[j], d, ia, te_all[ia], j) - X[ia]
        byk = {}
        for i in win:
            c = s.arms[slots[i]]; byk.setdefault((c['kind'], c.get('rank', 8), c.get('wq', 64)), []).append(i)
        for (kind, rk, wq), ii in byk.items():
            sel = torch.tensor([win.index(i) for i in ii], device=s.dev); it = torch.tensor(ii, device=s.dev)
            Ek = E[sel]; U = W = None
            if kind != 'F':
                U = subspace(Lj['qbuf'][it][:, :, -wq:], rk).repeat_interleave(REP, 1)
                if kind == 'R':
                    g = torch.Generator(device=s.dev); g.manual_seed((s.seed * 1000003 + j * 7919 + s.step_no) & 0x7FFFFFFF)
                    W = rand_subspace(len(ii), s.H, rk, g, s.dev)
            dE, st = removal(Ek, U, kind, W)
            Lj['D'][it] -= dE; Lj['on'][it.cpu()] = True
            for x, i in enumerate(ii):
                A = s.astats[slots[i]]; A['writes'] += 1; A['heads'] += s.H
                for nm in ('eV', 'rem', 'e2', 'd2'): A[nm] += float(st[nm][x].sum())
                A['alpha_gt1'] += int((st['alpha'][x] > 1).sum())

    def _probe_layer(s, j, Pj, q, k, a, be, X, d, te_all):
        rows = Pj['rows']; slots = rows.tolist(); REP = s.REP
        live = torch.tensor([r in s.live and s.mode_c[r] == 1 for r in slots], device=s.dev)
        if not bool(live.any()): return
        qx = q[rows].repeat_interleave(REP, 1); kx = k[rows].repeat_interleave(REP, 1); ar = a[rows]; br = be[rows]
        r = read_vec(qx, kx, ar, br)                                   # read vector of THIS step (first consumer of the previous write's residual)
        rec = {}
        h_ok = Pj['has'] & live
        if bool(h_ok.any()):
            E = Pj['E']; r2 = (r * r).sum(-1)
            x = torch.einsum('nhk,nhkv->nhv', r, E)                    # read-visible part of the previous residual, E_{t}^T r_{t+1}
            xq = torch.einsum('nhk,nhkv->nhv', qx, E)                  # the same with q_{t+1} directly (the wrong first consumer)
            e2 = (E * E).sum((-2, -1))
            rec.update(e2=e2, r2=r2, vis2=(x * x).sum(-1), visq2=(xq * xq).sum(-1), iso=e2 * r2 / K)
            Ux = Pj['U'].repeat_interleave(REP, 1)
            g = torch.Generator(device=s.dev); g.manual_seed((s.seed * 7 + j * 104729 + s.step_no) & 0x7FFFFFFF)
            Wr = rand_subspace(len(slots), s.H, max(RANKS), g, s.dev)
            for rk in RANKS:
                Ur = Ux[..., :rk]; rres = r - (Ur @ (Ur.transpose(-1, -2) @ r[..., None]))[..., 0]
                xr_ = torch.einsum('nhk,nhkv->nhv', rres, E); rec[f'resV{rk}'] = (xr_ * xr_).sum(-1)
                rec[f'rcap{rk}'] = ((Ur.transpose(-1, -2) @ r[..., None])[..., 0] ** 2).sum(-1) / r2.clamp_min(1e-30)
                Wk = Wr[..., :rk]; wres = r - (Wk @ (Wk.transpose(-1, -2) @ r[..., None]))[..., 0]
                xw = torch.einsum('nhk,nhkv->nhv', wres, E); rec[f'resR{rk}'] = (xw * xw).sum(-1)
            # signed lag correlation of read-visible parts: <x_t, x_{t-l}>, l = 0..NLAG
            xr = Pj['xr']; nx = Pj['xn']
            okm = h_ok
            for l in range(0, NLAG + 1):
                prev = x if l == 0 else xr[:, :, NLAG - l]
                valid = okm & (nx.to(s.dev) >= l)
                dot = (x * prev).sum(-1).double(); nrm = torch.sqrt((x * x).sum(-1) * (prev * prev).sum(-1)).double().clamp_min(1e-30)
                Pj['lag'][:, :, l] += torch.where(valid[:, None], dot, torch.zeros_like(dot))
                Pj['lagc'][:, :, l] += torch.where(valid[:, None], dot / nrm, torch.zeros_like(dot))
                Pj['lagn'][:, :, l] += valid[:, None].double().expand_as(dot)
            Pj['xr'] = torch.where(okm[:, None, None, None], torch.cat([xr[:, :, 1:], x[:, :, None]], 2), xr)
            Pj['xn'] = Pj['xn'] + okm.long().cpu()
        rec.update(a=ar, bk2=br * (kx * kx).sum(-1), live=live[:, None].expand(-1, s.H).float(), has=h_ok[:, None].expand(-1, s.H).float())
        # this step's write: residual + the causal read subspace (queries up to t)
        Pj['qbuf'] = torch.where(live[:, None, None, None], torch.cat([Pj['qbuf'][:, :, 1:], q[rows][:, :, None]], 2), Pj['qbuf'])
        Pj['qn'] += live.long().cpu()
        E = dec_O(s._L[j], d, rows, te_all[rows], j) - X[rows]
        Pj['E'] = torch.where(live[:, None, None, None], E, Pj['E'])
        full = (Pj['qn'] >= s.wq).to(s.dev)
        Pj['U'] = torch.where((live & full)[:, None, None, None], subspace(Pj['qbuf'], max(RANKS)), Pj['U'])
        Pj['has'] = live & full
        Ux = Pj['U'].repeat_interleave(REP, 1); UE = Ux.transpose(-1, -2) @ E          # [n, H, 32, V]
        rec['e2w'] = torch.where((live & full)[:, None], (E * E).sum((-2, -1)), torch.full_like(rec['a'], float('nan')))
        for rk in RANKS: rec[f'ev{rk}'] = torch.where((live & full)[:, None], (UE[:, :, :rk] ** 2).sum((-2, -1)), torch.full_like(rec['a'], float('nan')))
        z = torch.full((len(slots), s.H), float('nan'), device=s.dev)
        s.ser[j].append(torch.stack([rec.get(kk, z).float() for kk in SER_KEYS]).bfloat16())      # bf16: fp32 range (8-bit residual energies underflow fp16)

    def results(s):
        out = dict(arms={str(r): s.astats[r] for r in s.astats})
        for j, Lj in s.L.items():
            for r, i in Lj['idx'].items(): s.astats[r].setdefault('dnorm', {})[j] = float(Lj['D'][i].norm())
        return out

    def probe_arrays(s):
        """{L<j>_ser: [steps, n_keys, n_probe, H] fp32 (bf16 precision) (key order SER_KEYS), L<j>_lag*: [n_probe, H, NLAG + 1]}"""
        out = dict(ser_keys=SER_KEYS)
        for j, ser in s.ser.items():
            if ser: out[f'L{j}_ser'] = torch.stack(ser).float().cpu().numpy()
            Pj = s.P[j]
            for nm in ('lag', 'lagc', 'lagn'): out[f'L{j}_{nm}'] = Pj[nm].cpu().numpy()
        out['probe_slots'] = torch.tensor(s.probe).numpy()
        return out


def gauss_D(seed, j, H, f32_layer):
    """eps-free random D for row-layer: N(0,1) * rms of the row's state (f32_layer [H, K, V]), CPU generator seeded (seed, j)."""
    g = torch.Generator().manual_seed(int(seed) * 100 + j)
    Z = torch.randn(H, K, V, generator=g)
    return Z * float(f32_layer.float().pow(2).mean().sqrt().cpu())


HOOK = None


def install(hook, ls126, d170, GS):
    """replace ls126.step_ls by the br184q quad step with CHK = 1 on the S-plan launch (2-bit O' -> scratch X; codes/o unchanged)
    plus the hook around it; eager only (no CUDA graph)."""
    global HOOK
    HOOK = hook

    def step_ls_h(GS_, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
        hook._L = getattr(hook, '_L', {}); hook._L[j] = L
        te_all = d170.TT.clone() if d170.TT is not None else torch.zeros(m, dtype=torch.int32, device=qc.device)

        def run():
            mode = d['mode']
            GS_.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode, msel=1, chk=True, **d170.kw(j, d))
            L32, d32 = ls126.lay32(L, d, mode.shape[0])
            GS_.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
            d170.after(j)
        hook.layer(j, qc, kc, gc, bc, o, d, SS, l2, m, run, te_all)

    ls126.step_ls = step_ls_h
