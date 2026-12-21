"""E-0188 hook188: stage-1 arms (plan.md v1 + review v1) in the E-0185 forced-window harness (br185 / hook185 engine glue, HX1017 + quad).

Engine facts (codeq/gdn126s.py, verified 12-22, see log.md): per (row, value head) the kernel loads a = exp(g[r*H + h]) and
beta = b[r*H + h] (per-head scalars per token, l.236); q, k of key head h // REP, l2-normalised, q scaled K^-1/2 (l.227-235); the state
tile is [K rows, V columns]; the read o = sum_K st q (contracts the key side, l.283 / 289); the erase om = a (x - beta k (k^T x)) and the
write k delta^T act on the ROWS (key side, l.287-293 / 296); every value-column block cb is processed independently (l.276 loop), so no
transition mixes value columns. Hence M = S U (U [V, m], value side) obeys the closed recurrence M_t = A_t M_{t-1} + beta k (U^T v)^T.

Channels (all rows forced along the same history; KL(EX || row) per step by br185):
  D-channel (E-0185 'linear removal', no codec change): D <- A_t D every step, o_t += (A_t D_{t-1})^T q_t, at window writes D <- D - dE_t.
    native rank-8 (no energy cap):  F (dE = E), Xn (top-8 oracle Omega, orth), Rn (random rank 8, orth), Vn (top-8 of the past-64 query
      covariance Cp, orth = E-0185 V without cap), Vs (s * Vn, s frozen from calibration), OBn (top-8 of Omega_bar, orth),
      CpQ (QERA with Cp), ObQ (QERA with Omega_bar), ES (QERA with I = SVD_8(E)), XQ (QERA with the oracle Omega), CR (rank 1 along the
      current query q_n: local timing control)
    matched-energy attribution set 'mk' (r46 rule: ONE per-head target per write shared by the set's rows of the same history =
      min over rows of (8/128 ||E_row||^2, energy each projection basis X, R, V, OB, ES(row) can remove from that row's residual)):
      mX, mR, mV, mOB, mES (ordered bases, hook185.matched_removal), mObQ (Omega_bar-QERA correction scaled down to the target if larger)
    value-side matched set 'mv' (rho = m/V = 4/128; same rule over the bases Lor, Lc, Lw, Lrand): projection E U U^T (energy-matched)
  Sidecar (read-time, state untouched): SC{or,c,w} ideal fp32 M (init M = S_eff U at t0, S_eff = decoded O + PW terms, the state the
    kernel reads), SC8{or,c,w} = the same with M stored int8 (one fp16 scale per column) after every update. o_t += U (M_t^T q - U^T o_t).
    Diagnostic (ideal rows): the post-hoc projection read U U^T (A D^F)^T q with the unapplied full-removal shadow D^F of the same row
    (equal to the sidecar up to the PW fp8 rounding the codec residual does not contain).
  H3 (read-time only, before the output norm, state writes unchanged): z = (A_t O_{t-1})^T q (codec base read, no PW / current write),
    c = (A_t D^F_{t-1})^T q (shadow); H3g gamma_h z (frozen), H3pool gamma z, H3par parallel oracle, H3perp c - par.
  CAL (calibration rows, no correction): V-scale aggregates <G E, G D_V>, ||G D_V||^2, ||G E||^2 (oracle future reads G, D_V = V V^T E)
    and H3 moments z.c, |z|^2, |c|^2 per (layer, head).
Per-arm statistics (h186 scoring): e2, removed, rE = ||G E||^2, rdE = ||G dE||^2, rRem = ||G (E - dE)||^2 over the 64 recorded future
reads (true read-error reduction = 1 - rRem / rE, cross terms included), shared target and shortfall.
"""
import os, torch
import hook185 as H5
from hook185 import K, V, HOR, l2n, apply_A, read_out, oracle_reads, matched_removal, dec_O, _T
import lib188 as L8

NATIVE = ('F', 'Xn', 'Rn', 'Vn', 'Vs', 'OBn', 'CpQ', 'ObQ', 'ES', 'XQ', 'CR')
MK = ('mX', 'mR', 'mV', 'mOB', 'mES', 'mObQ')
MV = ('Lor', 'Lc', 'Lw', 'Lrand')
DK = NATIVE + MK + MV
SC = ('SCor', 'SCc', 'SCw', 'SC8or', 'SC8c', 'SC8w')
H3K = ('H3g', 'H3par', 'H3perp', 'H3pool')
SHADOW = SC + H3K + ('CAL',)
ALL = DK + SHADOW
EXACT = os.environ.get('E188_EXACT', '0') == '1'      # exact host eigh for every top-r (CPU tests); GPU runs use batched subspace iteration
# v2 (speed fix, arm math unchanged; log.md 12-22): every per-write top-r eigenproblem of a layer step is queued in ONE lib188.EigBatch (start
# blocks drawn in v1's generator order), Cholesky info checks are deferred (one sync per 32 steps), history records / calibration constants
# / value bases live on the GPU from finalize, statistics accumulate on the GPU (read once by results()), index tensors are cached.


def hist_bases(F, j, n, Hh, REP, rank, m, consts, lor, seed, step_no, dev, oracle=True, eb=None, sink=None):
    """bases of history record F (q, k [T, NL, Hk, K], a, b [T, NL, H], n0) for the write at step n of layer j.
    WRITE-TIME part uses only record entries <= n (queries up to the current read) and calibration constants; the ORACLE part
    (oracle=True) uses the next HOR reads. Separate generators, write-time drawn first, so the oracle part cannot change the write-time
    bases (test188 T3). eb: a lib188.EigBatch the top-r problems (V, OBt, X) are queued in (entries are int handles until eb_fill after
    eb.run()); None = solved here (v1 behaviour)."""
    own = eb is None
    if own: eb = L8.EigBatch(EXACT, sink)
    i0 = n + 1 - F['n0']
    assert i0 >= 64 and F['q'].shape[0] >= i0 + HOR, ('record does not cover', n, F['n0'], F['q'].shape)
    gw = torch.Generator(device=dev); gw.manual_seed((seed * 1000003 + j * 7919 + step_no) & 0x7FFFFFFF)
    Qp = F['q'][i0 - 64:i0, j].to(dev).double().repeat_interleave(REP, 1).transpose(0, 1)     # [H, 64, K] past queries incl. q_n
    Cp = Qp.transpose(-1, -2) @ Qp
    B = dict(Cp=Cp)
    B['V'] = eb.add(Cp, rank, gen=gw)
    if consts is not None:
        B['OB'] = L8.omega_bar(Cp, consts['Opool'][j].to(dev).double(), consts['nnls'][j].to(dev).double())
        B['OBt'] = eb.add(B['OB'], rank, gen=gw)
        B['Lc'] = consts['Lc'][j][..., :m].to(dev).double(); B['Lw'] = consts['Lw'][j][..., :m].to(dev).double()
    B['R'] = L8.rand_basis(1, Hh, rank, gw, dev, sink)[0].double()
    B['Lrand'] = L8.rand_basis(1, Hh, m, gw, dev, sink)[0].double()                                    # [H, V(=K), m]
    B['qn'] = l2n(F['q'][i0 - 1, j].to(dev).double().repeat_interleave(REP, 0))[..., None]   # current read q_n [H, K, 1]
    if lor is not None: B['Lor'] = lor[j][..., :m].to(dev).double()                          # oracle (same-window Fisher)
    if oracle:
        go = torch.Generator(device=dev); go.manual_seed((seed * 999331 + j * 104729 + step_no) & 0x7FFFFFFF)
        q = F['q'][i0:i0 + HOR, j].to(dev).float().repeat_interleave(REP, 1); kk = F['k'][i0:i0 + HOR, j].to(dev).float().repeat_interleave(REP, 1)
        Gm = oracle_reads(q, kk, F['a'][i0:i0 + HOR, j].to(dev).float(), F['b'][i0:i0 + HOR, j].to(dev).float()).double()   # [H, HOR, K]
        B['Gm'] = Gm; B['Om'] = Gm.transpose(-1, -2) @ Gm
        B['X'] = eb.add(B['Om'], rank, gen=go)
    if own: eb_fill(B, eb.run())
    return B


def eb_fill(B, eb):
    for kk in ('V', 'OBt', 'X'):
        if isinstance(B.get(kk), int): B[kk] = eb.get(B[kk])
    return B


def arm_dE(kind, E, B, rank, s_V=None, ridge=1e-6, gen=None):
    """native-arm correction dE [H, K, V] (fp64) of residual E for a D-channel kind (not the matched sets)"""
    E = E.double()
    if kind == 'F': return E
    if kind == 'Xn': return L8.proj(B['X'], E)
    if kind == 'Rn': return L8.proj(B['R'], E)
    if kind == 'Vn': return L8.proj(B['V'], E)
    if kind == 'Vs': return s_V * L8.proj(B['V'], E)
    if kind == 'OBn': return L8.proj(B['OBt'], E)
    if kind == 'CR': return L8.proj(B['qn'], E)
    if kind == 'CpQ': return L8.qera(E, B['Cp'], rank, ridge, EXACT, gen)[0]
    if kind == 'ObQ': return L8.qera(E, B['OB'], rank, ridge, EXACT, gen)[0]
    if kind == 'XQ': return L8.qera(E, B['Om'], rank, ridge, EXACT, gen)[0]
    if kind == 'ES':
        Hh = E.shape[0]; I = torch.eye(K, dtype=E.dtype, device=E.device).expand(Hh, K, K)
        return L8.qera(E, I, rank, 0.0, EXACT, gen)[0]
    raise ValueError(kind)


def es_basis(E, rank, gen=None):
    """ordered top-rank left singular vectors of E (the mES basis) [H, K, r]"""
    E = E.double(); return L8.topk_eig(E @ E.transpose(-1, -2), rank, exact=EXACT, gen=gen)


QK = {'CpQ': ('Cp', 1e-6), 'ObQ': ('OB', 1e-6), 'XQ': ('Om', 1e-6), 'ES': (None, 0.0)}     # native QERA kinds: Omega key, ridge (= arm_dE)


def qera_prep_kind(kind, E, B, rank, eb, gen):
    """arm_dE's QERA call for kind, split (lib188.qera_prep / qera_finish) so that its eigenproblem joins the layer step's EigBatch"""
    nm, ridge = QK[kind]; E = E.double()
    Om = B[nm] if nm else torch.eye(K, dtype=E.dtype, device=E.device).expand(E.shape[0], K, K)
    return L8.qera_prep(E, Om, rank, ridge, eb, gen)


def mk_target(Es, Bs, rank):
    """shared per-head target over the rows' residuals Es (list of [H, K, V]) and the projection bases Bs (list per row of dicts name -> [H, K, r]):
    min over rows of (rank/K ||E||^2, energy of each basis)"""
    T = None
    for E, bb in zip(Es, Bs):
        E = E.double(); t = (E * E).sum((-2, -1)) * (rank / K)
        for Bk in bb.values():
            c = Bk.transpose(-1, -2) @ E; t = torch.minimum(t, (c * c).sum((-2, -1)))
        T = t if T is None else torch.minimum(T, t)
    return T


def mv_target(Es, Us, m):
    T = None
    for E, uu in zip(Es, Us):
        E = E.double(); t = (E * E).sum((-2, -1)) * (m / V)
        for U in uu.values():
            c = E @ U; t = torch.minimum(t, (c * c).sum((-2, -1)))
        T = t if T is None else torch.minimum(T, t)
    return T


def cap_energy(D, T):
    """scale D [H, K, V] per head down to energy T when larger (mObQ: energy-capped QERA)"""
    e = (D * D).sum((-2, -1)); f = torch.where(e > T, torch.sqrt(T / e.clamp_min(1e-300)), torch.ones_like(e))
    return D * f[:, None, None]


ACC = ('e2', 'rem', 'rE', 'rdE', 'rRem', 'target', 'shortfall_heads')      # per D-row write statistics (GPU fp64 accumulators, v2)


class Hook:
    def __init__(s, NL, H, Hk, dev, seed=188, rank=8, m=4, consts=None):
        s.NL, s.H, s.Hk, s.REP, s.dev, s.seed, s.rank, s.m = NL, H, Hk, H // Hk, dev, seed, rank, m
        s.arms = {}; s.n = {}; s.live = set(); s.step_no = 0; s._L = {}; s.fut = {}; s.lor = {}; s.ss = None; s.mode_c = None
        s.C = torch.load(consts, map_location='cpu', weights_only=False) if consts else None
        s.st = {}; s._bc = {}
        s.acc = {}; s.accL = {}; s.acc2 = {}; s._idx = {}; s._U = {}; s.sink = []; s.bad = None; s.Cd = None; s.lord = {}

    def add_arm(s, slot, cfg):
        assert cfg['kind'] in ALL, cfg['kind']
        s.arms[slot] = dict(cfg)
        s.st[slot] = dict(kind=cfg['kind'], writes=0, reads=0, e2=0.0, rem=0.0, target=0.0, rE=0.0, rdE=0.0, rRem=0.0, shortfall_heads=0, heads=0,
                          L_e2=[0.0] * s.NL, L_rE=[0.0] * s.NL, L_rRem=[0.0] * s.NL)

    def finalize(s, MF=None):
        import numpy as np
        for r, c in s.arms.items():
            f = c.get('fut')
            if f and f not in s.fut:
                z = np.load(f); s.fut[f] = dict(n0=int(z['n0']), q=torch.tensor(z['q']), k=torch.tensor(z['k']), a=torch.tensor(z['a']), b=torch.tensor(z['b']))
            if c.get('lor') and c['lor'] not in s.lor: s.lor[c['lor']] = torch.load(c['lor'], map_location='cpu', weights_only=False)['U']
        # v2: records on the GPU (as hook185.finalize; v1 kept them on the host: every layer step gathered strided slices on the CPU with the
        # intra-op thread pool and copied them with a blocking H2D); constants and value bases converted ONCE to device fp64 (same values)
        for f, F in s.fut.items():
            s.fut[f] = {kk: (vv.to(s.dev) if torch.is_tensor(vv) else vv) for kk, vv in F.items()}
        for lp, U in s.lor.items(): s.lord[lp] = U.to(s.dev).double()
        if s.C is not None:
            s.Cd = dict(Opool=s.C['Opool'].to(s.dev).double(), nnls=s.C['nnls'].to(s.dev).double(), Lc=s.C['Lc'].to(s.dev).double(),
                        Lw=s.C['Lw'].to(s.dev).double(), gamma=s.C['gamma'].to(s.dev).float())
        s.Lj = {}
        for j in range(s.NL):
            rows = sorted(s.arms)
            if not rows: continue
            dr = [r for r in rows if s.arms[r]['kind'] in DK]; sr = [r for r in rows if s.arms[r]['kind'] in SHADOW]
            cr = [r for r in rows if s.arms[r]['kind'] in SC]
            s.Lj[j] = dict(dr=dr, sr=sr, cr=cr,
                           D=torch.zeros(len(dr), s.H, K, V, device=s.dev), Don=torch.zeros(len(dr), dtype=torch.bool),
                           DF=torch.zeros(len(sr), s.H, K, V, device=s.dev), Op=torch.zeros(len(sr), s.H, K, V, device=s.dev),
                           Opok=torch.zeros(len(sr), dtype=torch.bool),
                           M=torch.zeros(len(cr), s.H, K, s.m, device=s.dev, dtype=torch.float64), Mon=torch.zeros(len(cr), dtype=torch.bool))
        for r in s.arms:
            s.acc[r] = torch.zeros(len(ACC), dtype=torch.float64, device=s.dev); s.accL[r] = torch.zeros(s.NL, 3, dtype=torch.float64, device=s.dev)
        s.cal = {}
        s.active = bool(s.arms)

    def ix(s, lst):
        """cached device index tensor (v1 built one per call: a blocking H2D copy each)"""
        t = tuple(lst)
        if t not in s._idx: s._idx[t] = torch.tensor(lst, device=s.dev)
        return s._idx[t]

    def U_of(s, r, j):
        if (r, j) not in s._U:
            c = s.arms[r]; src = c['kind'].replace('SC8', '').replace('SC', '')
            if src == 'or': s._U[(r, j)] = s.lor[c['lor']][j][..., :s.m].to(s.dev).double()
            else: s._U[(r, j)] = s.C['L' + src][j][..., :s.m].to(s.dev).double()
        return s._U[(r, j)]

    def _calacc(s, r, key, val):
        d = s.cal.setdefault(r, {})
        d[key] = d.get(key, 0) + val.double()          # v2: stays on the device (fp64 adds in the same order as v1's host adds)

    def _acc2(s, r, key, val):
        d = s.acc2.setdefault(r, {})
        d[key] = d.get(key, 0) + val.double()

    def _consts(s):
        return None if s.C is None else s.Cd

    # ---- per GDN layer call
    def layer(s, j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run_kernel, te_all):
        Lj = s.Lj.get(j)
        if Lj is None: return run_kernel()
        Hh, Hk, REP = s.H, s.Hk, s.REP
        n_of = lambda r: s.n[r]
        t0 = lambda r: s.arms[r]['t0']; nw = lambda r: s.arms[r]['nw']
        live = lambda r: r in s.live
        # (1) sidecar init before the kernel at t0: M = S_eff U (decoded O + PW terms = the state this step's kernel reads)
        ini = [i for i, r in enumerate(Lj['cr']) if live(r) and n_of(r) == t0(r) and not bool(Lj['Mon'][i])]
        if ini:
            import br184b as B
            rr = [Lj['cr'][i] for i in ini]
            Se = B.eff_state(s.ss, d, j, rr).double()
            for z, i in enumerate(ini):
                Lj['M'][i] = Se[z] @ s.U_of(rr[z], j); Lj['Mon'][i] = True
        with _T('kernel'): run_kernel()
        s.mode_c = d['mode'].tolist()
        q = qc.view(m, Hk, K).float(); k = kc.view(m, Hk, K).float()
        if l2: q = l2n(q); k = l2n(k)
        q = q * (K ** -0.5)
        a = gc.view(m, Hh).float().exp(); be = bc.view(m, Hh).float(); v = vc.view(m, Hh, V).float()
        X = SS[:m].reshape(m, Hh, K, V); ov = o.view(m, Hh, V)
        qx = lambda r: q[r].repeat_interleave(REP, 0); kx = lambda r: k[r].repeat_interleave(REP, 0)
        # (2) D-channel carry + read
        on = [i for i, r in enumerate(Lj['dr']) if live(r) and bool(Lj['Don'][i])]
        if on:
            ri = s.ix(on); ro = s.ix([Lj['dr'][i] for i in on])
            AD = apply_A(Lj['D'][ri], k[ro].repeat_interleave(REP, 1), a[ro], be[ro])
            ov[ro] = (ov[ro].float() + read_out(AD, q[ro].repeat_interleave(REP, 1))).to(ov.dtype)
            Lj['D'][ri] = AD
        # (3) shadow rows: D^F carry, c, z; H3 corrections; CAL moments
        cvec = {}
        sh = [i for i, r in enumerate(Lj['sr']) if live(r) and n_of(r) >= t0(r)]
        if sh:
            ri = s.ix(sh); ro = s.ix([Lj['sr'][i] for i in sh])
            kk_ = k[ro].repeat_interleave(REP, 1); qq_ = q[ro].repeat_interleave(REP, 1)
            AD = apply_A(Lj['DF'][ri], kk_, a[ro], be[ro]); Lj['DF'][ri] = AD
            c_ = read_out(AD, qq_)
            z_ = read_out(apply_A(Lj['Op'][ri], kk_, a[ro], be[ro]), qq_)
            for z, i in enumerate(sh):
                r = Lj['sr'][i]; kd = s.arms[r]['kind']; cvec[r] = c_[z]
                if kd in H3K and bool(Lj['Opok'][i]):
                    g = None
                    if kd == 'H3g': g = s.Cd['gamma'][j]
                    if kd == 'H3pool': g = torch.full((Hh,), float(s.C['gamma_pool']), device=s.dev)
                    corr = L8.h3_corr(kd, z_[z], c_[z], g)
                    ov[r] = (ov[r].float() + corr).to(ov.dtype)
                    St = s.st[r]; St['reads'] += 1
                    s._acc2(r, 'c2', (c_[z] ** 2).sum()); s._acc2(r, 'res2', ((c_[z] - corr) ** 2).sum())
                if kd == 'CAL' and bool(Lj['Opok'][i]) and n_of(r) < t0(r) + nw(r):
                    s._calacc(r, f'zc{j}', (z_[z] * c_[z]).sum(-1)); s._calacc(r, f'zz{j}', (z_[z] ** 2).sum(-1)); s._calacc(r, f'cc{j}', (c_[z] ** 2).sum(-1))
        # (4) sidecars
        for i, r in enumerate(Lj['cr']):
            if not (live(r) and bool(Lj['Mon'][i]) and n_of(r) >= t0(r)): continue
            U = s.U_of(r, j)
            Mn = L8.sidecar_step(Lj['M'][i], kx(r).double(), a[r].double(), be[r].double(), v[r].double(), U)
            corr = L8.sidecar_corr(Mn, U, qx(r).double(), ov[r].double())
            St = s.st[r]
            if r in cvec:      # diagnostic: post-hoc projection read with the unapplied full-removal shadow
                cp = (cvec[r].double()[..., None, :] @ U @ U.transpose(-1, -2))[..., 0, :]
                s._acc2(r, 'sc_mis2', ((corr - cp) ** 2).sum()); s._acc2(r, 'sc_proj2', (cp ** 2).sum()); s._acc2(r, 'sc_corr2', (corr ** 2).sum())
            ov[r] = (ov[r].float() + corr.float()).to(ov.dtype)
            Lj['M'][i] = L8.q8(Mn) if s.arms[r]['kind'].startswith('SC8') else Mn
            St['reads'] += 1
        # (5) window writes
        need = []
        for r in s.arms:
            if not live(r) or s.mode_c[r] != 1: continue
            kd = s.arms[r]['kind']; n_ = n_of(r)
            if kd in DK and t0(r) <= n_ < t0(r) + nw(r): need.append(r)
            elif kd in SHADOW and t0(r) - 1 <= n_ < t0(r) + nw(r): need.append(r)
        if not need: return s._endstep(j)
        ni = s.ix(need); Xn_ = X[ni].clone()
        with _T('decE'): Od = dec_O(s._L[j], d, ni, te_all[ni], j)
        E = Od - Xn_; Eof = {r: E[z] for z, r in enumerate(need)}
        # shadow rows: O_prev for z at the next step; D^F -= E inside the window
        for i, r in enumerate(Lj['sr']):
            if r not in Eof: continue
            z = need.index(r); Lj['Op'][i] = Od[z]; Lj['Opok'][i] = True
            if n_of(r) >= t0(r): Lj['DF'][i] -= E[z]
        dws = [r for r in need if s.arms[r]['kind'] in DK or s.arms[r]['kind'] == 'CAL']
        dws = [r for r in dws if n_of(r) >= t0(r)]
        if not dws: return s._endstep(j)
        byh = {}
        for r in dws: byh.setdefault(s.arms[r]['fut'], []).append(r)
        gq = torch.Generator(device=s.dev); gq.manual_seed((s.seed * 7 + j * 31 + s.step_no) & 0x7FFFFFFF)
        perm = torch.randperm(V, generator=gq, device=s.dev)
        # phase A (v2): every eigenproblem of this layer step queued in one EigBatch, generators consumed in v1's order
        # (per history: hist_bases gw / go; then gq: es_basis of each mk row, mObQ's QERA, then the native QERA rows in row order)
        eb = L8.EigBatch(EXACT, s.sink); plan = []
        for f, rows in byh.items():
            n_ = n_of(rows[0]); assert all(n_of(r) == n_ for r in rows)
            lp = next((s.arms[r]['lor'] for r in rows if s.arms[r].get('lor')), None)
            with _T('bases'): B = hist_bases(s.fut[f], j, n_, Hh, REP, s.rank, s.m, s._consts(), s.lord.get(lp) if lp else None, s.seed, s.step_no, s.dev,
                                             eb=eb, sink=s.sink)
            mk = [r for r in rows if s.arms[r]['kind'] in MK]
            esb = {}
            for r in mk:
                Er = Eof[r].double(); esb[r] = eb.add(Er @ Er.transpose(-1, -2), s.rank, gen=gq)
            qp = {}
            for r in mk:
                if s.arms[r]['kind'] == 'mObQ': qp[r] = L8.qera_prep(Eof[r].double(), B['OB'], s.rank, 1e-6, eb, gq)
            for r in rows:
                if s.arms[r]['kind'] in QK: qp[r] = qera_prep_kind(s.arms[r]['kind'], Eof[r], B, s.rank, eb, gq)
            plan.append((f, rows, B, mk, esb, qp))
        with _T('eig'): eb.run()
        for f, rows, B, mk, esb, qp in plan:
            eb_fill(B, eb); esb = {r: eb.get(h) for r, h in esb.items()}
            Gm = B['Gm']
            rd = lambda Z: torch.einsum('hsk,hkv->hsv', Gm, Z.double()).pow(2).sum((-2, -1))
            dE = {}; tgt = {}
            # matched sets
            if mk:
                T = mk_target([Eof[r] for r in mk], [dict(X=B['X'], R=B['R'], V=B['V'], OB=B['OBt'], ES=esb[r]) for r in mk], s.rank)
                for r in mk:
                    kd = s.arms[r]['kind']; Er = Eof[r].double()
                    if kd == 'mObQ': dE[r] = cap_energy(L8.qera_finish(qp[r], eb)[0], T)
                    else:
                        Bk = dict(mX=B['X'], mR=B['R'], mV=B['V'], mOB=B['OBt'], mES=esb[r])[kd]
                        dE[r] = matched_removal(Er[None], Bk[None], T[None], perm)[0][0]
                    tgt[r] = T
            mv = [r for r in rows if s.arms[r]['kind'] in MV]
            if mv:
                Us = dict(Lor=B.get('Lor'), Lc=B['Lc'], Lw=B['Lw'], Lrand=B['Lrand'])
                Us = {kk: u for kk, u in Us.items() if u is not None}
                T = mv_target([Eof[r] for r in mv], [Us for _ in mv], s.m)
                for r in mv:
                    dE[r] = L8.vmatched(Eof[r].double()[None], Us[s.arms[r]['kind']][None], T[None], perm)[0][0]; tgt[r] = T
            for r in rows:
                kd = s.arms[r]['kind']; Er = Eof[r].double()
                if kd in QK: dE[r] = L8.qera_finish(qp[r], eb)[0]
                elif kd in NATIVE: dE[r] = arm_dE(kd, Er, B, s.rank, s_V=float(s.C['s_V']) if s.C is not None else None, gen=gq)
                if kd == 'CAL':       # V-scale aggregates with the oracle reads (calibration histories only)
                    DV = L8.proj(B['V'], Er); GE = torch.einsum('hsk,hkv->hsv', Gm, Er); GD = torch.einsum('hsk,hkv->hsv', Gm, DV)
                    s._calacc(r, f'gegd{j}', (GE * GD).sum((-2, -1))); s._calacc(r, f'gd2{j}', (GD * GD).sum((-2, -1))); s._calacc(r, f'ge2{j}', (GE * GE).sum((-2, -1)))
                    continue
                if r not in dE: continue
                i = Lj['dr'].index(r)
                Lj['D'][i] -= dE[r].float(); Lj['Don'][i] = True
                St = s.st[r]; e2 = (Er * Er).sum((-2, -1)); rem = (dE[r] * dE[r]).sum((-2, -1))
                rE, rdE, rR = rd(Er), rd(dE[r]), rd(Er - dE[r])
                St['writes'] += 1; St['heads'] += Hh
                z0 = torch.zeros((), dtype=torch.float64, device=s.dev)
                tg, sf = ((tgt[r].sum(), (rem < 0.98 * tgt[r]).sum().double()) if r in tgt else (z0, z0))
                s.acc[r] += torch.stack([e2.sum(), rem.sum(), rE.sum(), rdE.sum(), rR.sum(), tg, sf])
                s.accL[r][j] += torch.stack([e2.sum(), rE.sum(), rR.sum()])
        return s._endstep(j)

    def _endstep(s, j):
        """deferred Cholesky info check: reduce on the device every layer, one host sync every 32 steps (and in results())"""
        s.bad = L8.check_sink(s.sink, s.bad)
        if j == s.NL - 1 and s.step_no % 32 == 0: s.check()

    def check(s):
        s.bad = L8.check_sink(s.sink, s.bad)
        assert s.bad is None or not bool(s.bad), 'E-0188 hook: a Cholesky factorisation failed (non-PD Gram / Omega) - v1 raised here'

    def results(s):
        s.check()
        for r, St in s.st.items():
            if r not in s.acc: continue
            a = s.acc[r].tolist(); L = s.accL[r].tolist()
            for kk, x in zip(ACC, a): St[kk] = x
            St['shortfall_heads'] = int(round(St['shortfall_heads']))
            St['L_e2'] = [x[0] for x in L]; St['L_rE'] = [x[1] for x in L]; St['L_rRem'] = [x[2] for x in L]
            for kk, x in s.acc2.get(r, {}).items(): St[kk] = float(x)
        out = dict(arms={str(r): s.st[r] for r in s.st})
        if s.cal: out['cal'] = {str(r): {kk: v.cpu().tolist() for kk, v in d.items()} for r, d in s.cal.items()}
        return out


HOOK = None


def install(hook, ls126, d170, GS):
    """as hook185.install (br184q quad step, CHK = 1 on the S-plan launch) with the value inputs vc passed to the hook; eager only"""
    global HOOK
    HOOK = hook

    def step_ls_h(GS_, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK_, DV, MM, NW, NWC, PER):
        hook._L[j] = L
        te_all = d170.TT.clone() if d170.TT is not None else torch.zeros(m, dtype=torch.int32, device=qc.device)

        def run():
            mode = d['mode']
            GS_.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK_, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode, msel=1, chk=True, **d170.kw(j, d))
            L32, d32 = ls126.lay32(L, d, mode.shape[0])
            GS_.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK_, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
            d170.after(j)
        hook.layer(j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run, te_all)

    ls126.step_ls = step_ls_h
