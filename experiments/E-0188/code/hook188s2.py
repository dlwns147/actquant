"""E-0188 step 2 (review v2) hook: the value-side sidecar SC8c (m = 4, basis L_c frozen from calibration = consts.pt 'Lc') with PACKED
runtime storage, for the funded all-head test. Same recurrence and read as the stage-1 sidecar (hook188 step (4), lib188.sidecar_step /
sidecar_corr; engine facts in hook188's docstring): M = S U [K, m] per head, M_t = A_t M_{t-1} + beta k (U^T v)^T, read o += U (M^T q - U^T o).

Kinds:
  'SCP'  deployable: M is STORED as int8 codes [MF, H, K, m] + one fp16 scale per column [MF, H, 1, m] per GDN layer (these tensors are
         allocated for every row of the slice in finalize = the runtime allocation the byte check reads: 24 x 32 x (128 x 4 + 4 x 2)
         = 399,360 B per row). Every step: dequantise the stored codes -> fp64 step -> read correction -> re-quantise into the codes.
         Init at t0 (before the kernel, as stage 1): M0 = S_eff U, STORED quantised at once (pack_init=True; stage-1 SC8c kept the fp64
         M0 for its first step; pack_init=False reproduces stage-1 SC8c bitwise, test188s2 S1).
  'SCI'  ideal fp64 M (= stage-1 SCc), diagnostic for 8-bit realisability under the reduced widths.
Packed quantiser = lib188.q8 exactly (symmetric RTN, scale = fp16(amax / 127) per column over K): dequant(pack(M)) == q8(M) bitwise
(test188s2 S2), so the packed rows run the stage-1 SC8c arithmetic.
"""
import torch
from hook185 import K, V, l2n, _T
import lib188 as L8

KINDS = ('SCP', 'SCI')


def pack8(M):
    """M [.., K, m] fp64 -> (codes int8 [.., K, m], scale fp16 [.., 1, m]); scale 0 -> codes 0"""
    s = (M.abs().amax(-2, keepdim=True) / 127.0).half()
    sf = s.float(); safe = torch.where(sf > 0, sf, torch.ones_like(sf))
    c = torch.where(sf > 0, torch.round(M / safe).clamp(-127, 127), torch.zeros_like(M)).to(torch.int8)
    return c, s


def unpack8(c, s):
    return c.double() * s.double()


def sidecar_bytes_per_head(m): return K * m * 1 + m * 2


class Hook:
    def __init__(s, NL, H, Hk, dev, m=4, consts=None, pack_init=True):
        s.NL, s.H, s.Hk, s.REP, s.dev, s.m, s.pack_init = NL, H, Hk, H // Hk, dev, m, pack_init
        s.arms = {}; s.n = {}; s.live = set(); s.step_no = 0; s.ss = None; s._L = {}
        s.C = torch.load(consts, map_location='cpu', weights_only=False) if isinstance(consts, str) else consts
        s.st = {}

    def add_arm(s, slot, cfg):
        assert cfg['kind'] in KINDS, cfg['kind']
        assert sorted(cfg['layers']) == list(range(s.NL)), 'E-0188 s2: the sidecar is on ALL heads of all GDN layers'
        s.arms[slot] = dict(cfg); s.st[slot] = dict(kind=cfg['kind'], reads=0, corr2=0.0, init=0)

    def finalize(s, MF):
        s.MF = MF
        s.U = s.C['Lc'][..., :s.m].to(s.dev).double()                    # [NL, H, V, m]
        assert s.U.shape == (s.NL, s.H, V, s.m), s.U.shape
        s.Mc, s.Ms, s.Mi, s.on = {}, {}, {}, {}
        rp = [r for r, c in s.arms.items() if c['kind'] == 'SCP']; ri = [r for r, c in s.arms.items() if c['kind'] == 'SCI']
        for j in range(s.NL):
            if rp:      # runtime storage of the deployable sidecar: every row of the slice (as the engine's state arrays)
                s.Mc[j] = torch.zeros(MF, s.H, K, s.m, dtype=torch.int8, device=s.dev)
                s.Ms[j] = torch.zeros(MF, s.H, 1, s.m, dtype=torch.float16, device=s.dev)
            if ri: s.Mi[j] = {r: torch.zeros(s.H, K, s.m, dtype=torch.float64, device=s.dev) for r in ri}
        s.M0 = {}                                                       # pack_init=False: fp64 M0 for the first step only (stage-1 SC8c)
        s.on = {r: False for r in s.arms}
        s.active = bool(s.arms)

    def alloc_report(s):
        """bytes per row of the packed sidecar tensors (0 if no SCP row)"""
        per = 0; shapes = {}
        for j in s.Mc:
            for nm, t in (('sc_codes', s.Mc[j]), ('sc_scale', s.Ms[j])):
                per += t[0].numel() * t.element_size(); shapes.setdefault(nm, dict(shape=list(t.shape), dtype=str(t.dtype), layers=0))[ 'layers'] += 1
        return dict(sidecar_bytes_per_row=per, tensors=shapes, expected=s.NL * s.H * sidecar_bytes_per_head(s.m) if s.Mc else 0)

    def _get(s, r, j):
        if s.arms[r]['kind'] == 'SCI': return s.Mi[j][r]
        if (r, j) in s.M0: return s.M0.pop((r, j))
        return unpack8(s.Mc[j][r], s.Ms[j][r])

    def _put(s, r, j, M):
        if s.arms[r]['kind'] == 'SCI': s.Mi[j][r] = M; return
        c, sc = pack8(M); s.Mc[j][r] = c; s.Ms[j][r] = sc

    def layer(s, j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run_kernel, te_all):
        rows = [r for r in s.arms if r in s.live]
        if not rows: return run_kernel()
        t0 = lambda r: s.arms[r]['t0']
        ini = [r for r in rows if s.n[r] == t0(r) and not s.on.get((r, j), False)]
        if ini:
            import br184b as B
            Se = B.eff_state(s.ss, d, j, ini).double()
            for z, r in enumerate(ini):
                M0 = Se[z] @ s.U[j]
                if s.arms[r]['kind'] == 'SCP' and not s.pack_init: s.M0[(r, j)] = M0; s._put(r, j, M0)
                else: s._put(r, j, M0)
                s.on[(r, j)] = True; s.st[r]['init'] += 1
        with _T('kernel'): run_kernel()
        q = qc.view(m, s.Hk, K).float(); k = kc.view(m, s.Hk, K).float()
        if l2: q = l2n(q); k = l2n(k)
        q = q * (K ** -0.5)
        a = gc.view(m, s.H).float().exp(); be = bc.view(m, s.H).float(); v = vc.view(m, s.H, V).float()
        ov = o.view(m, s.H, V)
        for r in rows:
            if not (s.on.get((r, j), False) and s.n[r] >= t0(r)): continue
            U = s.U[j]
            Mn = L8.sidecar_step(s._get(r, j), k[r].repeat_interleave(s.REP, 0).double(), a[r].double(), be[r].double(), v[r].double(), U)
            corr = L8.sidecar_corr(Mn, U, q[r].repeat_interleave(s.REP, 0).double(), ov[r].double())
            ov[r] = (ov[r].float() + corr.float()).to(ov.dtype)
            s._put(r, j, Mn)
            St = s.st[r]; St['reads'] += 1; St['corr2'] = St['corr2'] + (corr ** 2).sum()

    def results(s):
        return dict(arms={str(r): {k: (float(v) if torch.is_tensor(v) else v) for k, v in St.items()} for r, St in s.st.items()})


HOOK = None


def install(hook, ls126, d170, GS):
    """= hook188.install (br184q quad step, CHK = 1 on the S-plan launch) with this hook"""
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
