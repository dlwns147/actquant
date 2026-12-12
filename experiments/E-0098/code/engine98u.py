"""E-0098 exec_19: engine98u = engine98t (scheduler: one MF-row slice up to 512, continuous refill, tiers; tf32 + VEC-unpack packed g128
attention; host path) + engine98k (exec_15: GGA+PW / S3 / bf16 state codec FUSED into the one-token GDN step, kernel v4 _p1/_p2 with
the 6-bit byte-straddle fix). Import FIRST (before engine98i / hyb93b), after setting E93_MF.
Same storage, codecs, stage rules, sampler as engine98t / engine98k: nothing numerical is new. What engine98u adds:
 1. E98T_K=1 forced (engine98t then imports engine98k before engine98j; FastStore rows become FastStoreK).
 2. Memory: FastStore._scratch allocated the fp32 decode block SS [MF, H, 128, 128] AND, for S2_GGA_PW, a second one SO (engine98j's
    unfused path: O and O + sum p v^T). With the fused v4 kernel SO is never read, so it is not allocated (-1 GiB at MF 512, H 32).
    SS is the per-step pre-encode block between _p1 and _p2 (shared by all 24 GDN layers, not per row of the slice storage).
 3. bytes_row(eng, Tmax, state): per-row bytes for the B / MF formula: packed KV arenas + rings + (fp32 GDN state 0.05 GiB ONLY for
    fp32-state rows; state rows hold codes, FastStore.bytes_per_seq). engine98t's runner counted 0.05 GiB for every row.
INFO records both engines' switches."""
import os
os.environ['E98T_K'] = '1'
import engine98t as ET                              # -> engine98k -> engine98j -> engine98i -> engine98f
import engine98k as EK
import engine98i as EI
import state98f as SF
import packed98 as P
import torch

INFO = dict(t=dict(ET.CFG), k=dict(on=EK.ON, ker=EK.KER, nw=EK.NW, spl=EK.SPLF))
_scr0 = SF.FastStore._scratch


def _scratch_u(s, H):
    if not (EK.ON and EK.KER == 4) or EK.CMP_ON: return _scr0(s, H)
    if s.SS is None: s.SS = torch.zeros(P.MF, H, SF.KD, SF.VD, device=s.dev)       # no SO (unfused path only)
    return s.SS


EK.FastStoreK._scratch = _scratch_u

# ---- 4. (E98U_NOX=1, opt-in; default OFF, see test19) PW rows (S2_GGA_PW: S5 / K3S5 / K2S5) use gdn98u._p1u / _p2u: no fp32 O' block between the passes
# (SS stays allocated: FastStore._before parks it in HF's recurrent_states slot; the kernels no longer touch it). check=True: _p1u still writes O' to the oracle buffer XO, so the
# oracle compares _p2u's codes (recomputed O') against fit_codes(_p1u's O').
NOX = os.environ.get('E98U_NOX', '0') == '1'          # exec_19 test19: slower (5.28 vs 4.81 ms at 512 rows) and not bitwise (aux) -> off
INFO['nox'] = NOX
_fused_k = EK.FastStoreK._fused


def _fused_u(s, args, kw):
    import gdn98u as GU
    sl = s.cur; j = s.cur_j; d = sl.state['S'][j]
    if not (NOX and EK.KER == 4 and s.fast_kind != 'BF16' and 'qp' in d): return _fused_k(s, args, kw)
    (q, k, v, g, beta), l2 = EK._args(args, kw)
    m, T, Hk, DK = k.shape; Hh, DV = v.shape[2], v.shape[3]
    assert T == 1 and DK == SF.KD and DV == SF.VD and Hh % Hk == 0, (k.shape, v.shape)
    qc = q.reshape(m * Hk, DK).contiguous(); kc = k.reshape(m * Hk, DK).contiguous(); vc = v.reshape(m * Hh, DV).contiguous()
    gc = g.reshape(-1).contiguous(); bc = beta.reshape(-1).contiguous()
    o = torch.empty(m * Hh, DV, dtype=v.dtype, device=v.device)
    EK.STATS['fused'] += 1
    L = s.lay[j]; assert L.H == Hh
    chk = bool(s.check)
    if chk:
        XO = torch.empty(m * Hh, DK, DV, device=v.device); XS = torch.empty_like(XO)
        AP = torch.zeros(m, SF.M_PW, Hh, DK, device=v.device); PK = torch.zeros(m, Hh, DK, device=v.device)
        old = {n: d[n].clone() for n in ('qv', 'qvs')}
    else: XO = XS = AP = PK = o
    qa = (d['qp'], d['qps'], d['qv'], d['qvs'])
    nbk = DV // 32; MM = SF.M_PW
    if getattr(s, '_ps', None) is None:
        s._ps = torch.zeros(P.MF * Hh, nbk, DK, device=v.device)
        s._qn = torch.zeros(P.MF * Hh, SF.M_PW, DK, dtype=torch.uint8, device=v.device); s._qns = torch.zeros(P.MF * Hh, SF.M_PW, device=v.device)
    ps, qn, qns = s._ps[:m * Hh], s._qn[:m * Hh], s._qns[:m * Hh]
    auxo = d['aux'].clone(); qv0 = d['qv'][:, 0].contiguous(); qvs0 = d['qvs'][:, 0].contiguous()
    GU._p1u[(m * Hh, nbk)](qc, kc, vc, gc, bc, o, L.meta, d['codes'], d['aux'], L.NB, L.NA, *qa, XO, ps, qn, qns, XS, AP, PK, DK ** -0.5,
                           H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=MM, L2=l2, CHECK=chk, CB=32, WX=chk, num_warps=EK.NW, enable_fp_fusion=False)
    GU._p2u[(m * Hh, nbk)](kc, vc, bc, gc, auxo, qv0, qvs0, L.meta, L.w, d['codes'], d['aux'], L.NB, L.NA, *qa, XO, ps, qn, qns,
                           H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=MM, L2=l2, CB=32, num_warps=EK.NW, enable_fp_fusion=False)
    if chk:
        s._cmp_codec(j, d, XO.view(m, Hh, DK, DV), XS.view(m, Hh, DK, DV))
        s._cmp_queue(j, d, AP, PK, vc.view(m, Hh, DV).float(), old)
    return o.view(m, 1, Hh, DV), s._scratch(Hh)          # SS: HF's recurrent_states slot during the call (set by _before); not read or written here


EK.FastStoreK._fused = _fused_u


def scratch_bytes(eng):
    st = eng.state_store
    if not isinstance(st, SF.FastStore) or st.fast_kind == 'BF16': return 0
    H = max(L.H for L in st.lay.values()); return P.MF * H * SF.KD * SF.VD * 4 + P.MF * H * (SF.VD // 32) * SF.KD * 4


def bytes_row(eng, Tmax, state):
    sb = eng.state_store.bytes_per_seq() if hasattr(eng.state_store, 'bytes_per_seq') else 0
    return P.seq_bytes(eng, P.up(Tmax, 1024)) + (0.05 * 2 ** 30 if state is None else 0) + sb


_build_prev = EI.build


def build(*a, **kw):
    eng, ctx = _build_prev(*a, **kw)
    eng.e98i = dict(eng.e98i, e98u=INFO)
    return eng, ctx


EI.build = build
