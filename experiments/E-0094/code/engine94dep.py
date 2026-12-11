"""E-0094 exec_10: deployment-sized copies of engine93sw (Dep) and engine93pg (DepPG). Same math, same kernels, same MF-row dense ops; changes only:
 (1) every KV buffer (Kq Ks Km Vq Vs Vm and the raw Ksk Krg Vsk Vrg) has B rows, not ceil(B / MF) * MF (the padded engines allocate whole 32-row slices);
 (2) alloc builds only the final buffers (engine93x / sp2 / sp3 first build 128-wide Bp-row buffers and replace them: an alloc-time transient);
 (3) the decode body writes / reads the buffers for the Br = min(B - r0, MF) real rows only, pads the dense ops back to MF rows (same shapes as the
     padded engine, so the batch-invariant GEMMs see the same shapes) and launches the attention kernel for Br rows (grid A = Br);
 (4) no warm-up backup of the KV buffers before CUDA-graph capture (engine93s._step_s clones 32 rows of Vq / Vs / Vm ...; engine93pg already drops it:
     the body's writes are idempotent for the same inputs).
Requires B <= MF (32): B in {1, 24} here. Dense ops, sampler, prefill, K-group quantization are the parent's code."""
import os
import torch
import engine93x as X
from engine93x import R, SINK, MF, CH, _pad
import engine93sp3 as SP3
from engine93sp3 import wpk, wpv, gat, attn_decode_sk3
import engine93sw as SW
import engine93pg as PG
import k93w4 as W


def _small(B, nl, bf):
    return dict(Ksk=[torch.zeros(B, 8, R, 128, **bf) for _ in range(nl)], Krg=[torch.zeros(B, 8, R, 128, **bf) for _ in range(nl)],
                Vsk=[torch.zeros(B, 8, 16, 128, **bf) for _ in range(nl)], Vrg=[torch.zeros(B, 8, 2 * R, 128, **bf) for _ in range(nl)])


def _zws(s):
    dev = 'cuda'
    if not hasattr(s, 'ws') or s.ws['NCH'] != s.NCH:
        s.ws = dict(NCH=s.NCH, PM=torch.empty(MF * 8, s.NCH, 4, device=dev), PL=torch.empty(MF * 8, s.NCH, 4, device=dev),
                    PA=torch.empty(MF * 8, s.NCH, 4, 2, 128, device=dev), OUT=torch.zeros(MF, 32, 2, 128, device=dev))   # OUT pad rows stay 0


def _step_nobk(s, toks, lens, r0, post=None):
    """engine93s._step_s without the warm-up backup (see module doc 4); K-group quantization after the step as the parent."""
    A = len(toks); dev = 'cuda'; _zws(s)
    tok = _pad(torch.tensor(toks, device=dev), MF); ln = _pad(torch.tensor(lens, device=dev), MF)
    if not s.graphs:
        lg = s._body(r0, tok, ln)
    else:
        if r0 not in s.G:
            st = dict(tok=tok.clone(), ln=ln.clone())
            bk = s._bk_save(r0, st['ln']) if hasattr(s, '_bk_save') else None
            sm = torch.cuda.Stream(); sm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(sm): s._body(r0, st['tok'], st['ln'])
            torch.cuda.current_stream().wait_stream(sm)
            if bk is not None: s._bk_restore(bk)
            gr = torch.cuda.CUDAGraph()
            if s.pool is None: s.pool = torch.cuda.graph_pool_handle()
            with torch.cuda.graph(gr, pool=s.pool): st['out'] = s._body(r0, st['tok'], st['ln'])
            st['g'] = gr; s.G[r0] = st
        st = s.G[r0]; st['tok'].copy_(tok); st['ln'].copy_(ln); st['g'].replay(); lg = st['out']
    P = s.P
    for i, n in enumerate(lens):
        r = r0 + i
        if (n + 1) % R == 0:
            a = n + 1 - R
            for l in range(s.nl):
                f0 = P['fk'][l] if a == 0 else 0
                s._qk_group(l, r, a, P['Krg'][l][r:r + 1, :, f0:R])
        if post is not None: post(r, n)
    return lg[:A].clone()


class Dep(SW.Engine):
    def alloc(s, B, Tmax):
        assert B <= MF, 'B <= 32'
        dev = 'cuda'; nl = s.nl; Bp = MF; bf = dict(device=dev, dtype=torch.bfloat16); i32 = dict(device=dev, dtype=torch.int32)
        s.B = s.Bu = B; s.Tmax = (Tmax + CH - 1) // CH * CH; T = s.Tmax; s.NCH = T // CH; s.G = {}; s.pool = None
        kc = s.kc; P = dict(TMAX=T, kb=[int(x) for x in kc.k_bits], vb=[int(x) for x in kc.v_bits], kg=[int(x) for x in kc.k_group_size], vg=[int(x) for x in kc.v_group_size])
        P['fk'] = [-(-SINK // g) * g for g in P['kg']]; assert max(P['fk']) <= R
        P['dk'], P['dv'] = list(s.dk), list(s.dv)
        for k in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm'): P[k] = []
        for l in range(nl):
            dk, dv, kb, vb, kg, vg = s.dk[l], s.dv[l], P['kb'][l], P['vb'][l], P['kg'][l], P['vg'][l]
            P['Kq'].append(torch.zeros(B, 8, dk, T // 128 * wpk(kb), **i32))
            Ks = torch.zeros(B, 8, dk, T // kg, **bf); P['Ks'].append(Ks); P['Km'].append(torch.zeros_like(Ks))
            P['Vq'].append(torch.zeros(B, 8, T, wpv(dv, vb), **i32))
            Vs = torch.zeros(B, 8, T, -(-dv // vg), **bf); P['Vs'].append(Vs); P['Vm'].append(torch.zeros_like(Vs))
        P.update(_small(B, nl, bf)); s.P = P
        s.Pl = [{k: P[k][l] for k in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm', 'Ksk', 'Krg', 'Vsk', 'Vrg')} for l in range(nl)]
        s.km = torch.ones(nl, Bp, 8, 128, **bf); s.vm = s.km.clone()
        ar = torch.arange(128, device=dev)
        s.ki = [ar[:d].repeat(Bp, 8, 1).contiguous() for d in s.dk]; s.vi = [ar[:d].repeat(Bp, 8, 1).contiguous() for d in s.dv]
        s.kpre = torch.zeros(Bp, **i32); s.dec = {}; s.hist = {}
        torch.cuda.empty_cache()

    def kv_packed_bytes(s):
        P = s.P; q = sum(P[k][l].numel() * P[k][l].element_size() for k in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm') for l in range(s.nl))
        r = sum(P[k][l].numel() * P[k][l].element_size() for k in ('Ksk', 'Krg', 'Vsk', 'Vrg') for l in range(s.nl))
        return dict(packed_total=q, raw_total=r, per_token=q / s.B / s.Tmax, raw_per_row=r / s.B, rows=s.B, Tmax=s.Tmax)

    def _step_s(s, toks, lens, r0):
        return _step_nobk(s, toks, lens, r0)

    def _bk_save(s, r0, ln):
        """undo information for the capture warm-up (the body is NOT idempotent for rows with a ThinK mask: measured, exec_10): the padded engine clones 32 rows of
        Krg Vrg Ksk Vsk Vq Vs Vm and restores them; the body writes only the slots below, so only those slots are saved (B x 8 x width bytes per layer)."""
        Br = min(s.Bu - r0, MF); rr = torch.arange(r0, r0 + Br, device='cuda'); lr = ln[:Br]; vr = (lr - R).clamp_min(0)
        idx = dict(Krg=[lr % R], Vrg=[lr % (2 * R)], Ksk=[lr.clamp_max(R - 1)], Vsk=[lr.clamp_max(15), vr.clamp_max(15)], Vq=[vr], Vs=[vr], Vm=[vr])
        return [(l, k, rr, ix, s.Pl[l][k][rr, :, ix].clone()) for l in range(s.nl) for k, ixs in idx.items() for ix in ixs]

    def _bk_restore(s, bk):
        for l, k, rr, ix, old in reversed(bk): s.Pl[l][k][rr, :, ix] = old

    def _body(s, r0, tok, ln):
        W.ON['decode'] = True
        try:
            return s._body_dep(r0, tok, ln)
        finally:
            W.ON['decode'] = False

    def _body_dep(s, r0, tok, ln):
        """engine93sp3._body line for line, with the buffer accesses on the Br real rows and the kernel launched for Br rows."""
        P = s.P; dev = 'cuda'; Br = min(s.Bu - r0, MF); rr = torch.arange(r0, r0 + Br, device=dev); ln32 = ln.to(torch.int32)
        x = s.m.model.embed_tokens(tok[:, None]); cos, sin = s.m.model.rotary_emb(x, ln[:, None])
        vp = (ln - R).clamp_min(0); lr, vr = ln[:Br], vp[:Br]
        for l, lay in enumerate(s.layers):
            Pl = s.Pl[l]; at = lay.self_attn; h = lay.input_layernorm(x); f = P['fk'][l]; dk, dv = s.dk[l], s.dv[l]
            ki = s.ki[l][r0:r0 + MF]; vi = s.vi[l][r0:r0 + MF]; vmr = s.vm[l, r0:r0 + MF]
            q = at.q_norm(at.q_proj(h).view(MF, 1, 32, 128)).transpose(1, 2); k = at.k_norm(at.k_proj(h).view(MF, 1, 8, 128)).transpose(1, 2)
            v = at.v_proj(h).view(MF, 1, 8, 128); q, k = s.rope(q, k, cos, sin)
            Pl['Krg'][rr, :, lr % R] = k[:Br, :, 0]; Pl['Vrg'][rr, :, lr % (2 * R)] = v[:Br, 0]
            ik = lr.clamp_max(R - 1); Pl['Ksk'][rr, :, ik] = torch.where((lr < f)[:, None, None], k[:Br, :, 0], Pl['Ksk'][rr, :, ik])
            iv = lr.clamp_max(15); Pl['Vsk'][rr, :, iv] = torch.where((lr < SINK)[:, None, None], v[:Br, 0], Pl['Vsk'][rr, :, iv])
            q0 = q[:, :, 0]
            qk = gat(q0.float().view(MF, 8, 4, 128), ki) @ s.HKf[l]
            qr = torch.nn.functional.pad(qk, (0, 128 - dk)).reshape(MF, 32, 128).contiguous()
            O = attn_decode_sk3(q0[:Br].contiguous(), qr[:Br].contiguous(), ln32[:Br], P, l, s.NCH, s.ws)
            oq = O[:, :, 1, :dv].reshape(MF, 8, 4, dv) @ s.HVf[l].T
            oqf = torch.zeros(MF, 8, 4, 128, device=dev).scatter_(-1, vi[:, :, None, :].expand(MF, 8, 4, dv), oq)
            o = (O[:, :, 0] + oqf.view(MF, 32, 128)).to(torch.bfloat16)
            x = x + at.o_proj(o.reshape(MF, 1, 4096)); x = x + lay.mlp(lay.post_attention_layernorm(x))
            xr = Pl['Vrg'][rr, :, vr % (2 * R)]
            ivp = vr.clamp_max(15); Pl['Vsk'][rr, :, ivp] = torch.where(((vr < SINK) & (lr >= R))[:, None, None], xr * vmr[:Br], Pl['Vsk'][rr, :, ivp])
            code, sc, mn = s._packv(l, torch.gather(_pad(xr, MF), -1, vi))
            Pl['Vq'][rr, :, vr] = code[:Br]; Pl['Vs'][rr, :, vr] = sc[:Br]; Pl['Vm'][rr, :, vr] = mn[:Br]
        return s.m.lm_head(s.m.model.norm(x))[:, 0].float()


class DepPG(PG.Engine):
    """engine93pg with B-row raw buffers (the arena and PH-gated kernel are already B-row)."""
    def alloc(s, B, Tmax=None):
        assert B <= MF
        keep = PG.MF; PG.MF = 1                                   # engine93pg.alloc sizes the raw buffers ceil(B / MF) * MF: build them with B rows
        try: super().alloc(B, Tmax)
        finally: PG.MF = keep
        Bp = MF; dev = 'cuda'; bf = dict(device=dev, dtype=torch.bfloat16); nl = s.nl
        s.km = torch.ones(nl, Bp, 8, 128, **bf); s.vm = s.km.clone(); ar = torch.arange(128, device=dev)
        s.ki = [ar[:d].repeat(Bp, 8, 1).contiguous() for d in s.dk]; s.vi = [ar[:d].repeat(Bp, 8, 1).contiguous() for d in s.dv]
        s.kpre = torch.zeros(Bp, device=dev, dtype=torch.int32); s.ph = torch.zeros(Bp, device=dev, dtype=torch.int32); s.phh = [0] * Bp; s.n0 = [0] * Bp
        assert s.P['Krg'][0].shape[0] == B
        torch.cuda.empty_cache()

    def kv_packed_bytes(s):
        d = super().kv_packed_bytes(); d['raw_rows'] = s.P['Krg'][0].shape[0]; return d

    def _attn(s, q0, qr, ln32, l, r0):
        ws = s.ws; A_ = q0.shape[0]; D = 128; Pl = s.Pl[l]; sl = {k: Pl[k][r0:] for k in Pl}
        for phase, V in ((0, s.P), (1, s.Q)):
            kb, kg, vb, vg, dk, dv = V['kb'][l], V['kg'][l], V['vb'][l], V['vg'][l], s.dk[l], s.dv[l]
            bn = 128 if 3 in (kb, vb) and kb != 8 else PG.BN
            Kq, Ks, Vq, Vs = V['Kq'][l], V['Ks'][l], V['Vq'][l], V['Vs'][l]
            PG._attn_pg[(A_ * 8, s.NCH)](q0, qr, ln32, s.ph, phase, r0, s.Bu, Kq, Ks, V['Km'][l], Vq, Vs, V['Vm'][l],
                                         Kq.stride(0), Ks.stride(0), Vq.stride(0), Vs.stride(0),
                                         sl['Ksk'], sl['Krg'], sl['Vsk'], sl['Vrg'], ws['PM'], ws['PL'], ws['PA'], 8, V['TMAX'], s.NCH, V['fk'][l], D ** -0.5,
                                         KB=kb, KG=kg, VB=vb, VG=vg, WPK=PG.wpk(kb), WPV=PG.wpv(dv, vb), DK=dk, DV=dv, NGV=-(-dv // vg),
                                         N2V=-(-dv // 16), N1V=-(-dv // 32),
                                         CH=CH, BN=bn, G=4, D=D, RK=R, RV=2 * R, SV=PG.SINK, RES=R, num_warps=PG.NW, num_stages=PG.NS)
        PG._combine_s[(A_ * 8,)](ln32, ws['PM'], ws['PL'], ws['PA'], ws['OUT'], 8, s.NCH, CH=CH, G=4, D=D, num_warps=4)
        return ws['OUT']

    def _step_s(s, toks, lens, r0):
        _zws(s)
        def post(r, n):
            if s.phh[r] == 0 and s.S < s.L and n + 1 - s.n0[r] >= s.S: s.requant(r, n + 1)
        return _step_nobk(s, toks, lens, r0, post)

    def _body_pg(s, r0, tok, ln):
        """engine93pg._body_pg with the raw-buffer accesses on the Br real rows, the kernel on Br rows."""
        P, Q = s.P, s.Q; dev = 'cuda'; Br = min(s.Bu - r0, MF); rr = torch.arange(r0, r0 + Br, device=dev); ln32 = ln.to(torch.int32)
        rows = torch.arange(r0, r0 + MF, device=dev); real = rows < s.Bu; gi = torch.where(real, torch.arange(MF, device=dev), 0)
        arow = rows[gi]; is4 = (s.ph[r0:r0 + MF] == 0)[gi]
        x = s.m.model.embed_tokens(tok[:, None]); cos, sin = s.m.model.rotary_emb(x, ln[:, None])
        vp = (ln - R).clamp_min(0); lr, vr = ln[:Br], vp[:Br]
        vpg = vp[gi]; i4 = torch.where(is4, vpg, 0); i2 = torch.where(is4, 0, vpg)
        for l, lay in enumerate(s.layers):
            Pl = s.Pl[l]; at = lay.self_attn; h = lay.input_layernorm(x); f = P['fk'][l]; dk, dv = s.dk[l], s.dv[l]
            vi = s.vi[l][r0:r0 + MF]; vmr = s.vm[l, r0:r0 + MF]
            q = at.q_norm(at.q_proj(h).view(MF, 1, 32, 128)).transpose(1, 2); k = at.k_norm(at.k_proj(h).view(MF, 1, 8, 128)).transpose(1, 2)
            v = at.v_proj(h).view(MF, 1, 8, 128); q, k = s.rope(q, k, cos, sin)
            Pl['Krg'][rr, :, lr % R] = k[:Br, :, 0]; Pl['Vrg'][rr, :, lr % (2 * R)] = v[:Br, 0]
            ik = lr.clamp_max(R - 1); Pl['Ksk'][rr, :, ik] = torch.where((lr < f)[:, None, None], k[:Br, :, 0], Pl['Ksk'][rr, :, ik])
            iv = lr.clamp_max(15); Pl['Vsk'][rr, :, iv] = torch.where((lr < SINK)[:, None, None], v[:Br, 0], Pl['Vsk'][rr, :, iv])
            q0 = q[:, :, 0]
            qk = q0.float().view(MF, 8, 4, 128) @ s.HKf[l]
            qr = qk.reshape(MF, 32, 128).contiguous()
            O = s._attn(q0[:Br].contiguous(), qr[:Br].contiguous(), ln32[:Br], l, r0)
            oq = O[:, :, 1, :dv].reshape(MF, 8, 4, dv) @ s.HVf[l].T
            o = (O[:, :, 0] + oq.reshape(MF, 32, 128)).to(torch.bfloat16)
            x = x + at.o_proj(o.reshape(MF, 1, 4096)); x = x + lay.mlp(lay.post_attention_layernorm(x))
            xr = Pl['Vrg'][rr, :, vr % (2 * R)]
            ivp = vr.clamp_max(15); Pl['Vsk'][rr, :, ivp] = torch.where(((vr < SINK) & (lr >= R))[:, None, None], xr * vmr[:Br], Pl['Vsk'][rr, :, ivp])
            xk = torch.gather(_pad(xr, MF), -1, vi)
            for V, b, idx, act in ((P, P['vb'][l], i4, is4), (Q, s.lo, i2, ~is4)):
                code, sc, mn = s._packv(l, xk, b)
                for key, val in (('Vq', code), ('Vs', sc), ('Vm', mn)):
                    T_ = V[key][l]; old = T_[arow, :, idx]
                    T_[arow, :, idx] = torch.where(act[:, None, None], val[gi], old)
        return s.m.lm_head(s.m.model.norm(x))[:, 0].float()
