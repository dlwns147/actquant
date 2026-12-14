"""E-0126 p3: KV widths per unit (attention layer x KV head x K/V, widths {2,3,4,8,16}, KIVI g128) in the packed arena (engine98t path).
Import AFTER engine98y / engine98t (it wraps EI.attend_arena_i, packed98.ArenaLayer / stages_of / seq_bytes, engine98f.SliceF.set_meta).

Layout. A per-head layer (spec kind 'static' with bk / bv = lists of nkv widths) stores, per row and role, the heads one after the other:
  head h block = [codes (D*T*w_h/8 bytes) | mx (D*T/G bf16) | mn (D*T/G bf16)]  = packed98's one-role layout with NKV = 1,
  offset_h = sum_{h' < h} P.part_bytes(w_h', T, D).  Uniform layers keep packed98's layout unchanged (all heads' codes, then all mx, then mn).
META row = (-1, -1, T) for a per-head layer; the layer's table HT [nkv, 4] int32 = (wk_h, wv_h, K offset_h / 4, V offset_h / 4) is a
constant of the layer (static widths, same for every row; T = the slice's Tcap).
Attention: _attn_split_h = engine98t._attn_split_t where program (row, h) reads wk / wv / offsets from HT and calls the same _ktv / _vtv
with the row base moved to the head block and NKV = 1 -> the same codes, scales and arithmetic as a uniform arena of width w_h.
Requantisation: static per-head layers have one stage (no stage change). 'chain' (progressive) specs with per-head widths: not supported (assert).
Labels: G98.kv_specs('KH:<json>') -> per attention layer a: static, bk = [W[a][h][0]], bv = [W[a][h][1]] (E-0121 / E-0124 kv_*.json, W [8][4][2]).
Env E126_KVH_FORCE=1: uniform labels (U2 / U3 / U4) also use the per-head layout (oracle: must give the same logits as the uniform layout)."""
import os, json
import torch
import triton
import triton.language as tl
import packed98 as P
import engine98f as EF
import engine98i as EI
import engine98j as EJ
import engine98t as ET
import gen98 as G98
import score98 as S8
Q = P.Q                                   # engine93hq (qpack / qunpack), as packed98

FORCE = os.environ.get('E126_KVH_FORCE', '0') == '1'
STATS = dict(ph_layers=0, ph_calls=0)
_stages_prev = P.stages_of


def _ph(sp):
    return sp['kind'] == 'static' and isinstance(sp.get('bk'), (list, tuple))


def stages_of(sp, Tcap):
    if _ph(sp):
        assert not sp.get('kper'), 'token protection has no packed path'
        return [(tuple(int(x) for x in sp['bk']), tuple(int(x) for x in sp['bv']), Tcap)], []
    if sp['kind'] == 'chain': assert not isinstance(sp['ws'][0], (list, tuple)), 'per-head chain: not supported'
    return _stages_prev(sp, Tcap)


P.stages_of = stages_of


def head_offsets(ws, T, D):
    o = [0]
    for w in ws: o.append(o[-1] + P.part_bytes(w, T, D))
    return o


class ArenaLayerH(P.ArenaLayer):
    def __init__(s, eng, li, Tcap):
        st, _ = stages_of(eng.probe[li], Tcap)
        if not isinstance(st[0][0], tuple):
            super().__init__(eng, li, Tcap); s.ph = None; return
        s.e, s.li, s.Tcap, s.nkv, s.D = eng, li, Tcap, eng.nkv, eng.hd; s.is_initialized = True; s.lens = None; s.keys = s.values = None
        (wk, wv, T), = st; assert len(wk) == s.nkv and len(wv) == s.nkv and T == Tcap
        s.ok_, s.ov_ = head_offsets(wk, T, s.D), head_offsets(wv, T, s.D); s.nbk, s.nbv = s.ok_[-1], s.ov_[-1]
        assert all(x % 8 == 0 for x in s.ok_ + s.ov_)
        dev = eng.dev
        s.ak = torch.zeros(P.MF, P.up(s.nbk, 8), dtype=torch.uint8, device=dev); s.av = torch.zeros(P.MF, P.up(s.nbv, 8), dtype=torch.uint8, device=dev)
        s.wk = torch.zeros(P.MF, s.nkv, P.W, s.D, dtype=torch.bfloat16, device=dev); s.wv = torch.zeros_like(s.wk)
        s.ph = (wk, wv, T)
        s.HT = torch.tensor([[wk[h], wv[h], s.ok_[h] // 4, s.ov_[h] // 4] for h in range(s.nkv)], dtype=torch.int32, device=dev)
        STATS['ph_layers'] += 1

    def view_h(s, r, role, h, w, T):
        """head h of row r: packed98.view layout with nkv = 1 -> (codes, mx, mn) [1, D, T*w/32] (K) / [1, T, D*w/32] (V)."""
        o = (s.ok_ if role == 'K' else s.ov_)[h]; a = (s.ak if role == 'K' else s.av)[r][o:o + P.part_bytes(w, T, s.D)]; D = s.D
        if w == 16: return a.view(torch.bfloat16).view(1, *((D, T) if role == 'K' else (T, D))), None, None
        n1 = D * T * w // 8; n2 = D * (T // P.G) * 2
        shc = (1, D, T * w // 32) if role == 'K' else (1, T, D * w // 32)
        shs = (1, D, T // P.G) if role == 'K' else (1, T, D // P.G)
        return a[:n1].view(torch.int32).view(shc), a[n1:n1 + n2].view(torch.bfloat16).view(shs), a[n1 + n2:n1 + 2 * n2].view(torch.bfloat16).view(shs)

    def put(s, r, role, w, T, X, o):
        if not isinstance(w, tuple): return super().put(r, role, w, T, X, o)
        e = o + X.shape[1]
        for h, wh in enumerate(w):
            c, mx, mn = s.view_h(r, role, h, wh, T); x = X[h:h + 1]
            if role == 'K': x = x.transpose(1, 2)
            if wh == 16:
                if role == 'K': c[:, :, o:e] = x
                else: c[:, o:e] = x
                continue
            qc, qx, qn = Q.qpack(x.contiguous(), wh)
            if role == 'K': c[:, :, o * wh // 32:e * wh // 32] = qc; mx[:, :, o // P.G:e // P.G] = qx; mn[:, :, o // P.G:e // P.G] = qn
            else: c[:, o:e] = qc; mx[:, o:e] = qx; mn[:, o:e] = qn

    def get(s, r, role, w, T, n):
        if not isinstance(w, tuple): return super().get(r, role, w, T, n)
        out = []
        for h, wh in enumerate(w):
            c, mx, mn = s.view_h(r, role, h, wh, T)
            x = c if wh == 16 else Q.qunpack(c, mx, mn, wh)
            out.append((x.transpose(1, 2) if role == 'K' else x)[:, :n])
        return torch.cat(out, 0).contiguous()


P.ArenaLayer = ArenaLayerH


def set_meta(s, r):
    for a, i in enumerate(s.e.att):
        if s.rows[r] is None or s.items[r] is None: s.meta_h[a, r] = torch.tensor([16, 16, 32], dtype=torch.int32); continue
        stages, _, cur = s.rows[r][i]; wk, wv, T = stages[cur]
        if isinstance(wk, tuple): wk = wv = -1
        s.meta_h[a, r, 0] = wk; s.meta_h[a, r, 1] = wv; s.meta_h[a, r, 2] = T


EF.SliceF.set_meta = set_meta


def seq_bytes(eng, Tcap):
    kv = 0
    for i in eng.att:
        st, _ = stages_of(eng.probe[i], Tcap)
        if isinstance(st[0][0], tuple): kv += sum(P.part_bytes(w, st[0][2], eng.hd) for w in st[0][0] + st[0][1])
        else: kv += eng.nkv * (max(P.part_bytes(wk, T, eng.hd) for wk, _, T in st) + max(P.part_bytes(wv, T, eng.hd) for _, wv, T in st))
        kv += 2 * eng.nkv * P.W * eng.hd * 2
    return kv


P.seq_bytes = seq_bytes
_specs_prev = G98.kv_specs


def kv_specs(label, pick, att, L):
    if label.startswith('KH:'):
        W = json.load(open(label[3:]))['W']; assert len(W) == len(att), (len(W), len(att))
        return {i: dict(kind='static', bk=[int(x[0]) for x in W[a]], bv=[int(x[1]) for x in W[a]]) for a, i in enumerate(att)}
    if FORCE and label.startswith('U'):
        w = int(label[1]); nkv = 4
        return {i: dict(kind='static', bk=[w] * nkv, bv=[w] * nkv) for i in att}
    return _specs_prev(label, pick, att, L)


G98.kv_specs = kv_specs


@triton.jit
def _attn_split_h(Qp, AK32, AKbf, AV32, AVbf, META, HT, DONE, MO, LO, OO, rowk, rowv, scale, i2, i3, i4, i8, NST,
                  NKV: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, BT: tl.constexpr, SPL: tl.constexpr, GQ: tl.constexpr,
                  PREC: tl.constexpr, VEC: tl.constexpr):
    """engine98t._attn_split_t for a per-head layer: widths and head-block offsets from HT, head block layout = NKV 1."""
    pid = tl.program_id(0); sp = tl.program_id(1)
    r = pid // NKV; h = pid % NKV
    done = tl.load(DONE + r).to(tl.int32)
    if sp * SPL < done:
        T = tl.load(META + r * 3 + 2)
        wk = tl.load(HT + h * 4); wv = tl.load(HT + h * 4 + 1); okw = tl.load(HT + h * 4 + 2).to(tl.int64); ovw = tl.load(HT + h * 4 + 3).to(tl.int64)
        t_end = tl.minimum(done, sp * SPL + SPL)
        rr = tl.arange(0, RP); d = tl.arange(0, D)
        q = tl.load(Qp + (pid * R + rr)[:, None] * D + d[None, :], mask=rr[:, None] < R, other=0.0)
        m = tl.full([RP], float('-inf'), tl.float32); l = tl.zeros([RP], tl.float32); acc = tl.zeros([RP, D], tl.float32)
        r64 = r.to(tl.int64)
        rk32 = r64 * rowk + okw; rkbf = (r64 * rowk + okw) * 2; rv32 = r64 * rowv + ovw; rvbf = (r64 * rowv + ovw) * 2
        for t0 in range(sp * SPL, t_end, BT):
            t = t0 + tl.arange(0, BT)
            if VEC:
                k = ET._ktv(AK32, AKbf, rk32, rkbf, 0, T, wk, t0, t, d, 1, D, GQ, BT, i2, i3, i4, i8)
            else:
                k = ET._ktt(AK32, AKbf, rk32, rkbf, 0, T, wk, t0, t, d, 1, D, GQ, i2, i3, i4, i8)
            s = tl.dot(q, k, input_precision=PREC) * scale
            mnew = tl.maximum(m, tl.max(s, 1))
            p = tl.exp(s - mnew[:, None]); alpha = tl.exp(m - mnew)
            if VEC:
                v = ET._vtv(AV32, AVbf, rv32, rvbf, 0, T, wv, t, d, 1, D, GQ, BT, i2, i3, i4, i8)
            else:
                v = EJ._vtg(AV32, AVbf, rv32, rvbf, 0, T, wv, t, d, 1, D, GQ, i2, i3, i4, i8)
            l = l * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p, v, input_precision=PREC); m = mnew
        o = (pid.to(tl.int64) * NST + sp) * RP + rr
        tl.store(MO + o, m); tl.store(LO + o, l); tl.store(OO + o[:, None] * D + d[None, :], acc)


_attend_prev = EI.attend_arena_i


def attend_arena_h(qr, Ly, meta, done, lens, scaling, nsp):
    if getattr(Ly, 'ph', None) is None: return _attend_prev(qr, Ly, meta, done, lens, scaling, nsp)
    STATS['ph_calls'] += 1
    MF_, Hh, D = qr.shape; nkv = Ly.nkv; R = Hh // nkv; RP = 16; WR = Ly.wk.shape[2]; G = EJ.KVG; PART = EJ.RING_PART
    assert WR == 2 * G and WR % PART == 0 and G % 32 == 0
    qf = qr.contiguous(); nrp = WR // PART; nst = nsp + nrp
    MO = torch.empty(MF_ * nkv * nst * RP, device=qr.device, dtype=torch.float32); LO = torch.empty_like(MO)
    OO = torch.empty(MF_ * nkv * nst * RP, D, device=qr.device, dtype=torch.float32)
    ak, av = Ly.ak, Ly.av
    _attn_split_h[(MF_ * nkv, nsp)](qf, ak.view(torch.int32), ak.view(torch.bfloat16), av.view(torch.int32), av.view(torch.bfloat16), meta, Ly.HT, done,
                                    MO, LO, OO, ak.shape[1] // 4, av.shape[1] // 4, float(scaling), EF._INV[2], EF._INV[3], EF._INV[4], EF._INV[8], nst,
                                    NKV=nkv, D=D, R=R, RP=RP, BT=ET.BT, SPL=EF.SPLIT, GQ=G, PREC=ET.PREC, VEC=ET.VEC, num_warps=ET.NW, enable_fp_fusion=False)
    ET._attn_ring_t[(MF_ * nkv, nrp)](qf, Ly.wk, Ly.wv, done, lens, MO, LO, OO, float(scaling), nsp, nst,
                                      NKV=nkv, D=D, R=R, RP=RP, BT=32, WR=WR, PART=PART, PREC=ET.PREC, num_warps=4, num_stages=1, enable_fp_fusion=False)
    out = torch.empty(MF_, Hh, D, device=qr.device, dtype=torch.float32)
    EJ._attn_merge_j[(MF_ * nkv,)](MO, LO, OO, done, out, nsp, nst, NRP=nrp, NKV=nkv, D=D, R=R, RP=RP, SPL=EF.SPLIT, num_warps=4, enable_fp_fusion=False)
    return out


EI.attend_arena_i = attend_arena_h
