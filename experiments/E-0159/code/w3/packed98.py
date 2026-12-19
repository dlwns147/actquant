"""E-0098 exec_7: PACKED generation for the rows gen98.py only had as fake (A3, S2, S3, S4 and any static / chain KV pairing).

KV (EngineArena): every slot r of every attention layer owns one byte arena per role (K, V). The row's current stage (width w, capacity T_s) defines the layout inside the arena
  [codes int32 | mx bf16 | mn bf16]   (16-bit stage: raw rotated bf16, no scales)
so PM-KVQ's progressive widths reuse the same bytes (aliased, as the published memory rule assumes). A stage change dequantizes [0, done) to a temporary, requantizes it in the rotated basis
(gen98.quantize_row's rule, = the calibration scorer's chain) and rewrites the arena. Kernels are the engine97 ones (E-0080 CUDA at 2 / 4 / 8 bits, bit-plane Triton at 3), called per row.
Softmax length and split count are engine97.TREF, so tokens do not depend on B or Tmax.

State (StateStore): the recurrent state of each GDN layer is held between steps ONLY in the codec's packed form; one layer at a time is decoded to fp32 for its forward and re-packed after it.
  GGA / GGA+PW: per head b-bit codes + fp16 row and column factors, pivot heads fp16; PW queue: FP8 e4m3 + fp32 scale per vector. HybridQuant: b-bit codes + fp32 scale and zero per 128 values.
SealKV (A6) and PACE48 (S1) have no path here (report.md ## exec_7 infeasible).

usage: packed98.py --row A3|S2_GGA_PW|S3_GGA44|S4_HybridQuant --rows-json <f[,f]> --out <dir> --sel smoke|all [--items f] [--B 0 (= largest that fits)] [--tag t]"""
import argparse, contextlib, json, os, sys, time
import torch
import hyb93b as H
import hyb93hp as HP
import engine93hq as Q
import engine97 as E
import score98 as S8
import gen98 as G98

MF, W, G, SPLIT_T, TREF = HP.MF, HP.W, HP.G, HP.SPLIT_T, E.TREF
up = lambda x, m: (x + m - 1) // m * m


# ================================================================================================ KV
def stages_of(sp, Tcap):
    """score98 spec -> (stages [(wk, wv, T_s)], until)."""
    if sp['kind'] in ('static', 'keepma'):
        assert not sp.get('kper'), 'token protection has no packed path'
        return [(sp['bk'], sp['bv'], Tcap)], []
    assert sp['kind'] == 'chain', sp['kind']
    until = list(sp['until'])
    return [(w, w, min(Tcap, up(until[i], G)) if i < len(until) else Tcap) for i, w in enumerate(sp['ws'])], until


def part_bytes(w, T, D):
    """bytes of one kv head, one role: codes + 2 bf16 scales per 32 values (16 bit: raw)."""
    return D * T * 2 if w == 16 else D * T * w // 8 + D * (T // G) * 4


class ArenaLayer(HP.PKLayer):
    def __init__(s, eng, li, Tcap):
        s.e, s.li, s.Tcap, s.nkv, s.D = eng, li, Tcap, eng.nkv, eng.hd; s.is_initialized = True; s.lens = None; s.keys = s.values = None
        st, _ = stages_of(eng.probe[li], Tcap)
        s.nbk = s.nkv * max(part_bytes(wk, T, s.D) for wk, _, T in st); s.nbv = s.nkv * max(part_bytes(wv, T, s.D) for _, wv, T in st)
        s.ak = torch.zeros(MF, up(s.nbk, 8), dtype=torch.uint8, device=eng.dev); s.av = torch.zeros(MF, up(s.nbv, 8), dtype=torch.uint8, device=eng.dev)
        s.wk = torch.zeros(MF, s.nkv, W, s.D, dtype=torch.bfloat16, device=eng.dev); s.wv = torch.zeros_like(s.wk)

    def update(s, k, v, *a, **kw):
        if s.e.capture is not None: s.e.capture.setdefault(s.li, []).append((k[0, :, 0].clone(), v[0, :, 0].clone()))
        return super().update(k, v, *a, **kw)

    def view(s, r, role, w, T):
        """-> (codes, mx, mn) views of row r's arena in the layout of width w, capacity T. K: [nkv, D, T], V: [nkv, T, D]."""
        a = (s.ak if role == 'K' else s.av)[r]; nkv, D = s.nkv, s.D
        if w == 16: return a[:nkv * D * T * 2].view(torch.bfloat16).view(nkv, *((D, T) if role == 'K' else (T, D))), None, None
        n1 = nkv * D * T * w // 8; n2 = nkv * D * (T // G) * 2
        shc = (nkv, D, T * w // 32) if role == 'K' else (nkv, T, D * w // 32)
        shs = (nkv, D, T // G) if role == 'K' else (nkv, T, D // G)
        return a[:n1].view(torch.int32).view(shc), a[n1:n1 + n2].view(torch.bfloat16).view(shs), a[n1 + n2:n1 + 2 * n2].view(torch.bfloat16).view(shs)

    def put(s, r, role, w, T, X, o):
        """X [nkv, n, D] rotated bf16 -> positions [o, o + n) (n, o multiples of 32)."""
        c, mx, mn = s.view(r, role, w, T); e = o + X.shape[1]
        if role == 'K': X = X.transpose(1, 2)
        if w == 16:
            if role == 'K': c[:, :, o:e] = X
            else: c[:, o:e] = X
            return
        qc, qx, qn = Q.qpack(X.contiguous(), w)
        if role == 'K': c[:, :, o * w // 32:e * w // 32] = qc; mx[:, :, o // G:e // G] = qx; mn[:, :, o // G:e // G] = qn
        else: c[:, o:e] = qc; mx[:, o:e] = qx; mn[:, o:e] = qn

    def get(s, r, role, w, T, n):
        """-> dense rotated bf16 [nkv, n, D] of positions [0, n)."""
        c, mx, mn = s.view(r, role, w, T)
        x = c if w == 16 else Q.qunpack(c, mx, mn, w)
        return (x.transpose(1, 2) if role == 'K' else x)[:, :n].contiguous()

    def put_all(s, r, role, w, T, X):
        for o in range(0, X.shape[1], 4096): s.put(r, role, w, T, X[:, o:o + 4096], o)

    def clear(s, r):
        s.ak[r].zero_(); s.av[r].zero_()

    def nbytes(s):
        return sum(t.numel() * t.element_size() for t in (s.ak, s.av, s.wk, s.wv))


class ArenaSlice(Q.PKSliceQ):
    def __init__(s, eng, Tmax):
        import arms as A
        s.e = eng; s.cache = A.make_cache(eng.model); s.lens = torch.zeros(MF, dtype=torch.long); s.done = {}
        s.items = [None] * MF; s.lin_init = False; s.graph = None
        s.Tcap = up(Tmax, 1024)
        for i in eng.att: s.cache.layers[i] = ArenaLayer(eng, i, s.Tcap)
        s.done_dev = torch.zeros(MF, dtype=torch.long, device=eng.dev)
        s.rows = [None] * MF                       # per row: {layer: (stages, until, current stage)}
        s.state = eng.state_store.new_slice() if eng.state_store else None
        eng.__dict__.setdefault('_slices', []).append(s)

    def join(s, r, c1, L):
        e = s.e; t = e._target(L); ar = torch.arange(t, L); specs = e.specs_of(L); s.rows[r] = {}
        for i in e.att:
            Ly = s.cache.layers[i]; K, V = HP.rot(c1.layers[i].keys[0]), HP.rot(c1.layers[i].values[0])
            if e.capture is not None: e.capture[i] = [(c1.layers[i].keys[0][:, p].clone(), c1.layers[i].values[0][:, p].clone()) for p in range(L)]
            stages, until = stages_of(specs[i], s.Tcap); cur = S8.stage_of(L, until); wk, wv, T = stages[cur]
            s.rows[r][i] = [stages, until, cur]
            Ly.clear(r); Ly.wk[r].zero_(); Ly.wv[r].zero_()
            if t: Ly.put_all(r, 'K', wk, T, K[:, :t]); Ly.put_all(r, 'V', wv, T, V[:, :t])
            Ly.wk[r][:, ar % W] = K[:, t:L]; Ly.wv[r][:, ar % W] = V[:, t:L]
        if e.state_store: e.state_store.join(s, r, c1)
        Q._join_rec(s, r, c1)
        s.lin_init = True; s.lens[r] = L; s.done[r] = t


class EngineArena(E.EnginePKQ97):
    slice_cls = ArenaSlice

    def __init__(s, model, specs_of, state_store=None, capture=False):
        """specs_of(L) -> {attention layer: score98 static / chain spec}."""
        super().__init__(model, kvb={-1: (4, 4)}, pace_on=False, graph=False, pace=None)
        s.kvb = {i: (4, 4) for i in s.att}                      # truthy (engine._target); widths come from the specs
        s.specs_of, s.probe, s.state_store = specs_of, specs_of(1024), state_store
        s.capture = {} if capture else None

    def _pack_rows(s, sl):
        for r in range(MF):
            if sl.items[r] is None: continue
            n = int(sl.lens[r]); t = s._target(n); d0 = sl.done.get(r, 0); pos = torch.arange(d0, t, device=s.dev) % W
            for i in s.att:
                Ly = sl.cache.layers[i]; stages, until, cur = sl.rows[r][i]; new = S8.stage_of(n, until)
                if new > cur:
                    wk, wv, T = stages[cur]
                    K = Ly.get(r, 'K', wk, T, d0); V = Ly.get(r, 'V', wv, T, d0)
                    for x in range(cur + 1, new + 1):
                        w = stages[x][0]
                        if w < 16 and d0: K = S8._fqK(K, w); V = S8._fqV(V, w)
                    wk, wv, T = stages[new]; Ly.clear(r)
                    if d0: Ly.put_all(r, 'K', wk, T, K); Ly.put_all(r, 'V', wv, T, V)
                    sl.rows[r][i][2] = new
                wk, wv, T = stages[sl.rows[r][i][2]]
                if t > d0: Ly.put(r, 'K', wk, T, Ly.wk[r][:, pos], d0); Ly.put(r, 'V', wv, T, Ly.wv[r][:, pos], d0)
            sl.done[r] = max(d0, t)

    def attend(s, module, q, k, v, scaling):
        sl = s._cur_slice; i = module.layer_idx; Ly = sl.cache.layers[i]
        _, Hh, _, D = q.shape; nkv = Ly.nkv; R_ = Hh // nkv; lens = s._cur_lens; done = s._cur_done; Hm = HP.hadamard(D, q.device)
        qr = q[:, :, 0].float() @ Hm
        Tf = max(TREF, Ly.Tcap); act = [r for r in range(MF) if sl.items[r] is not None]
        sc = torch.full((MF, Hh, Tf), float('-inf'), device=q.device)
        for r in act:
            d = sl.done.get(r, 0)
            if not d: continue
            stages, _, cur = sl.rows[r][i]; wk, _, T = stages[cur]; c, mx, mn = Ly.view(r, 'K', wk, T); qf = qr[r].contiguous()
            if wk == 16: x = (qf.view(nkv, R_, D) @ c.float()).reshape(Hh, T) * scaling
            elif wk == 3: x = Q.qk3(qf, c, mx, mn, scaling, R_)
            else: x = HP.H_ext().qk_packed(qf, c, mx, mn, wk, G, float(scaling))
            sc[r, :, :d] = x[:, :d]
        ws = (qr.view(MF, nkv, R_, D) @ Ly.wk.float().transpose(-1, -2)) * scaling
        j = torch.arange(W, device=q.device)
        wvalid = ((j[None] - done[:, None]) % W) <= (lens - done)[:, None]
        ws = torch.where(wvalid[:, None, None], ws, float('-inf')).reshape(MF * Hh, W)
        P = torch.softmax(torch.cat([sc.view(MF * Hh, Tf), ws], -1), -1)
        o = torch.zeros(MF, Hh, D, device=q.device)
        for r in act:
            d = sl.done.get(r, 0)
            if not d: continue
            stages, _, cur = sl.rows[r][i]; _, wv, T = stages[cur]; c, mx, mn = Ly.view(r, 'V', wv, T); Pr = P[r * Hh:(r + 1) * Hh]
            if wv == 16:
                o[r] = (Pr[:, :T].reshape(nkv, R_, T) @ c.float()).reshape(Hh, D); continue
            part = Q.pv3(Pr, c, mx, mn, R_, T // SPLIT_T) if wv == 3 else HP.H_ext().pv_packed(Pr, c, mx, mn, wv, G, up(T, SPLIT_T) // SPLIT_T)
            o[r] = torch.cat([part, part.new_zeros((Tf // SPLIT_T - part.shape[0],) + tuple(part.shape[1:]))], 0).sum(0)
        o = o.view(MF, nkv, R_, D) + P[:, Tf:].reshape(MF, nkv, R_, W) @ Ly.wv.float()
        return (o.reshape(MF, Hh, D) @ Hm.t()).to(q.dtype).unsqueeze(1)

    @torch.no_grad()
    def prefill(s, ids):
        if s.state_store: s.state_store.begin_prefill()
        out = super().prefill(ids)
        if s.state_store: s.state_store.end_prefill()
        return out

    @torch.no_grad()
    def step(s, sl, toks):
        if s.state_store: s.state_store.begin_step(sl)
        try: return super().step(sl, toks)
        finally:
            if s.state_store: s.state_store.cur = None


# ================================================================================================ state
def pack_codes(v, b):
    if b == 3:   # E-0159: 8 codes -> 3 bytes (little-endian bit stream, code c at bit 3c)
        g = v.to(torch.int32).reshape(*v.shape[:-1], -1, 8)
        w = g[..., 0]
        for i in range(1, 8): w = w | (g[..., i] << (3 * i))
        return torch.stack([(w >> (8 * i)) & 255 for i in range(3)], -1).to(torch.uint8).reshape(*v.shape[:-1], -1).clone()
    """int codes [..., 128] in [0, 2^b), b even <= 8 -> uint8 [..., 16 b] (4 codes -> b / 2 bytes)."""
    g = v.to(torch.int32).reshape(*v.shape[:-1], -1, 4)
    w = g[..., 0] | (g[..., 1] << b) | (g[..., 2] << 2 * b) | (g[..., 3] << 3 * b)
    return w.contiguous().unsqueeze(-1).view(torch.uint8)[..., :b // 2].reshape(*v.shape[:-1], -1).clone()


def unpack_codes(p, b):
    if b == 3:
        g = p.reshape(*p.shape[:-1], -1, 3).to(torch.int32)
        w = g[..., 0] | (g[..., 1] << 8) | (g[..., 2] << 16)
        return torch.stack([(w >> (3 * i)) & 7 for i in range(8)], -1).reshape(*p.shape[:-1], -1)
    g = p.reshape(*p.shape[:-1], -1, b // 2).to(torch.int32)
    w = g[..., 0]
    for i in range(1, b // 2): w = w | (g[..., i] << 8 * i)
    return torch.stack([(w >> (b * i)) & ((1 << b) - 1) for i in range(4)], -1).reshape(*p.shape[:-1], -1)


def fp8_pack(x):
    s = x.abs().amax(-1, keepdim=True) / torch.full_like(x[..., :1], 448.)
    safe = torch.where(s > 0, s, torch.ones_like(s))
    return (x / safe).clamp(-448., 448.).to(torch.float8_e4m3fn).view(torch.uint8).clone(), s


def fp8_unpack(c, s):
    return c.view(torch.float8_e4m3fn).float() * s


class StateStore:
    """kind: 'S2_GGA_PW' | 'S3_GGA44' | 'HQ'. check=True: count values where decode != the codec's fake value."""

    def __init__(s, eng_ref, model, kind, method=None, hq_bits=None, check=False):
        s.model, s.kind, s.method, s.bits, s.check = model, kind, method, hq_bits, check
        s.cur = None; s.pre = None; s.last = None; s.li_of = {}; s.mism = {'state': 0, 'queue': 0, 'values': 0}; s.slices = []
        s.gdn = [m for m in model.modules() if type(m).__name__.endswith('GatedDeltaNet')]
        s.handles = []
        for j, m in enumerate(s.gdn):
            s.handles.append(m.register_forward_pre_hook(lambda mod, a, j=j: s._before(j)))
            s.handles.append(m.register_forward_hook(lambda mod, a, o, j=j: s._after(j)))
        if kind != 'HQ': s._wrap_gga()

    # ---- GGA: keep the codes of every quantize call
    def _wrap_gga(s):
        import statecodecs as C
        base = s.method.base if type(s.method).__name__ == 'PureWrite' else s.method
        s.pw = s.method if base is not s.method else None
        s.base = base; fit, quant = C.fit_codes, base.quantize; box = {}

        def fit_rec(*a, **kw):
            out = fit(*a, **kw); box['v'] = out; return out

        def quant_rec(S, layer):
            out = quant(S, layer); _, z, r_full, c, _ = box.pop('v'); s.last = (layer, z, r_full, c, base._pd[(layer, S.device)][0])
            return out
        C.fit_codes = fit_rec; base.quantize = quant_rec

    def encode(s, x):
        """fake-quantized state x [B, H, dk, dv] fp32 -> packed dict of tensors with batch in dim 0."""
        if s.kind == 'HQ':
            b = s.bits; qmax = 2 ** b - 1; mn, mx = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
            sc = ((mx - mn) / qmax).clamp_min(1e-8); zero = torch.round(-mn / sc)
            q = (torch.round(x / sc) + zero).clamp_(0, qmax)
            return dict(c=pack_codes(q, b), s=sc, z=zero)
        _, z, r_full, c, bits = s.last; d = dict()
        for b in sorted(set(bits.tolist())):
            h = (bits == b).nonzero()[:, 0]
            if b == 16: d['p16'] = x[:, h].half(); continue
            off = (z[:, h] + 3) / 2 if b == 2 else z[:, h] + (2 ** (b - 1) - 1)
            d[f'c{b}'] = pack_codes(off, b)
            d[f'r{b}'] = r_full[:, h][..., ::(s.base.group if b == 2 else r_full.shape[-1])].half()
            d[f'k{b}'] = c[:, h].half()
        d['bits'] = bits
        return d

    def decode(s, d):
        if s.kind == 'HQ':
            return (unpack_codes(d['c'], s.bits).float() - d['z']) * d['s']
        bits = d['bits']; out = None
        for b in sorted(set(bits.tolist())):
            h = (bits == b).nonzero()[:, 0]
            if b == 16: x = d['p16'].float()
            else:
                v = unpack_codes(d[f'c{b}'], b).float()
                z = v * 2 - 3 if b == 2 else v - (2 ** (b - 1) - 1)
                r = d[f'r{b}'].float(); r = r.repeat_interleave(z.shape[-1] // r.shape[-1], -1)
                x = r * d[f'k{b}'].float() * z
            if out is None: out = x.new_zeros(x.shape[0], len(bits), *x.shape[2:])
            out[:, h] = x
        return out

    def _cmp(s, got, fake, what):
        if s.check:
            s.mism[what] += int((got != fake).sum()); s.mism['values'] += fake.numel()

    # ---- slices
    def new_slice(s):
        sl = dict(S={}, Q={}, n=0); s.slices.append(sl); return sl

    def begin_prefill(s):
        s.cur = None; s.pre = {}
        if s.kind != 'HQ' and s.pw is not None: s.pw.layers = {}

    def end_prefill(s):
        pass

    def _before(s, j):
        sl = s.cur
        if sl is None: return
        i = s.eng_rec[j]; rs = sl.cache.layers[i].recurrent_states; st = sl.state
        key = next(iter(rs)); x = s.decode(st['S'][j])
        if s.kind != 'HQ' and s.pw is not None:
            O = x; Qd = [(fp8_unpack(*p), fp8_unpack(*v)) for p, v in st['Q'].get(j, [])]
            s.pw.layers = {s.li_of[j]: dict(O=O, Q=Qd, R=[])}
            x = s.pw._logical(s.pw.layers[s.li_of[j]])
        rs[key] = x

    def _after(s, j):
        sl = s.cur
        if sl is None:                                    # batch-1 prefill: pack row of the new item
            if s.pre is None: return
            s.pre[j] = None
            if s.kind != 'HQ': s.li_of[j] = s.last[0]
            return
        i = s.eng_rec[j]; rs = sl.cache.layers[i].recurrent_states; st = sl.state; key = next(iter(rs))
        if s.kind == 'HQ':
            fake = G98.S98._hq_store(rs[key], None, [(s.bits, False)] * MF); d = s.encode(rs[key]); s._cmp(s.decode(d), fake, 'state')
        elif s.pw is None:
            d = s.encode(rs[key]); s._cmp(s.decode(d), rs[key], 'state')
        else:
            lay = s.pw.layers[s.li_of[j]]; d = s.encode(lay['O']); s._cmp(s.decode(d), lay['O'], 'state')
            qq = []
            for p, v in lay['Q']:
                pp, vv = fp8_pack(p), fp8_pack(v); s._cmp(fp8_unpack(*pp), p, 'queue'); s._cmp(fp8_unpack(*vv), v, 'queue'); qq.append((pp, vv))
            st['Q'][j] = qq; s.pw.layers = {}
        st['S'][j] = d; rs[key] = None

    def join(s, sl, r, c1):
        """row r of slice sl gets the packed form of the batch-1 prefill state; the fp32 state is removed from c1 (so the slice never holds it)."""
        st = sl.state
        for j, i in enumerate(s.eng_rec):
            rs = c1.layers[i].recurrent_states; key = next(iter(rs)); x = rs[key]
            if s.kind == 'HQ':
                x = G98.S98._hq_store(x.clone(), None, [(s.bits, False)])
                d = s.encode(c1.layers[i].recurrent_states[key]); s._cmp(s.decode(d), x, 'state')
            else:
                if s.pw is not None: x = s.prefill_pw[s.li_of[j]]['O']
                s.last = s.pre_codes[s.li_of[j]]; d = s.encode(x); s._cmp(s.decode(d), x, 'state')
            if j not in st['S']:
                st['S'][j] = {n: (t if n == 'bits' else t.new_zeros((MF,) + t.shape[1:])) for n, t in d.items()}
            for n, t in d.items():
                if n != 'bits': st['S'][j][n][r] = t[0]
            for pp, vv in st['Q'].get(j, []):
                for c, sc in (pp, vv): c[r] = 0; sc[r] = 0
            rs[key] = None

    def begin_step(s, sl):
        if s.kind != 'HQ':                                # per-slot positions of the codec schedule (as gen98)
            pos, nl = s.model._statequant_positions
            for li in range(nl): pos[li] = sl.lens.clone()
        s.cur = sl

    def nbytes(s):
        """packed state bytes of one slice (MF rows), conv state excluded."""
        sl = s.slices[0]
        n = sum(t.numel() * t.element_size() for d in sl['state']['S'].values() for k, t in d.items() if k != 'bits') if 'state' in sl else 0
        return n


def attach_state(eng, st):
    """wire a StateStore to the engine (rec layer list, prefill bookkeeping)."""
    st.eng_rec = eng.rec
    if st.kind == 'HQ': return
    rec_last = st.base.quantize

    def quant_keep(S, layer):
        out = rec_last(S, layer)
        if st.cur is None: st.pre_codes[layer] = st.last
        return out
    st.base.quantize = quant_keep; st.pre_codes = {}
    if st.pw is not None:
        def end(): st.prefill_pw = st.pw.layers; st.pw.layers = {}
        st.end_prefill = end


def slice_state_bytes(sl):
    st = sl.state
    n = sum(t.numel() * t.element_size() for d in st['S'].values() for k, t in d.items() if k != 'bits')
    n += sum(t.numel() * t.element_size() for qq in st['Q'].values() for p, v in qq for t in (*p, *v))
    return n


# ================================================================================================ build / run
def build(model, tok, att, label, kv_pick, state, capture=False, check=False, pack_state=True):
    """label / kv_pick / state as gen98.resolve. -> (engine, context manager)."""
    assert label != 'A6', 'SealKV has no packed path'
    specs_of = lambda L: G98.kv_specs(label, kv_pick, att, L)
    method = st = None; ctx = contextlib.nullcontext
    if isinstance(state, (tuple, list)):
        bits, ef = state; assert not ef, 'HybridQuant error feedback (fp32 residual) has no packed layout'
        if bits < 16: st = StateStore(None, model, 'HQ', hq_bits=bits, check=check)
    elif state is not None:
        assert state in ('S2_GGA_PW', 'S3_GGA44'), f'{state}: no packed state path'
        method = G98.S98.make_method(state, model, tok); st = StateStore(None, model, state, method=method, check=check)
        import statequant as sq
        ctx = lambda: sq.apply(model, method)
    eng = EngineArena(model, specs_of, state_store=st, capture=capture)
    if st: attach_state(eng, st)
    return eng, ctx


def seq_bytes(eng, Tcap):
    """allocated bytes per sequence: KV arenas + rings (all attention layers), and the arena formula."""
    kv = 0
    for i in eng.att:
        st, _ = stages_of(eng.probe[i], Tcap)
        kv += eng.nkv * (max(part_bytes(wk, T, eng.hd) for wk, _, T in st) + max(part_bytes(wv, T, eng.hd) for _, wv, T in st)) + 2 * eng.nkv * W * eng.hd * 2
    return kv


def main():
    p = argparse.ArgumentParser(); p.add_argument('--row', required=True); p.add_argument('--rows-json', required=True); p.add_argument('--out', required=True)
    p.add_argument('--sel', required=True, choices=['smoke', 'all']); p.add_argument('--items', default=''); p.add_argument('--tag', default=''); p.add_argument('--name', default='')
    p.add_argument('--B', type=int, default=0); p.add_argument('--cap', type=int, default=32768); p.add_argument('--nitems', type=int, default=0); a = p.parse_args()
    assert a.sel == 'smoke' or a.cap == 32768
    import lib97, mathscore as M
    from sampler import SEED_BASE, reference_warpers, inverse_cdf
    its = json.load(open(a.items or f'{lib97.E90}/results/items/items.json'))
    if a.sel == 'smoke': its = its[:(a.nitems or 2)]
    elif a.nitems: its = its[:a.nitems]
    label, kv_pick, state, entry = G98.resolve(a.row, a.rows_json); name = a.name or a.row
    os.makedirs(a.out, exist_ok=True); fn = f'{a.out}/{name}{a.tag}.jsonl'; t00 = time.time()
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    eng, ctx = build(model, tok, att, label, kv_pick, state)
    impl = model.config.get_text_config()._attn_implementation
    warp = reference_warpers()

    def choose(lg, it, n):
        s = lg.float().reshape(1, -1); lp = torch.log_softmax(s, -1); tv = torch.topk(s, 2, -1).values
        it['ent'].append(float(-(lp.exp() * lp).sum())); it['marg'].append(float(tv[0, 0] - tv[0, 1]))
        pr = torch.softmax(warp(None, s), -1); u = torch.rand(1, generator=it['gen'], dtype=torch.float64)
        j = int(inverse_cdf(pr, u)[0]); it['lp'].append(float(torch.log(pr[0, j].clamp_min(1e-30)))); return j
    done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
    todo = [x for x in its if x['id'] not in done]
    if not todo: return
    items = [dict(ids=tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids,
                  cap=a.cap, key=x['idx'], x=x, stops=(M.IM_END,), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))) for x in todo]
    Tmax = max(((max(len(i['ids']) for i in items) + a.cap + 16 + 511) // 512) * 512, 34304)
    B = a.B
    if not B:                                     # D-070: largest multiple of 32 that fits (KV arenas + fp32-equivalent state + 10 GiB headroom)
        free = torch.cuda.mem_get_info()[0]; per = seq_bytes(eng, up(Tmax, 1024)) + 0.05 * 2 ** 30
        B = max(32, int((free - 10 * 2 ** 30) / per) // MF * MF)
    B = min(B, len(items))

    def on_done(it):
        x, g = it['x'], it['_gen']; stop = bool(g) and g[-1] == M.IM_END
        with open(fn, 'a') as f:
            f.write(json.dumps(dict(model='hybrid', engine='p98-packed-' + a.row, arm=name, path='packed', bench='math', id=x['id'], idx=x['idx'], gold=x['gold'], level=x['level'], subject=x['subject'], cap=a.cap,
                    n_tokens=len(g), gen_ids=g, hit_cap=not stop, prompt_len=len(it['ids']), margins=[round(v, 2) for v in it['marg']], lps=[round(v, 3) for v in it['lp']],
                    ents=[round(v, 3) for v in it['ent']], text=tok.decode(g, skip_special_tokens=False), B=B)) + '\n')
    tg = time.time(); torch.cuda.reset_peak_memory_stats()
    print(f'[p98-{name}] kv {label} state {state} wcheck {wck} attn {impl} B {B} Tmax {Tmax} ready {tg - t00:.0f}s', flush=True)
    with torch.no_grad(), rt.context(), ctx(): res = eng.run(items, B, Tmax, choose, on_done=on_done, log=lambda m: print(m, f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB', flush=True))
    ntok = sum(len(i['_gen']) for i in items); sec = time.time() - tg
    rec = dict(arm=name, kv=label, state=str(state), attn=impl, cap=a.cap, n=len(todo), B=B, Tmax=Tmax, calls=res['calls'], sec=sec, tok_per_s=ntok / sec,
               peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, kv_bytes_per_seq=seq_bytes(eng, up(Tmax, 1024)), modeled_bytes_gib=entry.get('bytes_gib'), pick=entry.get('pick'), wcheck=wck)
    open(f'{a.out}/timing_{name}{a.tag}.jsonl', 'a').write(json.dumps(rec) + '\n')
    print(f'[p98-{name}] finished {sec:.0f}s {ntok / sec:.0f} tok/s peak {rec["peak_gib"]:.1f} GiB', flush=True)


if __name__ == '__main__': main()
