"""E-0093 step 8: engine93hp = hyb93b's batch-invariant hybrid decode + E-0080's packed storage / kernels + D-058 Hadamard KV.

Two engines on the same driver (hyb93b.Engine.run, fixed MF = 32 slot rows, batch-1 prefill, per-row GDN state / PACE counter):
 * EngineR  (fake, reference): hyb93b with the D-058 rotation. K, V are stored ROTATED (x @ H, H = normalised Sylvester
   Hadamard of head_dim, fp32 product -> BF16) in BF16 slot buffers; KIVI (e61 fq_masked / fq_asym, G = 32, last 32 tokens
   BF16) runs on the rotated values; decode attention = engine93's own-length Triton kernel on (q @ H) (BF16), output @ H^T.
 * EnginePK (packed): the same rotated BF16 K / V go to packed storage per slot row, at fixed capacity Tcap:
     kc [MF*nkv, D, Tcap*b/32] int32 + kx / km [MF*nkv, D, Tcap/32] BF16 (max / min per 32-token channel group),
     vc [MF*nkv, Tcap, D*b/32] int32 + vx / vm [MF*nkv, Tcap, D/32] BF16 (per 32-channel token group),
     a BF16 ring of W = 64 slots (position p at slot p % 64) for the not-yet-quantised window [done, n].
   E-0080's quant_pack / unpack (storage bit-identical to fq_asym; checked in the smoke). Decode attention per layer: E-0080's
   qk_packed over the whole capacity (masked t >= done to -inf) + fp32 q.ring scores, one fp32 softmax over Tcap + 64, E-0080's
   pv_packed with a FIXED split count (Tcap / 1024) summed in a fixed order + P.ring_v; output @ H^T. Every shape is fixed by
   (MF, Tcap), so a row's result cannot depend on B or on the other rows, and the decode step is static (CUDA-graph capturable).
   Per-layer bits: kvb = {layer: bits}. W4: E-0080's PackedLinear (load_w4 packed=True) - the caller's choice.
   No CUDA (CPU tests): the two kernels are replaced by unpack + fp32 matmul (same fixed shapes).
 The V rotation is applied explicitly (v @ H at write, o @ H^T after attention) instead of being folded into W_v / W_o: Qwen3.5's
 full-attention output gate is elementwise over head_dim and sits between attention and o_proj, so W_o folding is not exact here.
 State: the PACE48 fake path of hyb93b (statequant, per-row counter), state kept fp32 - packed PACE state is NOT in this engine."""
import copy, math, os
import torch
import hyb93b as H

MF, W, G = H.MF, 64, 32
SPLIT_T = int(os.environ.get('E93HP_SPLIT_T', 1024))
_P80 = None


def p80():
    """E-0080 quant_pack / unpack / ext without importing packed80 (it re-binds the global sdpa attention at import)."""
    global _P80
    if _P80 is None:
        src = open('/SSD/actquant_rloop/work/rloop/experiments/E-0080/code/packed80.py').read()
        a, b = src.index('def ext():'), src.index('class PackedLinear')
        c, d = src.index('def _sh('), src.index('class Page:')
        ns = dict(torch=torch, os=os, G=G, _EXT=None, __name__='p80', __file__='/SSD/actquant_rloop/work/rloop/experiments/E-0080/code/packed80.py')
        exec(compile(src[a:b] + src[c:d], 'packed80.py[pack]', 'exec'), ns)
        _P80 = ns
    return _P80


def load_w4_packed(model, path):
    """E-0080 PackedLinear for every quantised linear (codes / scales / zeros / AWQ column scale)."""
    src = open('/SSD/actquant_rloop/work/rloop/experiments/E-0080/code/packed80.py').read()
    a, b = src.index('class PackedLinear'), src.index('def _sh(')
    ns = dict(torch=torch, F=torch.nn.functional, __name__='p80w')
    exec(compile(src[a:b], 'packed80.py[w4]', 'exec'), ns)
    return ns['load_w4'](model, path, packed=True)


_HM = {}


def hadamard(n, dev):
    k = (n, str(dev))
    if k not in _HM:
        h = torch.ones(1, 1)
        while h.shape[0] < n: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HM[k] = (h / math.sqrt(n)).to(dev)
    return _HM[k]


def rot(x):
    """x [..., D] BF16 -> x @ H (fp32 product, BF16 out)."""
    return (x.float() @ hadamard(x.shape[-1], x.device)).to(x.dtype)


# ------------------------------------------------------------------------------------------------ fake rotated reference
class RSlotLayer(H.SlotLayer):
    def update(s, k, v, *a, **kw):
        return super().update(rot(k), rot(v))


class RSlice(H.Slice):
    def __init__(s, eng, Tmax):
        super().__init__(eng, Tmax)
        for i in eng.att: s.cache.layers[i] = RSlotLayer(s.cache.layers[i].keys, s.cache.layers[i].values)

    def join(s, r, c1, L):
        for i in s.e.att: c1.layers[i].keys, c1.layers[i].values = rot(c1.layers[i].keys), rot(c1.layers[i].values)
        super().join(r, c1, L)            # copies, sets done[r] = target(L)
        d = {}; s.e._quant_rows(lambda i: (s.cache.layers[i].keys, s.cache.layers[i].values), {r: L}, d)   # [0, target(L))
        s.done[r] = d.get(r, 0)


class EngineR(H.Engine):
    slice_cls = RSlice

    @torch.no_grad()
    def prefill(s, ids):          # batch-1 prefill, NO quantisation here (the slice join rotates, then quantises)
        import arms as A
        c1 = A.make_cache(s.model); x = torch.tensor([ids], device=s.dev); H._State.active = None
        out = s.model(input_ids=x, past_key_values=c1, use_cache=True, logits_to_keep=1)
        return c1, out.logits[0, -1].float()

    def attend(s, module, q, k, v, scaling):
        A_, Hh, _, D = q.shape; lens = s._cur_lens + 1
        Hm = hadamard(D, q.device); qr = (q[:, :, 0].float() @ Hm).to(q.dtype).contiguous()
        if H.DEV_TRITON and q.is_cuda:
            o = H.attn_decode(qr, lens.to(torch.int32), k, v, s.nch, nkv=k.shape[1], G=Hh // k.shape[1])
        else:
            o = H.attn_ref(qr.cpu(), lens.cpu(), k.cpu(), v.cpu(), scaling).to(q.device)
        return (o.float() @ Hm.t()).to(q.dtype).unsqueeze(1)


# ------------------------------------------------------------------------------------------------ packed
class PKLayer:
    is_sliding = False; is_compileable = False

    def __init__(s, nkv, D, Tcap, b, dev):
        assert b in (2, 3, 4) and Tcap % G == 0 and (b != 3 or True)
        s.b, s.Tcap, s.nkv, s.D = b, Tcap, nkv, D; s.is_initialized = True; s.lens = None
        R_, bf = MF * nkv, torch.bfloat16
        # 3-bit: 32 codes of 3 bits do not fill int32 words in E-0080's layout (32 // 3 = 10 per word); codes per group of 32
        # tokens = ceil(32 / 10) words. E-0080's quant_pack needs 32 % (32 // b) == 0 -> b = 3 is not supported (see report).
        assert 32 % (32 // b) == 0, f'E-0080 packing does not support {b} bits'
        s.kc = torch.zeros(R_, D, Tcap * b // 32, dtype=torch.int32, device=dev)
        s.kx = torch.zeros(R_, D, Tcap // G, dtype=bf, device=dev); s.km = torch.zeros_like(s.kx)
        s.vc = torch.zeros(R_, Tcap, D * b // 32, dtype=torch.int32, device=dev)
        s.vx = torch.zeros(R_, Tcap, D // G, dtype=bf, device=dev); s.vm = torch.zeros_like(s.vx)
        s.wk = torch.zeros(MF, nkv, W, D, dtype=bf, device=dev); s.wv = torch.zeros_like(s.wk)
        s.keys = s.values = None

    def update(s, k, v, *a, **kw):        # decode only: rotated token into the ring at its own position
        ar = torch.arange(k.shape[0], device=k.device); sl = s.lens % W
        s.wk[ar, :, sl] = rot(k)[:, :, 0]; s.wv[ar, :, sl] = rot(v)[:, :, 0]
        return k, v

    def get_seq_length(s, *a, **kw): return 0
    def get_mask_sizes(s, *a, **kw): return 0, 0

    def pack(s, r, d0, t):
        """Ring tokens [d0, t) of row r (complete 32-groups) -> packed codes."""
        P = p80(); b = s.b; pos = torch.arange(d0, t, device=s.wk.device) % W; rows = slice(r * s.nkv, (r + 1) * s.nkv)
        K = s.wk[r][:, pos]; V = s.wv[r][:, pos]                 # (nkv, n, D) rotated BF16
        kc, kx, km = P['quant_pack'](K.transpose(1, 2), b)
        s.kc[rows, :, d0 * b // 32:t * b // 32] = kc; s.kx[rows, :, d0 // G:t // G] = kx; s.km[rows, :, d0 // G:t // G] = km
        vc, vx, vm = P['quant_pack'](V, b)
        s.vc[rows, d0:t] = vc; s.vx[rows, d0:t] = vx; s.vm[rows, d0:t] = vm

    def deq_row(s, r, n):
        """Dense rotated K, V of row r for positions [0, n) (tests)."""
        P = p80(); rows = slice(r * s.nkv, (r + 1) * s.nkv); b = s.b
        K = P['unpack'](s.kc[rows], s.kx[rows], s.km[rows], b).transpose(1, 2); V = P['unpack'](s.vc[rows], s.vx[rows], s.vm[rows], b)
        return K[:, :n], V[:, :n]


class PKSlice(H.Slice):
    def __init__(s, eng, Tmax):
        import arms as A
        s.e = eng; s.cache = A.make_cache(eng.model); s.lens = torch.zeros(MF, dtype=torch.long); s.done = {}
        s.items = [None] * MF; s.lin_init = False; s.graph = None
        s.Tcap = ((Tmax + 1023) // 1024) * 1024
        for i in eng.att: s.cache.layers[i] = PKLayer(eng.nkv, eng.hd, s.Tcap, eng.kvb[i], eng.dev)
        s.done_dev = torch.zeros(MF, dtype=torch.long, device=eng.dev)

    def join(s, r, c1, L):
        t = s.e._target(L); ar = torch.arange(t, L)
        for i in s.e.att:
            Ly = s.cache.layers[i]; K, V = rot(c1.layers[i].keys[0]), rot(c1.layers[i].values[0])     # (nkv, L, D)
            for x in (Ly.kc, Ly.kx, Ly.km, Ly.vc, Ly.vx, Ly.vm): x[r * Ly.nkv:(r + 1) * Ly.nkv].zero_()
            Ly.wk[r].zero_(); Ly.wv[r].zero_()
            o = 0
            while o < t:                                          # pack [0, t) in pieces of <= 4096 tokens via the ring path
                e = min(t, o + 4096); P = p80(); b = Ly.b; rows = slice(r * Ly.nkv, (r + 1) * Ly.nkv)
                kc, kx, km = P['quant_pack'](K[:, o:e].transpose(1, 2), b)
                Ly.kc[rows, :, o * b // 32:e * b // 32] = kc; Ly.kx[rows, :, o // G:e // G] = kx; Ly.km[rows, :, o // G:e // G] = km
                vc, vx, vm = P['quant_pack'](V[:, o:e], b)
                Ly.vc[rows, o:e] = vc; Ly.vx[rows, o:e] = vx; Ly.vm[rows, o:e] = vm; o = e
            Ly.wk[r][:, ar % W] = K[:, t:L]; Ly.wv[r][:, ar % W] = V[:, t:L]
        for i in s.e.rec:                                         # hyb93b.Slice.join, recurrent part (verbatim logic)
            src = c1.layers[i]
            if not s.lin_init:
                dst = copy.copy(src)
                for name in ('conv_states', 'recurrent_states'):
                    d = dict(getattr(src, name))
                    for k, x in d.items():
                        if torch.is_tensor(x): d[k] = torch.zeros((MF,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
                    setattr(dst, name, d)
                for name, x in list(vars(src).items()):
                    if name in ('conv_states', 'recurrent_states'): continue
                    if torch.is_tensor(x): setattr(dst, name, x.clone())
                    elif isinstance(x, dict): setattr(dst, name, dict(x))
                s.cache.layers[i] = dst
            dst = s.cache.layers[i]
            for name in ('conv_states', 'recurrent_states'):
                for k, x in getattr(src, name).items():
                    if torch.is_tensor(x): getattr(dst, name)[k][r].copy_(x[0])
        s.lin_init = True; s.lens[r] = L; s.done[r] = t; s.graph = None


class EnginePK(EngineR):
    slice_cls = PKSlice
    use_graph = False

    def __init__(s, model, kvb, pace_on=False, graph=False):
        super().__init__(model, kvb=kvb, pace_on=pace_on); s.use_graph = graph; s.graph_info = dict(captured=0, failed=None, replays=0)

    def attend(s, module, q, k, v, scaling):
        Ly = s._cur_slice.cache.layers[module.layer_idx]; A_, Hh, _, D = q.shape; nkv = Ly.nkv; R_ = Hh // nkv
        lens = s._cur_lens; done = s._cur_done; Hm = hadamard(D, q.device)
        qr = q[:, :, 0].float() @ Hm                                                    # (MF, H, D) fp32
        ar = torch.arange(Ly.Tcap, device=q.device)
        if q.is_cuda:
            sc = H_ext().qk_packed(qr.reshape(-1, D).contiguous(), Ly.kc, Ly.kx, Ly.km, Ly.b, G, float(scaling))
        else:
            Kd = p80()['unpack'](Ly.kc, Ly.kx, Ly.km, Ly.b).float()                    # (MF*nkv, D, Tcap)
            sc = (qr.reshape(MF * nkv, R_, D) @ Kd).reshape(MF * Hh, -1) * scaling
        sc = torch.where((ar[None] < done[:, None])[:, None], sc.view(MF, Hh, -1), float('-inf')).view(MF * Hh, -1)
        ws = (qr.view(MF, nkv, R_, D) @ Ly.wk.float().transpose(-1, -2)) * scaling        # (MF, nkv, R, W)
        j = torch.arange(W, device=q.device)
        wvalid = ((j[None] - done[:, None]) % W) <= (lens - done)[:, None]               # slot j holds a position in [done, lens]
        ws = torch.where(wvalid[:, None, None], ws, float('-inf')).reshape(MF * Hh, W)
        P = torch.softmax(torch.cat([sc, ws], -1), -1)
        if q.is_cuda:
            o = H_ext().pv_packed(P, Ly.vc, Ly.vx, Ly.vm, Ly.b, G, Ly.Tcap // SPLIT_T).sum(0)
        else:
            Vd = p80()['unpack'](Ly.vc, Ly.vx, Ly.vm, Ly.b).float()                    # (MF*nkv, Tcap, D)
            o = (P[:, :Ly.Tcap].reshape(MF * nkv, R_, -1) @ Vd).reshape(MF * Hh, D)
        o = o.view(MF, nkv, R_, D) + P[:, Ly.Tcap:].reshape(MF, nkv, R_, W) @ Ly.wv.float()
        return (o.reshape(MF, Hh, D) @ Hm.t()).to(q.dtype).unsqueeze(1)

    def _pack_rows(s, sl):
        for r in range(MF):
            if sl.items[r] is None: continue
            n = int(sl.lens[r]); t = s._target(n); d0 = sl.done.get(r, 0)
            if t > d0:
                for i in s.att: sl.cache.layers[i].pack(r, d0, t)
                sl.done[r] = t

    def _forward(s, sl):
        return s.model(input_ids=sl.toks_dev.view(MF, 1), position_ids=sl.lens_dev.view(MF, 1), past_key_values=sl.cache, use_cache=True,
                       attention_mask={'full_attention': None, 'linear_attention': None}, logits_to_keep=1).logits[:, -1].float()

    @torch.no_grad()
    def step(s, sl, toks):
        if not hasattr(sl, 'lens_dev'):
            sl.lens_dev = torch.zeros(MF, dtype=torch.long, device=s.dev); sl.toks_dev = torch.zeros(MF, dtype=torch.long, device=s.dev)
        sl.lens_dev.copy_(sl.lens); sl.toks_dev.copy_(toks)
        sl.done_dev.copy_(torch.tensor([sl.done.get(r, 0) if sl.items[r] is not None else 0 for r in range(MF)]))
        for i in s.att: sl.cache.layers[i].lens = sl.lens_dev
        if s.pace_on:
            import statequant.patch as SP
            SP.set_positions(s.model, sl.lens)
        s._cur_lens, s._cur_done, s._cur_slice = sl.lens_dev, sl.done_dev, sl; H._State.active = s; s.nch = 1
        try:
            if s.use_graph and s.dev.type == 'cuda' and s.graph_info['failed'] is None:
                lg = s._graph_step(sl)
            else:
                lg = s._forward(sl).clone()
        finally:
            H._State.active = None
        for r in range(MF):
            if sl.items[r] is not None: sl.lens[r] += 1
        s._pack_rows(sl)
        return lg

    def _graph_step(s, sl):
        if sl.graph is None:          # (re)capture after warm-up; a join changes no tensor address, so one graph per slice
            if getattr(sl, '_g', None) is not None: sl.graph = sl._g
            else:
                try:
                    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(st): sl._eager = s._forward(sl)     # warm-up on a side stream (this IS the step's result)
                    torch.cuda.current_stream().wait_stream(st)
                    out = sl._eager.clone()
                    g = torch.cuda.CUDAGraph()
                    snap = s._snapshot(sl)
                    with torch.cuda.graph(g): sl._gout = s._forward(sl)
                    s._restore(sl, snap)                                        # capture does run nothing, but be safe
                    sl._g = sl.graph = g; s.graph_info['captured'] += 1
                    return out
                except Exception as ex:   # noqa: BLE001
                    s.graph_info['failed'] = repr(ex)[:400]; torch.cuda.synchronize()
                    return s._forward(sl).clone()
        sl.graph.replay(); s.graph_info['replays'] += 1
        return sl._gout.clone()

    def _snapshot(s, sl):
        return None

    def _restore(s, sl, snap):
        pass


def H_ext():
    return p80()['ext']()


def _install():
    """Route 1-token decode attention of an EngineR / EnginePK to its attend(); everything else to the previous function."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if getattr(ALL_ATTENTION_FUNCTIONS, '_e93hp', False): return
    prev = ALL_ATTENTION_FUNCTIONS['sdpa']

    def fn(module, q, k, v, mask, scaling=None, **kw):
        e = H._State.active
        if isinstance(e, EngineR) and q.shape[2] == 1:
            return e.attend(module, q, k, v, scaling), None
        return prev(module, q, k, v, mask, scaling=scaling, **kw)
    ALL_ATTENTION_FUNCTIONS['sdpa'] = fn; ALL_ATTENTION_FUNCTIONS._e93hp = True


_orig_init = EngineR.__init__


def _init(s, *a, **kw):
    _orig_init(s, *a, **kw); _install()


EngineR.__init__ = _init
_OrigSlice = H.Slice
H.Slice = lambda e, T: getattr(e, 'slice_cls', _OrigSlice)(e, T)    # driver hook (this process only; hyb93b.py unchanged)
