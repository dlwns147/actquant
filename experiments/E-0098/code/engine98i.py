"""E-0098 exec_13: engine98i = engine98g made as fast as possible, accuracy approximately guaranteed (D-081: not bitwise).
Import FIRST (before hyb93b), like engine98f / engine98g. Storage, codecs, stage rules and the sampler are engine98g's.
What changes (each behind a switch; ON['i'] = False gives engine98g's numerics exactly, for in-process references):
 1. W4 linears (decode AND prefill): F.linear on a bf16 weight cached once per linear (= lin.dense(), the prefill weight; cuBLAS).
    exec_12 unit (gs15, all linears, MF 128): 5.3 ms per step vs 42.9 ms for engine98g's in-register packed GEMM. Env E98I_W4=cache
    (default) | g (engine98g's kernel). Memory: + the bf16 weights (~7 GB), made once at build (materialize()).
 2. Row-count tiers. A slice keeps its MF-row storage; the forward runs on rows [0, m) only, m = the smallest tier >= the highest
    live slot + 1 (tiers MF, then powers of two down to E98I_TMIN = 8). When the queue is empty, live rows at slots >= m are moved
    (engine98f._move, bitwise row copy) into free slots < m. Every per-row tensor of the forward is a VIEW of rows [0, m) of the
    slice's tensors (arena, ring, conv / recurrent state, fast-store codes, scratch), so no copy per step. One CUDA graph per (slice, m).
 3. Fused one-token GDN recurrence (gdn98f._gdn1) for every row type, including the fast state stores (their decode op calls HF's
    function on a decoded fp32 scratch; the fused kernel runs on that scratch). Env E98I_GDN=1 (default).
 4. MF (env E93_MF) 128 / 192 / 256: measured by prof13.py, chosen per row type by throughput.
Rows with packed98.StateStore (HQ state) keep tiers off (that store indexes MF rows internally)."""
import os
os.environ.setdefault('E93_MF', '128')
import contextlib, copy, time
import torch
import torch.nn.functional as F
import engine98g as EG
import engine98f as EF
import engine93hq as Q
import hyb93b as H
import packed98 as P
import state98f as SF
import score98 as S8

MF = EF.MF
ON = dict(i=os.environ.get('E98I', '1') == '1')
TMIN = int(os.environ.get('E98I_TMIN', '8'))
CFG = dict(W4=os.environ.get('E98I_W4', 'cache'), TIER=os.environ.get('E98I_TIER', '1') == '1', TMIN=TMIN,
           GDN=os.environ.get('E98I_GDN', '1') == '1', MF=MF)
TIERS = [MF] + [t for t in (256, 128, 64, 32, 16, 8, 4, 2, 1) if t < MF and t >= TMIN]


# ================================================================================================ 1. W4: cached bf16 weight
_W4_PREV = Q.W4Linear.forward                         # engine98f's _w4_forward (installed when engine98f was imported)


def wdense(lin):
    w = getattr(lin, '_wd', None)
    if w is None: w = lin._wd = lin.dense().contiguous()
    return w


def _w4_forward(self, x):
    if ON['i'] and CFG['W4'] == 'cache': return F.linear(x, wdense(self))
    return _W4_PREV(self, x)


Q.W4Linear.forward = _w4_forward


def materialize(model):
    n = b = 0
    if not (ON['i'] and CFG['W4'] == 'cache'): return dict(n=0, gib=0.0)
    for m in model.modules():
        if isinstance(m, Q.W4Linear):
            w = wdense(m); n += 1; b += w.numel() * w.element_size()
    torch.cuda.empty_cache()
    return dict(n=n, gib=b / 2 ** 30)


# ================================================================================================ attention: skip empty splits
import triton
import triton.language as tl
from engine98f import _kt, _vt


@triton.jit
def _attn_split_i(Qp, AK32, AKbf, AV32, AVbf, META, DONE, MO, LO, OO, rowk, rowv, scale, i2, i3, i4, i8, NSP,
                  NKV: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, BT: tl.constexpr, SPL: tl.constexpr):
    """engine98f._attn_split; a split at or past the row's packed count (never read by the combine, which loops over
    ceil(done / SPL) splits) loads and stores nothing. engine98f wrote ~142 MB of empty partials per layer at 128 rows."""
    pid = tl.program_id(0); sp = tl.program_id(1)
    r = pid // NKV; h = pid % NKV
    done = tl.load(DONE + r).to(tl.int32)
    if sp * SPL < done:
        wk = tl.load(META + r * 3); wv = tl.load(META + r * 3 + 1); T = tl.load(META + r * 3 + 2)
        t_end = tl.minimum(done, sp * SPL + SPL)
        rr = tl.arange(0, RP); d = tl.arange(0, D)
        q = tl.load(Qp + (pid * R + rr)[:, None] * D + d[None, :], mask=rr[:, None] < R, other=0.0)
        m = tl.full([RP], float('-inf'), tl.float32); l = tl.zeros([RP], tl.float32); acc = tl.zeros([RP, D], tl.float32)
        r64 = r.to(tl.int64)
        rk32 = r64 * rowk; rkbf = r64 * rowk * 2; rv32 = r64 * rowv; rvbf = r64 * rowv * 2
        for t0 in range(sp * SPL, t_end, BT):
            t = t0 + tl.arange(0, BT)
            k = _kt(AK32, AKbf, rk32, rkbf, h, T, wk, t, d, NKV, D, i2, i3, i4, i8)
            s = tl.dot(q, k, input_precision='ieee') * scale
            mnew = tl.maximum(m, tl.max(s, 1))
            p = tl.exp(s - mnew[:, None]); alpha = tl.exp(m - mnew)
            v = _vt(AV32, AVbf, rv32, rvbf, h, T, wv, t, d, NKV, D, i2, i3, i4, i8)
            l = l * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p, v, input_precision='ieee'); m = mnew
        o = (pid.to(tl.int64) * NSP + sp) * RP + rr
        tl.store(MO + o, m); tl.store(LO + o, l); tl.store(OO + o[:, None] * D + d[None, :], acc)


def attend_arena_i(qr, Ly, meta, done, lens, scaling, nsp):
    MF_, Hh, D = qr.shape; nkv = Ly.nkv; R = Hh // nkv; RP = 16
    qf = qr.contiguous()
    MO = torch.empty(MF_ * nkv * nsp * RP, device=qr.device, dtype=torch.float32); LO = torch.empty_like(MO)
    OO = torch.empty(MF_ * nkv * nsp * RP, D, device=qr.device, dtype=torch.float32)
    ak, av = Ly.ak, Ly.av
    _attn_split_i[(MF_ * nkv, nsp)](qf, ak.view(torch.int32), ak.view(torch.bfloat16), av.view(torch.int32), av.view(torch.bfloat16), meta, done,
                                    MO, LO, OO, ak.shape[1] // 4, av.shape[1] // 4, float(scaling), EF._INV[2], EF._INV[3], EF._INV[4], EF._INV[8], nsp,
                                    NKV=nkv, D=D, R=R, RP=RP, BT=32, SPL=EF.SPLIT, num_warps=4, enable_fp_fusion=False)
    out = torch.empty(MF_, Hh, D, device=qr.device, dtype=torch.float32)
    EF._attn_combine[(MF_ * nkv,)](qf, MO, LO, OO, Ly.wk, Ly.wv, done, lens, out, float(scaling), nsp,
                                   NKV=nkv, D=D, R=R, RP=RP, WR=EF.W, SPL=EF.SPLIT, num_warps=4, enable_fp_fusion=False)
    return out


# ================================================================================================ 3. fused one-token GDN (switchable)
GDN_STATS = dict(fused=0, orig=0)


def install_gdn(model):
    import sys
    import gdn98f
    done = []

    def fused(orig, query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kw):
        # exec_13: HF 5.26 passes the layer's **kwargs through (gdn98f required none, so every call fell back); only cu_seqlens matters
        B, T, Hk, DK = key.shape; Hh = value.shape[2]; DV = value.shape[-1]
        why = ('T' if T != 1 else 'state' if initial_state is None else 'dtype' if initial_state.dtype != torch.float32 else
               'contig' if not initial_state.is_contiguous() else 'heads' if (query.shape[2] != Hk or Hh % Hk) else
               'cu_seqlens' if kw.get('cu_seqlens') is not None else None)
        if why:
            GDN_STATS[why] = GDN_STATS.get(why, 0) + 1
            return orig(query, key, value, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
        if Hh != Hk:
            query = query.repeat_interleave(Hh // Hk, dim=2); key = key.repeat_interleave(Hh // Hk, dim=2)
        q = query.reshape(B * Hh, DK).contiguous(); k = key.reshape(B * Hh, DK).contiguous(); v = value.reshape(B * Hh, DV).contiguous()
        o = torch.empty(B * Hh, DV, device=value.device, dtype=torch.float32)
        gdn98f._gdn1[(B * Hh, DV // 32)](q, k, v, g.reshape(-1).contiguous(), beta.reshape(-1).contiguous(), initial_state, o, DK ** -0.5,
                                         H=Hh, DK=DK, DV=DV, BV=32, L2=bool(use_qk_l2norm_in_kernel), num_warps=4)
        GDN_STATS['fused'] += 1
        return o.view(B, 1, Hh, DV).to(value.dtype), (initial_state if output_final_state else None)

    def mk(orig):
        def fn(*a, **kw):
            if ON['i'] and CFG['GDN']:
                return fused(orig, *a, **kw)
            GDN_STATS['orig'] += 1
            return orig(*a, **kw)
        fn._e98i = True; fn._orig = orig
        return fn
    for m in model.modules():
        if not type(m).__name__.endswith('GatedDeltaNet'): continue
        for a in list(vars(m)):
            if 'recurrent_gated_delta_rule' in a and 'chunk' not in a and callable(getattr(m, a)) and not getattr(getattr(m, a), '_e98i', False):
                setattr(m, a, mk(getattr(m, a))); done.append('attr:' + a)
        mod = sys.modules[type(m).__module__]
        for a in dir(mod):
            f = getattr(mod, a)
            if 'recurrent_gated_delta_rule' in a and 'chunk' not in a and callable(f) and not getattr(f, '_e98i', False) and not getattr(f, '_state98f', None):
                setattr(mod, a, mk(f)); done.append(f'{mod.__name__}.{a}')
    return sorted(set(done))


# ================================================================================================ fast state store on row views
def _fs_scratch(s, H_):
    if getattr(s, 'SSf', None) is None:
        s.SSf = torch.zeros(P.MF, H_, SF.KD, SF.VD, device=s.dev)
        if s.fast_kind == 'S2_GGA_PW': s.SOf = torch.zeros_like(s.SSf)
    m = getattr(s.cur, 'm', P.MF) if s.cur is not None else P.MF
    s.SS = s.SSf[:m]
    if s.fast_kind == 'S2_GGA_PW': s.SO = s.SOf[:m]
    return s.SS


def _fs_dec(s, j, d, out, outo=None):
    L = s.lay[j]; pw = 'qp' in d; n = d['codes'].shape[0] * L.H
    if pw: SF._dec[(n,)](d['codes'], d['aux'], L.meta, out, outo, d['qp'], d['qps'], d['qv'], d['qvs'], L.NB, L.NA, H=L.H, K=SF.KD, V=SF.VD, M=SF.M_PW, num_warps=8, enable_fp_fusion=False)
    else: SF._dec[(n,)](d['codes'], d['aux'], L.meta, out, out, d['codes'], d['codes'], d['codes'], d['codes'], L.NB, L.NA, H=L.H, K=SF.KD, V=SF.VD, M=0, num_warps=8, enable_fp_fusion=False)


def _fs_dec_rows(s, j, d):
    out = torch.empty(d['codes'].shape[0], s.lay[j].H, SF.KD, SF.VD, device=s.dev)
    if 'qp' in d:
        o2 = torch.empty_like(out); s.dec(j, d, out, o2); return o2
    s.dec(j, d, out); return out


SF.FastStore._scratch = _fs_scratch            # at m = MF these equal state98f's (same buffers, same grids)
SF.FastStore.dec = _fs_dec
SF.FastStore.dec_rows = _fs_dec_rows
_cmp_codec0, _cmp_bf160 = SF.FastStore._cmp_codec, SF.FastStore._cmp_bf16


def _act_rows(s):
    return [r for r in range(getattr(s.cur, 'm', P.MF)) if s.cur.items[r] is not None]


def _cmp_codec(s, j, d, x, src16):                 # state98f's check on the view's rows (check=True only)
    import statecodecs as C
    bits, w = s.base._pd.get((j, s.dev)) or (s.base.plan[j][0].to(s.dev), s.base.plan[j][1].to(s.dev))
    ref, z, r_full, c, integer = C.fit_codes(x, bits, w, s.base.group, None)
    piv = (bits == 16)[None, :, None, None]
    ref = torch.where(piv, src16.half().float(), ref)
    got = s._dec_plain(j, d); act = _act_rows(s)
    g, e = got[act], ref[act]; diff = (g != e)
    s.mism['state'] += int(diff.sum()); s.mism['state_values'] += e.numel(); s.mism['steps'] += 1
    s.mism['state_max_abs'] = max(s.mism['state_max_abs'], float((g - e).abs().max()) if e.numel() else 0.0)
    s.mism['state_heads'] += diff.shape[0] * diff.shape[1]; s.mism['state_heads_differ'] += int(diff.flatten(2).any(-1).sum())


def _cmp_bf16(s, Sout, xb):
    act = _act_rows(s)
    g, e = xb[act].float(), Sout[act].to(torch.bfloat16).float()
    s.mism['steps'] += 1; s.mism['state_values'] += e.numel(); s.mism['state'] += int((g != e).sum())


SF.FastStore._cmp_codec = _cmp_codec
SF.FastStore._cmp_bf16 = _cmp_bf16


# ================================================================================================ 2. row views
class RowView:
    """rows [0, m) of slice sl, as a slice object for the forward: every per-row tensor is a view of sl's (same storage)."""
    def __init__(s, sl, m):
        s.m, s.e = m, sl.e                                     # no reference back to sl (no cycle: the slice is freed with the run)
        s.items = sl.items                                     # same list (read only here)
        c = copy.copy(sl.cache); c.layers = copy.copy(sl.cache.layers); s.cache = c
        s.lens_dev, s.toks_dev, s.done_dev = sl.lens_dev[:m], sl.toks_dev[:m], sl.done_dev[:m]
        s.meta_d = sl.meta_d[:, :m]; s.nsp = sl.nsp
        for i in sl.e.att:
            Lb = sl.cache.layers[i]; L = copy.copy(Lb)
            L.ak, L.av, L.wk, L.wv = Lb.ak[:m], Lb.av[:m], Lb.wk[:m], Lb.wv[:m]; L.lens = s.lens_dev
            c.layers[i] = L
        for i in sl.e.rec:
            Lb = sl.cache.layers[i]; L = copy.copy(Lb)
            for name in ('conv_states', 'recurrent_states'):
                d = getattr(Lb, name)
                setattr(L, name, EF.InplaceDict({k: (x[:m] if torch.is_tensor(x) and x.shape[0] == MF else x) for k, x in d.items()}))
            c.layers[i] = L
        s.state = None
        if sl.state is not None:
            s.state = dict(sl.state); s.state['S'] = {j: {n: (t[:m] if torch.is_tensor(t) and t.dim() and t.shape[0] == MF else t) for n, t in dd.items()}
                                                     for j, dd in sl.state['S'].items()}
        s.graph = None; s._gout = None


class SliceI(EF.SliceF):
    def __init__(s, eng, Tmax):
        super().__init__(eng, Tmax)
        s.lens_dev = torch.zeros(MF, dtype=torch.long, device=eng.dev); s.toks_dev = torch.zeros(MF, dtype=torch.long, device=eng.dev)
        s.views = {}

    def join(s, r, c1, L):
        EF.SliceF.join(s, r, c1, L)                            # looked up at call time (test98f's known test patches it)
        if not getattr(s, '_inplace', False):                  # always in place (views alias these tensors)
            for i in s.e.rec:
                for name in ('conv_states', 'recurrent_states'):
                    setattr(s.cache.layers[i], name, EF.InplaceDict(getattr(s.cache.layers[i], name)))
            s._inplace = True

    def view(s, m):
        v = s.views.get(m)
        if v is None: v = s.views[m] = RowView(s, m)
        return v


class EngineI(EG.EngineG):
    slice_cls = SliceI

    def __init__(s, model, specs_of, state_store=None, capture=False, graph=True):
        super().__init__(model, specs_of, state_store=state_store, capture=capture, graph=graph)
        st = state_store
        s.tier_ok = ON['i'] and CFG['TIER'] and (st is None or isinstance(st, SF.FastStore))
        s.tstats = {}                                          # m -> forwards

    def tier_of(s, hi):
        if not s.tier_ok: return MF
        t = MF
        for x in TIERS:
            if x >= hi: t = x
        return t

    def attend(s, module, q, k, v, scaling):
        if not (ON['i'] and os.environ.get('E98I_ATT', 'skip') == 'skip'): return super().attend(module, q, k, v, scaling)
        sl = s._cur_slice; Ly = sl.cache.layers[module.layer_idx]
        _, Hh, _, D = q.shape; Hm = EF.HP.hadamard(D, q.device)
        qr = q[:, :, 0].float() @ Hm
        a = s.att.index(module.layer_idx)
        o = attend_arena_i(qr, Ly, sl.meta_d[a], s._cur_done, s._cur_lens, scaling, sl.nsp)
        return (o @ Hm.t()).to(q.dtype).unsqueeze(1)

    def _forward(s, v):
        m = v.m
        return s.model(input_ids=v.toks_dev.view(m, 1), position_ids=v.lens_dev.view(m, 1), past_key_values=v.cache, use_cache=True,
                       attention_mask={'full_attention': None, 'linear_attention': None}, logits_to_keep=1).logits[:, -1].float()

    @torch.no_grad()
    def step(s, sl, toks, m=None):
        """toks: (m,) long; forward on rows [0, m) of sl. Returns logits (m, V) fp32."""
        m = m or MF; v = sl.view(m)
        if s.state_store: s.state_store.begin_step(v)
        tf = torch.full((MF,), s.pad_id, dtype=torch.long); tf[:m] = toks
        sl.lens_dev.copy_(sl.lens); sl.toks_dev.copy_(tf)
        sl.done_dev.copy_(torch.tensor([sl.done.get(r, 0) if sl.items[r] is not None else 0 for r in range(MF)]))
        sl.meta_d.copy_(sl.meta_h)
        for i in s.att: v.cache.layers[i].lens = v.lens_dev
        s._cur_lens, s._cur_done, s._cur_slice = v.lens_dev, v.done_dev, v; H._State.active = s; s.nch = 1
        try:
            if s.use_graph and s.graph_info['failed'] is None: lg = s._graph_step(v)
            else: lg = s._fwd(v).clone()
        finally:
            H._State.active = None
            if s.state_store: s.state_store.cur = None
        s.stats['forwards'] += 1; s.tstats[m] = s.tstats.get(m, 0) + 1
        for r in range(MF):
            if sl.items[r] is not None: sl.lens[r] += 1
        s._pack_rows(sl)
        return lg

    def _graph_step(s, v):
        """engine98f._graph_step per row view; all graphs share one memory pool (E98I_POOL=1, default): a replay leaves nothing
        in the pool that a later replay reads (inputs / state live outside it; the logits are cloned right after the replay)."""
        if v.graph is None:
            st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st): eager = s._fwd(v)
            torch.cuda.current_stream().wait_stream(st)
            out = eager.clone(); del eager
            try:
                if os.environ.get('E98I_POOL', '1') == '1' and getattr(s, '_pool', None) is None: s._pool = torch.cuda.graph_pool_handle()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=getattr(s, '_pool', None)): v._gout = s._fwd(v)
                v.graph = g; s.graph_info['captured'] += 1
            except Exception as ex:   # noqa: BLE001
                s.graph_info['failed'] = repr(ex)[:400]; torch.cuda.synchronize()
            return out
        v.graph.replay(); s.graph_info['replays'] += 1
        return v._gout.clone()

    def can_compact(s):
        st = s.state_store
        return st is None or isinstance(st, SF.FastStore) or getattr(st, 'movable', False) or EF.EngineF.can_compact(s)

    def run(s, items, B, Tmax, choose_batch, on_done=None, log=None):
        """engine98f.run + row-count tiers. choose_batch(lg [n, V] fp32, rows) -> token ids."""
        nsl = (B + MF - 1) // MF; caps = [min(MF, B - k * MF) for k in range(nsl)]
        sls = [s.slice_cls(s, Tmax) for _ in range(nsl)]; q = list(items); nxt = {}; t0 = time.time(); steps = 0

        def admit(sl, r):
            it = q.pop(0); c1, lg = s.prefill(it['ids']); sl.join(r, c1, len(it['ids'])); del c1
            it['_gen'] = []; sl.items[r] = it; sl.set_meta(r)
            tok = choose_batch(lg.view(1, -1), [(it, 0)])[0]
            it['_gen'].append(tok); nxt[(id(sl), r)] = tok
            if len(it['_gen']) >= it['cap'] or tok in it.get('stops', ()): fin(sl, r)

        def fin(sl, r):
            it = sl.items[r]; sl.items[r] = None; sl.lens[r] = 0; sl.done.pop(r, None); nxt.pop((id(sl), r), None); sl.set_meta(r)
            if on_done: on_done(it)

        for k, sl in enumerate(sls):
            for r in range(caps[k]):
                if q: admit(sl, r)
        while any(it is not None for sl in sls for it in sl.items):
            for k, sl in enumerate(sls):
                live = [r for r in range(MF) if sl.items[r] is not None]
                if not live: continue
                if s.tier_ok and not q:                        # in-slice compaction to the smallest tier
                    m = s.tier_of(len(live))
                    hi = [r for r in live if r >= m]
                    if hi:
                        free = [r for r in range(m) if sl.items[r] is None]
                        for r, r2 in zip(hi, free):
                            tok = nxt.pop((id(sl), r)); s._move(sl, r, sl, r2); nxt[(id(sl), r2)] = tok
                        live = [r for r in range(MF) if sl.items[r] is not None]
                m = s.tier_of(max(live) + 1)
                toks = torch.full((m,), s.pad_id, dtype=torch.long)
                for r in live: toks[r] = nxt[(id(sl), r)]
                lg = s.step(sl, toks, m); steps += 1
                tk = choose_batch(lg, [(sl.items[r], len(sl.items[r]['_gen'])) if sl.items[r] is not None else None for r in range(m)])
                for r in live:
                    it = sl.items[r]; tok = tk[r]
                    it['_gen'].append(tok); nxt[(id(sl), r)] = tok
                    if len(it['_gen']) >= it['cap'] or tok in it.get('stops', ()): fin(sl, r)
                for r in range(caps[k]):
                    if sl.items[r] is None and q: admit(sl, r)
            if s.compact and not q and len(sls) > 1 and s.can_compact():
                for kb in range(len(sls) - 1, 0, -1):
                    src = sls[kb]; rows = [r for r in range(MF) if src.items[r] is not None]
                    if not rows: continue
                    free = [(sl, r) for sl in sls[:kb] for r in range(MF) if sl.items[r] is None]
                    if len(free) < len(rows): break
                    for r, (dst, r2) in zip(rows, free):
                        key = (id(src), r); tok = nxt.pop(key); s._move(src, r, dst, r2); nxt[(id(dst), r2)] = tok
            if log and steps % 500 == 0: log(f'[e98i] calls {steps} {time.time() - t0:.0f}s tiers {s.tstats}')
        s._cur_slice = None
        if s.state_store is not None: s.state_store.cur = None
        return dict(calls=steps, wall=time.time() - t0, moves=s.stats['moves'], tiers=dict(s.tstats))


# ================================================================================================ 5. sampler without the full-vocabulary sort
class Sampler(EF.Sampler):
    """engine98f.Sampler with the warper chain (temperature 1, top-k 20, top-p 0.95, min-p 0: sampler.py constants, asserted) computed
    on the top-k values only, and the inverse-CDF draw over the kept ids in vocabulary order (= sampler.inverse_cdf over the full
    vector, whose other entries are 0). Same u per row (the item's generator), same recorded signals. Not bitwise: the softmax
    normaliser is summed over 20 values instead of the full masked vector (float rounding only). E98I_SMP=ref -> engine98f's."""
    def __init__(s, mode='prod'):
        super().__init__(mode)
        import sampler as SM
        s.ok = ON['i'] and os.environ.get('E98I_SMP', 'fast') == 'fast' and (SM.TEMP, SM.TOPK, SM.TOPP, SM.MINP) == (1.0, 20, 0.95, 0.0)
        s.K, s.TP = SM.TOPK, SM.TOPP

    def __call__(s, lg, rows):
        if not s.ok: return super().__call__(lg, rows)
        n = lg.shape[0]; S_ = lg.float().reshape(n, -1)
        u = torch.zeros(n, dtype=torch.float64)
        for r, x in enumerate(rows):
            if x is not None: u[r] = torch.rand(1, generator=x[0]['gen'], dtype=torch.float64)[0]
        tv, ti = torch.topk(S_, s.K, -1)                                     # descending
        p = torch.softmax(tv, -1)
        asc = p.flip(-1); cum = asc.cumsum(-1); rem = cum <= (1 - s.TP); rem[:, -1] = False   # HF TopP: ascending cumsum, keep >= 1
        keep = (~rem).flip(-1)
        pk = torch.where(keep, tv, float('-inf')); pr = torch.softmax(pk, -1)  # final probabilities of the kept ids
        order = torch.argsort(ti, -1); ids = ti.gather(1, order); pv = pr.gather(1, order)
        cs = pv.double().cumsum(-1); v = (u.to(cs.device) * cs[:, -1]).unsqueeze(1)
        jj = torch.searchsorted(cs, v, right=True).squeeze(1).clamp_max(s.K - 1)
        j = ids.gather(1, jj[:, None])[:, 0]                                  # (a zero-probability id is never first with cs > v)
        if s.mode == 'prod':
            lp = torch.log_softmax(S_, -1); ent = -(lp.exp() * lp).sum(-1)
            lpj = torch.log(pv.gather(1, jj[:, None])[:, 0].clamp_min(1e-30))
            res = torch.stack([ent.double(), (tv[:, 0] - tv[:, 1]).double(), lpj.double(), j.double()], 1).cpu()
            out = []
            for r, x in enumerate(rows):
                if x is None: out.append(None); continue
                it = x[0]; it['ent'].append(float(res[r, 0])); it['marg'].append(float(res[r, 1])); it['lp'].append(float(res[r, 2])); out.append(int(res[r, 3]))
            return out
        res = torch.cat([tv[:, :2].double(), j.double()[:, None]], 1).cpu(); out = []
        for r, x in enumerate(rows):
            if x is None: out.append(None); continue
            x[0]['top'].append((float(res[r, 0]), float(res[r, 1]))); out.append(int(res[r, 2]))
        return out


# ================================================================================================ build
def build(model, tok, att, label, kv_pick, state, capture=False, check=False, graph=True, fast=True):
    """engine98g.build / engine98f.build with EngineI (same stores, same specs). Returns (eng, ctx); eng.e98i = config."""
    import gen98 as G98
    if label == 'U16': specs_of = lambda L: S8.specs_static(att, [16] * len(att), [16] * len(att))
    else: specs_of = lambda L: G98.kv_specs(label, kv_pick, att, L)
    ctx = contextlib.nullcontext; st = None
    if fast and state in ('S2_GGA_PW', 'S3_GGA44', 'BF16'):
        if state == 'BF16': st = SF.FastStore(model, 'BF16', check=check)
        else:
            method = G98.S98.make_method(state, model, tok); st = SF.FastStore(model, state, method=method, check=check)
            import statequant as sq
            ctx = lambda: sq.apply(model, method)
    elif isinstance(state, (tuple, list)):
        bits, ef = state; assert not ef
        if bits < 16: st = P.StateStore(None, model, 'HQ', hq_bits=bits, check=check)
    elif state is not None:
        assert state in ('S2_GGA_PW', 'S3_GGA44'), state
        method = G98.S98.make_method(state, model, tok); st = P.StateStore(None, model, state, method=method, check=check)
        import statequant as sq
        ctx = lambda: sq.apply(model, method)
    eng = EngineI(model, specs_of, state_store=st, capture=capture, graph=graph)
    if isinstance(st, SF.FastStore):
        if state == 'BF16': st.eng_rec = eng.rec
        else: P.attach_state(eng, st)
        assert len(eng.rec) == len(st.gdn)
    elif st is not None: P.attach_state(eng, st)
    eng.gdn = install_gdn(model) if (ON['i'] and CFG['GDN']) else 0
    eng.e98i = dict(CFG, ON=ON['i'], TIERS=TIERS, tier_ok=eng.tier_ok, w4cache=materialize(model), gdn=eng.gdn)
    return eng, ctx


def takeover():
    """route engine98f.build / engine98g.build to this build (for the exec_10 / exec_11 test scripts)."""
    import gc
    def gb(model, tok, att, label, kv_pick, state, capture=False, check=False, graph=True, fast=True):
        gc.collect(); torch.cuda.empty_cache()             # the test scripts build one engine per item; free the last one (arena <-> engine cycles)
        return build(model, tok, att, label, kv_pick, state, capture=capture, check=check, graph=graph, fast=fast)
    def fb(model, tok, att, label, kv_pick, state, capture=False, check=False, graph=True):
        gc.collect(); torch.cuda.empty_cache()
        return build(model, tok, att, label, kv_pick, state, capture=capture, check=check, graph=graph, fast=False)
    EG.build = gb; EF.build = fb
