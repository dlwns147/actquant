"""E-0093 step 7: batch-invariant hybrid engine (Qwen3.5: 8 gated full-attention + Gated DeltaNet layers).

The hybrid equivalent of engine93's (c). Files used by running jobs (hybrid90.py, e61, statequant, search_tf5) are not edited;
the HF model is driven from outside:
 * FIXED ROW COUNT. Decode always runs the HF model on exactly MF = 32 slot rows (dummy rows where no item sits); B > 32 runs
   as independent 32-slot slices, each with its own cache. Every GEMM / RMSNorm / gated norm / conv1d update / recurrent
   gated-delta step / lm_head / sampler sees one shape whatever B is, and each of these ops is row-local, so a row's result
   cannot depend on B, its slot or the other rows.
 * Recurrent layers: state and conv state per slot row (B=32 tensors in the HF linear-attention cache layers); the decode
   step is the model's own per-row kernel on the fixed 32-row shape (fixed reduction order); prefill per row at batch 1.
 * Full-attention layers (8): K / V in slot buffers (32, nkv, Tmax, D) at the row's OWN positions (no padding exists);
   the decode attention is engine93's own-length Triton split-KV kernel (chunks at fixed absolute positions of the row's
   own length, fp32 dots, sequential combine). CPU (no Triton): an fp32 per-row reference with the same property.
 * KIVI (e61 rule, KV_G = 32 groups, last KV_R = 32 tokens BF16): fake quantization per row in own positions at shape
   (1, h, n, d) after every forward call (Sess93 rule with pads = 0); PACE counter per row = the row's own token count
   (statequant.set_positions before every decode call). PACE48 / W4 come from arms68's ArmRuntime 'a4' as in hybrid90.
 * Prefill: each item alone at batch 1 through the normal HF path (sdpa), then its cache rows are copied into its slot.
Modes: kvb = None (BF16 KV) or {layer: bits} for K and V (uniform arms kv2 / kv3 / kv4)."""
import copy, os, re, time
import torch
import torch.nn.functional as F

MF = int(os.environ.get('E93_MF', 32))
CH, BN = 512, 32
DEV_TRITON = torch.cuda.is_available() and os.environ.get('E93H_NOTRITON') != '1'

if DEV_TRITON:    # engine93's kernels, verbatim (exec of the kernel section; engine93 itself imports the dense stack)
    import triton, triton.language as tl
    _src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'engine93.py')).read()
    _a = _src.index('@triton.jit'); _b = _src.index('def attn_decode_packed')
    _ns = dict(torch=torch, triton=triton, tl=tl, CH=CH, BN=BN, __name__='engine93_kernels')
    exec(compile(_src[_a:_b], 'engine93.py[kernels]', 'exec'), _ns)
    attn_decode = _ns['attn_decode']


def attn_ref(q, lens, K, V, scale):
    """CPU / reference: q (A, H, D); lens (A,) = number of valid keys per row; fp32 per row."""
    A, H, D = q.shape; nkv = K.shape[1]; G = H // nkv; out = torch.empty(A, H, D, dtype=torch.float32)
    for r in range(A):
        n = int(lens[r]); k = K[r, :, :n].float().repeat_interleave(G, 0); v = V[r, :, :n].float().repeat_interleave(G, 0)
        s = torch.einsum('hd,hnd->hn', q[r].float(), k) * scale
        out[r] = torch.einsum('hn,hnd->hd', torch.softmax(s, -1), v)
    return out


class _State:
    active = None     # the engine currently decoding (attention routing)


class SlotLayer:
    """Full-attention cache layer of one 32-slot slice: own-position K / V buffers."""
    is_sliding = False; is_compileable = False

    def __init__(s, K, V):
        s.keys, s.values, s.is_initialized, s.lens = K, V, True, None

    def update(s, k, v, *a, **kw):
        ar = torch.arange(k.shape[0], device=k.device)
        s.keys[ar, :, s.lens] = k[:, :, 0]; s.values[ar, :, s.lens] = v[:, :, 0]
        return s.keys, s.values

    def get_seq_length(s, *a, **kw): return 0
    def get_mask_sizes(s, *a, **kw): return 0, 0


def _install_attention():
    """Route 1-token decode attention of the active engine to the own-length kernel; everything else stays sdpa."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if getattr(ALL_ATTENTION_FUNCTIONS, '_e93h', False): return
    sdpa = ALL_ATTENTION_FUNCTIONS['sdpa']

    def fn(module, q, k, v, mask, scaling=None, **kw):
        e = _State.active
        if e is None or q.shape[2] != 1:
            return sdpa(module, q, k, v, mask, scaling=scaling, **kw)
        A, H, _, D = q.shape; lens = e._cur_lens + 1          # keys [0, own position]
        qq = q[:, :, 0].contiguous()
        if DEV_TRITON and q.is_cuda:
            assert abs(scaling - D ** -0.5) < 1e-12
            o = attn_decode(qq, lens.to(torch.int32), k, v, e.nch, nkv=k.shape[1], G=H // k.shape[1])
        else:
            o = attn_ref(qq.cpu(), lens.cpu(), k.cpu(), v.cpu(), scaling).to(q.device)
        return o.to(q.dtype).unsqueeze(1), None                 # (A, 1, H, D) as sdpa_attention_forward returns
    ALL_ATTENTION_FUNCTIONS['sdpa'] = fn; ALL_ATTENTION_FUNCTIONS._e93h = True


class Slice:
    """32 slot rows with their caches."""

    def __init__(s, eng, Tmax):
        import arms as A
        s.e = eng; s.cache = A.make_cache(eng.model); s.lens = torch.zeros(MF, dtype=torch.long); s.done = {}
        s.items = [None] * MF; s.lin_init = False
        for i in eng.att:
            z = torch.zeros(MF, eng.nkv, Tmax, eng.hd, dtype=torch.bfloat16, device=eng.dev)
            s.cache.layers[i] = SlotLayer(z, z.clone())

    def join(s, r, c1, L):
        """Copy a batch-1 prefill cache (length L) into slot r."""
        for i in s.e.att:
            s.cache.layers[i].keys[r].zero_(); s.cache.layers[i].values[r].zero_()
            s.cache.layers[i].keys[r, :, :L] = c1.layers[i].keys[0]; s.cache.layers[i].values[r, :, :L] = c1.layers[i].values[0]
        for i in s.e.rec:
            src = c1.layers[i]
            if not s.lin_init:
                dst = copy.copy(src)
                for name in ('conv_states', 'recurrent_states'):
                    d = dict(getattr(src, name))
                    for k, x in d.items():
                        if torch.is_tensor(x): d[k] = torch.zeros((MF,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
                    setattr(dst, name, d)
                for name, x in list(vars(src).items()):     # any other per-layer tensor / dict state: own copy
                    if name in ('conv_states', 'recurrent_states'): continue
                    if torch.is_tensor(x): setattr(dst, name, x.clone())
                    elif isinstance(x, dict): setattr(dst, name, dict(x))
                s.cache.layers[i] = dst
            dst = s.cache.layers[i]
            for name in ('conv_states', 'recurrent_states'):
                for k, x in getattr(src, name).items():
                    if torch.is_tensor(x): getattr(dst, name)[k][r].copy_(x[0])
        s.lin_init = True
        s.lens[r] = L; s.done[r] = s.e._kq_done_after_prefill(L)


class Engine:
    def __init__(s, model, kvb=None, pace_on=False):
        s.model, s.kvb, s.pace_on = model, kvb, pace_on
        tc = model.config.get_text_config() if hasattr(model.config, 'get_text_config') else model.config
        s.att = [i for i, t in enumerate(tc.layer_types) if t == 'full_attention']; s.rec = [i for i, t in enumerate(tc.layer_types) if t != 'full_attention']
        s.nkv, s.hd = tc.num_key_value_heads, tc.head_dim; s.dev = next(model.parameters()).device
        s.pad_id = 0; s._cur_lens = None
        _install_attention()

    # ---- KIVI fake quantization (e61 rule) per row in own positions
    def _target(s, n):
        from e61 import KV_G, KV_R
        return ((n - KV_R) // KV_G) * KV_G if n > KV_R else 0

    def _kq_done_after_prefill(s, L):
        return s._target(L) if s.kvb else 0

    def _quant_rows(s, layers_get, rows_n, done):
        """layers_get(i) -> (K, V); rows_n: {row: length}; done: {row: done} (updated)."""
        if not s.kvb: return
        from e61 import KV_G, fq_masked, fq_asym
        for r, n in rows_n.items():
            t = s._target(n); d0 = done.get(r, 0)
            if t <= d0: continue
            for i in s.att:
                K, V = layers_get(i)
                K[r:r + 1, :, d0:t] = fq_masked(K[r:r + 1, :, d0:t], s.kvb[i], KV_G, -2, None)
                V[r:r + 1, :, d0:t] = fq_asym(V[r:r + 1, :, d0:t], s.kvb[i], KV_G, -1)
            done[r] = t

    # ---- batch-1 prefill (normal HF path, sdpa)
    @torch.no_grad()
    def prefill(s, ids):
        import arms as A
        c1 = A.make_cache(s.model); x = torch.tensor([ids], device=s.dev)
        _State.active = None
        out = s.model(input_ids=x, past_key_values=c1, use_cache=True, logits_to_keep=1)
        lg = out.logits[0, -1].float()
        L = len(ids)
        s._quant_rows(lambda i: (c1.layers[i].keys, c1.layers[i].values), {0: L}, {})
        return c1, lg

    @torch.no_grad()
    def step(s, sl, toks):
        """One decode call on all 32 slots of slice sl; toks (32,) long (dummy rows: pad). Returns logits (32, V) fp32."""
        lens = sl.lens.to(s.dev)
        for i in s.att: sl.cache.layers[i].lens = lens
        if s.pace_on:
            import statequant.patch as SP
            SP.set_positions(s.model, sl.lens)
        s._cur_lens = lens; _State.active = s; s.nch = max(1, (sl.cache.layers[s.att[0]].keys.shape[2] + CH - 1) // CH)
        try:
            out = s.model(input_ids=toks.view(MF, 1).to(s.dev), position_ids=lens.view(MF, 1), past_key_values=sl.cache, use_cache=True,
                          attention_mask={'full_attention': None, 'linear_attention': None}, logits_to_keep=1)
        finally:
            _State.active = None
        lg = out.logits[:, -1].float()
        act = [r for r in range(MF) if sl.items[r] is not None]
        for r in act: sl.lens[r] += 1
        s._quant_rows(lambda i: (sl.cache.layers[i].keys, sl.cache.layers[i].values), {r: int(sl.lens[r]) for r in act}, sl.done)
        return lg

    # ---- continuous batching driver
    def run(s, items, B, Tmax, choose, on_step=None, on_done=None, log=None):
        """items: list of dict(ids=[...], cap=int, key=any, force=optional list of tokens). choose(lg_row, item, n) -> token.
        Up to B items resident (ceil(B/32) slices of 32 slots); a finished item's slot is refilled with the next item."""
        nsl = (B + MF - 1) // MF; caps = [min(MF, B - k * MF) for k in range(nsl)]
        sls = [Slice(s, Tmax) for _ in range(nsl)]; q = list(items); nxt = {}; t0 = time.time(); steps = 0

        def admit(sl, r):
            it = q.pop(0); c1, lg = s.prefill(it['ids']); sl.join(r, c1, len(it['ids'])); del c1
            it['_gen'] = []; sl.items[r] = it; tok = choose(lg, it, 0)
            if on_step: on_step(it, 0, lg, tok)
            it['_gen'].append(tok); nxt[(id(sl), r)] = tok
            if len(it['_gen']) >= it['cap'] or tok in it.get('stops', ()): fin(sl, r)

        def fin(sl, r):
            it = sl.items[r]; sl.items[r] = None; sl.lens[r] = 0; sl.done.pop(r, None); nxt.pop((id(sl), r), None)
            if on_done: on_done(it)

        for k, sl in enumerate(sls):
            for r in range(caps[k]):
                if q: admit(sl, r)
        while any(it is not None for sl in sls for it in sl.items):
            for k, sl in enumerate(sls):
                if all(it is None for it in sl.items): continue
                toks = torch.full((MF,), s.pad_id, dtype=torch.long)
                for r in range(MF):
                    if sl.items[r] is not None: toks[r] = nxt[(id(sl), r)]
                lg = s.step(sl, toks); steps += 1
                for r in range(MF):
                    it = sl.items[r]
                    if it is None: continue
                    n = len(it['_gen']); tok = choose(lg[r], it, n)
                    if on_step: on_step(it, n, lg[r], tok)
                    it['_gen'].append(tok); nxt[(id(sl), r)] = tok
                    if len(it['_gen']) >= it['cap'] or tok in it.get('stops', ()): fin(sl, r)
                for r in range(caps[k]):
                    if sl.items[r] is None and q: admit(sl, r)
            if log and steps % 500 == 0: log(f'[e93h] calls {steps} {time.time() - t0:.0f}s')
        return dict(calls=steps, wall=time.time() - t0)


def greedy(lg, it, n):
    if it.get('force') is not None and n < len(it['force']): return int(it['force'][n])
    return int(torch.argmax(lg))
