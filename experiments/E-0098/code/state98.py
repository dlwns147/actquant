"""E-0098 exec_3: teacher-forced log-probs with a recurrent-STATE codec + a KV configuration, several (trace, config) rows in one pass. State rows S1-S4.
Semantics of E-0096 code/p5/tf5.py (decode-stepped codec): the prompt [0, L) runs the chunk kernel with the codec's prefill schedule, every later position is ONE recurrent-rule call with the codec's decode schedule
(PACE48: int8 k/v, round every 256 prompt / 8 decode positions; GGA@44: round at prompt end + every token; GGA+PW: PureWrite queue; HybridQuant: RTN group 128 at prompt end + every token, error feedback = fp32 residual).
Layout: one whole-sequence forward over right-padded rows. Attention = score98.spec_attn per row at the row's own length (the A-row KV path); every Linear / Conv1d runs per row at the row's own shape;
the prompt prefill runs per row; ONLY the token-by-token state recurrence (the expensive Python loop: layers x tokens) is batched over rows.
state: 'fp32' (no codec, no stepping: chunk kernel over the whole sequence per row = score98.lp_pass_cfg) | 'fp32_stepped' (no codec, decode stepped: the path floor) | 'S1_PACE48' | 'S2_GGA_PW' | 'S3_GGA44' | 'HQ' (row['hq'] = (bits, ef); rows may differ).
Row: dict(ids=[prompt + generated], L=prompt length, specs={attention layer_idx: score98 spec} ({} = fp KV), hq=(bits, ef))."""
import contextlib, os, sys, time
import torch
import torch.nn as nn
import score98 as S8

E67 = '/SSD/actquant_rloop/work/rloop/experiments/E-0067'
STATS = dict(layer_steps=0, step_s=0.0)
_B = dict(rows=None)
_installed = False

def make_method(state, model=None, tok=None, plan=None):
    """-> the statequant method of the state row (None for fp32 / HQ). PACE48 is calibrated on `model` (E-0096: wikitext on the W4 model); GGA uses the frozen E-0067 plan."""
    if state == 'S1_PACE48':
        import arms68 as R
        return R.calibrate_pace(model, tok)[0]
    if state in ('S2_GGA_PW', 'S3_GGA44'):
        if E67 + '/code' not in sys.path: sys.path.insert(0, E67 + '/code')
        import statecodecs as C
        m, base = C.make_arm('gga+pw-rtn' if state == 'S2_GGA_PW' else 'gga-rtn', plan or E67 + '/results/gga_plan.pt')
        base.measure_at = -1                                    # no byte-packing self-measurement inside the scorer
        return m
    assert state in ('fp32', 'fp32_stepped', 'HQ'), state
    return None

def _install_attention():
    global _installed
    if _installed: return
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    S8._install(); prev = ALL_ATTENTION_FUNCTIONS['sdpa']
    def fn(module, q, k, v, mask, scaling=None, **kw):
        rows = _B['rows']
        if rows is None: return prev(module, q, k, v, mask, scaling=scaling, **kw)
        assert mask is None and q.shape[0] == len(rows)
        out = None
        for b, r in enumerate(rows):
            T = len(r['ids']); a = (q[b:b + 1, :, :T], k[b:b + 1, :, :T], v[b:b + 1, :, :T]); sp = r['specs'].get(module.layer_idx)
            o = S8.spec_attn(*a, scaling, sp, r['L']) if sp is not None else prev(module, *a, None, scaling=scaling, **kw)[0]
            if out is None: out = o.new_zeros(len(rows), q.shape[2], *o.shape[2:])
            out[b, :T] = o[0]
        return out, None
    ALL_ATTENTION_FUNCTIONS['sdpa'] = fn; _installed = True

@contextlib.contextmanager
def _per_row_modules(model, lens):
    """Linear / MLP modules and the GDN causal conv (a functional call) on a batched sequence -> one call per row at the row's own length (the single-trace shapes)."""
    B, Tm = len(lens), max(lens)
    mods = [m for m in model.modules() if isinstance(m, nn.Linear) or type(m).__name__.endswith('MLP')]      # the MLP as one module: its wide intermediate exists for one row at a time
    gdn = _gdn_module(model); conv0 = gdn.causal_conv1d_forward
    def conv(conv1d, x, cache, *a, **kw):                      # x [B, channels, T]
        assert cache is None and x.shape[0] == B and x.shape[2] == Tm
        out = None
        for b, T in enumerate(lens):
            o = conv0(conv1d, x[b:b + 1, :, :T], cache, *a, **kw)
            if out is None: out = o.new_zeros(B, o.shape[1], Tm)
            out[b, :, :T] = o[0]
        return out
    def wrap(m):
        f = type(m).forward
        def fwd(x):
            if x.dim() != 3 or x.shape[0] != B or x.shape[1] != Tm: return f(m, x)
            out = None
            for b, T in enumerate(lens):
                o = f(m, x[b:b + 1, :T])
                if out is None: out = o.new_zeros(B, Tm, o.shape[2])
                out[b, :T] = o[0]
            return out
        return fwd
    try:
        for m in mods: m.forward = wrap(m)
        gdn.causal_conv1d_forward = conv
        yield
    finally:
        gdn.causal_conv1d_forward = conv0
        for m in mods: m.__dict__.pop('forward', None)

def _gdn_module(model):
    return sys.modules[next(m for m in model.modules() if type(m).__name__.endswith('GatedDeltaNet')).__class__.__module__]

def _hq_store(S, r, hq):
    """HybridQuant state store, rows may carry different (bits, ef): x = S + r (ef rows), q = Q(x), r = x - q."""
    from hybridquant.quant import QuantSpec, fake_quant
    out = S.clone()
    for key in sorted(set(hq)):
        bits, ef = key; idx = [b for b, h in enumerate(hq) if h == key]
        x = S[idx]
        if ef: x = (x.float() + r[idx]).to(S.dtype)
        q = fake_quant(x, QuantSpec(bits, 128)); out[idx] = q
        if ef: r[idx] = x.float() - q.float()      # r: zeros at the first (prompt-end) store
    return out

@contextlib.contextmanager
def _stepped(model, rows, state, method):
    """Replace the modeling module's chunk op (what a no-cache forward calls) by: per-row prefill ('fp32': per-row whole sequence, done), then a batched token loop through the (statequant-wrapped) recurrent op."""
    mod = _gdn_module(model)
    lens = [len(r['ids']) for r in rows]; plens = [r['L'] for r in rows]; B = len(rows); assert min(plens) >= 2 and all(T > L for T, L in zip(lens, plens))
    hq = [tuple(r['hq']) for r in rows] if state == 'HQ' else None
    if method is not None:
        import statequant as sq
        ctx = sq.apply(model, method)
    else: ctx = contextlib.nullcontext()
    with ctx:
        wchunk, wrec = mod.torch_chunk_gated_delta_rule, mod.torch_recurrent_gated_delta_rule
        pw = method is not None and type(method).__name__ == 'PureWrite'
        def driver(query, key, value, g=None, beta=None, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, cu_seqlens=None, **kw):
            assert initial_state is None and cu_seqlens is None and query.shape[0] == B
            inp = dict(query=query, key=key, value=value, g=g, beta=beta)
            def call(op, x, S):
                return op(x['query'], x['key'], x['value'], g=x['g'], beta=x['beta'], initial_state=S, output_final_state=True, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
            if method is not None:
                import statequant.patch as SP
                li = SP._LAYER.get()
            out, states, olds = None, [], []
            for b, L in enumerate(lens if state == 'fp32' else plens):      # prompt (fp32: the whole sequence): each row alone, chunk kernel
                o, S = call(wchunk, {n: x[b:b + 1, :L] for n, x in inp.items()}, None)
                if out is None: out = o.new_zeros(B, query.shape[1], *o.shape[2:])
                out[b, :L] = o[0]; states.append(S)
                if pw: olds.append(method.layers[li]['O'])
            if state == 'fp32': return out, None
            S = torch.cat(states, 0)
            if method is not None: model._statequant_positions[0][li] = torch.tensor(plens, dtype=torch.long)
            if pw: method.layers[li] = dict(O=torch.cat(olds, 0), Q=[], R=[])
            res = None
            if hq is not None:
                res = torch.zeros(S.shape, dtype=torch.float32, device=S.device); S = _hq_store(S, res, hq)      # prompt-end store, residual starts at 0
            Td = max(T - L for T, L in zip(lens, plens)); dec = {n: x.new_zeros(B, Td, *x.shape[2:]) for n, x in inp.items()}
            for n, x in inp.items():
                for b, (T, L) in enumerate(zip(lens, plens)): dec[n][b, :T - L] = x[b, L:T]
            od = out.new_zeros(B, Td, *out.shape[2:]); t0 = time.time()
            for t in range(Td):                                    # decode: one call per token, all rows
                o, S = call(wrec, {n: x[:, t:t + 1] for n, x in dec.items()}, S)
                od[:, t] = o[:, 0]
                if hq is not None: S = _hq_store(S, res, hq)
            STATS['layer_steps'] += Td; STATS['step_s'] += time.time() - t0
            for b, (T, L) in enumerate(zip(lens, plens)): out[b, L:T] = od[b, :T - L]
            return out, None
        mod.torch_chunk_gated_delta_rule = driver
        try: yield
        finally: mod.torch_chunk_gated_delta_rule = wchunk

@torch.no_grad()
def lp_batch(model, rows, state='fp32', method=None, CH=1024):
    """-> [log p(generated token) of row r, float64 cpu, positions L-1 .. T-2]."""
    _install_attention()
    assert (method is not None) == (state in ('S1_PACE48', 'S2_GGA_PW', 'S3_GGA44')), state
    lens = [len(r['ids']) for r in rows]; dev = next(model.parameters()).device
    x = torch.zeros(len(rows), max(lens), dtype=torch.long, device=dev)
    for b, r in enumerate(rows): x[b, :lens[b]] = torch.tensor(r['ids'], device=dev)
    _B['rows'] = rows
    try:
        with _per_row_modules(model.model, lens), _stepped(model, rows, state, method):
            h = model.model(input_ids=x, use_cache=False).last_hidden_state
    finally: _B['rows'] = None
    out = []
    for b, r in enumerate(rows):
        T, L = lens[b], r['L']; tgt = torch.tensor(r['ids'][L:], device=dev); hs = h[b, L - 1:T - 1]; lp = []
        for c0 in range(0, hs.shape[0], CH):
            lg = model.lm_head(hs[c0:c0 + CH]).float(); lp.append(torch.log_softmax(lg, -1).gather(1, tgt[c0:c0 + CH, None])[:, 0])
        out.append(torch.cat(lp).double().cpu())
    return out

def batches(rows, batch_rows):
    """index groups, longest first (rows of similar length share a token loop)."""
    order = sorted(range(len(rows)), key=lambda i: (-(len(rows[i]['ids']) - rows[i]['L']), i))
    return [order[i:i + batch_rows] for i in range(0, len(order), batch_rows)]

# ---- KV pairings: the picks of rows.json -> score98 specs of one trace (the same constructions as freeze98's A rows)
def kv_specs(name, pick, att, L):
    n = len(att); g = lambda d, j: d[j] if j in d else d[str(j)]
    if name in ('U3', 'A2'):
        K, V = ([3] * n, [3] * n) if name == 'U3' else (pick['K'], pick['V'])
        return S8.specs_static(att, K, V)
    if name == 'U2': return S8.specs_static(att, [2] * n, [2] * n)
    if name == 'A3':
        sch = [g(pick['schedule'], j) for j in range(n)]
        return S8.specs_chain(att, [[w for w, _ in s] for s in sch], [[u for _, u in s[:-1]] for s in sch])
    if name == 'A3p': return {att[j]: (dict(kind='static', bk=4, bv=4) if pick['F'][j] == 4 else dict(kind='chain', ws=[4, 2], until=[L + pick['s']])) for j in range(n)}
    if name == 'A4': return S8.specs_chain(att, [[4, 2]] * n, [[L + pick['s']]] * n)
    if name == 'A5': return {att[j]: dict(kind='keepma', bk=pick['layer_bits'][j], bv=pick['layer_bits'][j], kper=pick['k_per_group128']) for j in range(n)}
    if name == 'A6': return {att[j]: dict(kind='seal', K=pick['K'], V=pick['V']) for j in range(n)}
    raise ValueError(name)
