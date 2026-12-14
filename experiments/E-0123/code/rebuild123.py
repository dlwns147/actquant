"""E-0123 p2: out-of-engine replay harness (state rebuild at the first forced KV demotion).

Mechanism (decision, p2): the vLLM engine runs in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0) with async scheduling OFF, so between two
eng.step() calls no request is on the GPU. A request that reaches the trigger length is "paused" by the runner simply not calling eng.step()
until Harness.rebuild() returns. rebuild() is an eager, torch-level forward over the SAME W4 weights (a second copy loaded with transformers,
outside CUDA graphs, outside the engine):
  (a) window = the last WIN accepted tokens whose effect is in the state (positions T-WIN .. T-1, T = tokens in the cache),
  (b) token embeddings -> layer by layer; every GDN layer starts from zero recurrent state and zero conv history; every full-attention layer
      computes ONLY the queries of the window and attends over the request's own cache K / V (positions <= the query position, read-only,
      no KV write at all: the K / V rows of the window are the retained post-demotion ones),
  (c) the final fp32 state of each GDN layer is encoded ONCE with the plan's codec (FastStore.enc, as gdn_prefill_encode) into a staging buffer;
      the conv history (last 3 pre-activation columns) is kept next to it,
  (d) commit = copy staging -> the request's slots (codes / aux / PW queue cleared / conv) between two engine steps; the engine resumes.
Everything is processed in segments of SEG tokens (MLP, projections, GDN recurrence, attention queries), carrying the exact conv tail and
recurrent state between segments, so transient bytes do not scale with WIN.
Ledger: torch.cuda.max_memory_allocated delta over the call (activations, gathered K / V chunks, fp32 layer state, staging codes, conv tails)
= every transient buffer; the old state stays in the slot until commit (it is part of the request's fixed bytes).
Modes: prec 'bf16' (production) | 'fp32' (reference: matmuls in fp32 via on-the-fly weight casts, token-by-token fp32 recurrence, full softmax).
"""
import math, os, time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

WIN_DEFAULT, SEG_DEFAULT, KC = 512, 128, 512


# ---------------------------------------------------------------------------------------------------------------- model weights
def load_hf(path, dev):
    """-> (layers, embed, cfg) of the text model (second weight copy, bf16)."""
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)           # CPU first (no accelerate in the venv)
    base = getattr(m, 'model', m)
    lm = getattr(base, 'language_model', base)
    assert hasattr(lm, 'layers') and hasattr(lm, 'embed_tokens'), type(lm)
    cfg = lm.config
    lm = lm.to(dev).eval()
    del m, base
    import gc; gc.collect()
    return lm, cfg


def _lin(x, mod, prec):
    return F.linear(x, mod.weight) if prec == 'bf16' else F.linear(x.float(), mod.weight.float())


def rope_tab(cfg, dev):
    rp = cfg.rope_parameters; hd = cfg.head_dim; rot = int(hd * rp.get('partial_rotary_factor', 1.0))
    inv = 1.0 / (rp['rope_theta'] ** (torch.arange(0, rot, 2, dtype=torch.float, device=dev) / rot))
    return inv, rot


def apply_rope(x, pos, inv, rot):
    """x [T, H, D] (bf16 / fp32); neox-style rotate_half on the first `rot` dims (HF apply_rotary_pos_emb, text positions)."""
    fr = pos[:, None].float() * inv[None, :]; emb = torch.cat([fr, fr], -1)
    cos = emb.cos()[:, None, :].to(x.dtype); sin = emb.sin()[:, None, :].to(x.dtype)
    xr, xp = x[..., :rot], x[..., rot:]
    x1, x2 = xr[..., :rot // 2], xr[..., rot // 2:]
    return torch.cat([xr * cos + torch.cat([-x2, x1], -1) * sin, xp], -1)


# ---------------------------------------------------------------------------------------------------------------- kernels used for partial demotion
from vllm111r import _fq_group_rt                       # module-level so triton resolves it as a global jit function


@triton.jit
def _demote(Kc, Vc, BT, lo, hi, qmax, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, G: tl.constexpr, D: tl.constexpr):
    """groups [lo, hi) of the single block-table row BT[0] re-quantized at qmax (the first demotion width), per KV head (program_id 0)."""
    h = tl.program_id(0)
    rr = h * 0
    for g in range(lo, hi):
        _fq_group_rt(Kc, Vc, BT, rr, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qmax, G, D)


# ---------------------------------------------------------------------------------------------------------------- harness
class Harness:
    def __init__(self, llm, model_path, dev='cuda', win=WIN_DEFAULT, seg=SEG_DEFAULT, hg=8):
        import vllm111r as V
        self.V = V; self.dev = torch.device(dev); self.win, self.seg, self.hg = win, seg, hg      # hg = value heads per recurrence call (heads are independent: exact)
        self.lm, self.cfg = load_hf(model_path, dev)
        self.inv, self.rot = rope_tab(self.cfg, self.dev)
        self.types = list(self.cfg.layer_types); self.NL = len(self.types)
        self.last_gdn = max(i for i, t in enumerate(self.types) if t == 'linear_attention')
        self.llm = llm; core = llm.llm_engine.engine_core.engine_core
        self.sch = core.scheduler; self.vcfg = llm.llm_engine.vllm_config
        self.layers = {}                       # layer index -> module holding .kv_cache
        for name, mod in self.vcfg.compilation_config.static_forward_context.items():
            if '.layers.' not in name: continue
            i = int(name.split('.layers.')[1].split('.')[0]); self.layers[i] = (name, mod)
        self.group_of = {}
        for g, grp in enumerate(self.sch.kv_cache_config.kv_cache_groups):
            for ln in grp.layer_names:
                self.group_of[ln] = g
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
        self.conv_first = is_conv_state_dim_first()
        self._demote = None
        self.log = []

    # ---- cache access
    def _kv(self, i):
        name, mod = self.layers[i]; kc = mod.kv_cache
        if isinstance(kc, (list, tuple)) and torch.is_tensor(kc[0]) and kc[0].dim() >= 4 and len(kc) == 1: kc = kc[0]
        return name, kc

    def sid(self, rid):
        """engine request id (as returned in outputs) -> the scheduler's key ('<id>-<hex suffix>')."""
        reqs = self.sch.requests
        if rid in reqs: return rid
        c = [k for k in reqs if k.startswith(rid + '-')]
        assert len(c) == 1, (rid, c[:4]); return c[0]

    def describe(self, rid):
        """diagnostic dump of the scheduler's block ids for a request and the layer -> group map."""
        m = self.sch.kv_cache_manager; ids = m.get_block_ids(self.sid(rid))
        d = dict(mgr=type(m).__name__, n_groups=len(ids), lens=[len(x) for x in ids], heads=[x[:3] for x in ids],
                 group_sizes=[len(g.layer_names) for g in self.sch.kv_cache_config.kv_cache_groups],
                 group_first=[g.layer_names[:2] for g in self.sch.kv_cache_config.kv_cache_groups], group_spec=[str(g.kv_cache_specs)[:120] for g in self.sch.kv_cache_config.kv_cache_groups],
                 sample_group_of={i: self.group_of.get(self._kv(i)[0]) for i in (0, 1, 2, 3, 4, 31)}, req_keys=[k for k in list(self.sch.requests)[:6]])
        return d

    def slots(self, rid):
        """-> ({gdn layer index: slot}, {attn layer index: block id list}) for a running request."""
        ids = self.sch.kv_cache_manager.get_block_ids(self.sid(rid))
        gs, ab = {}, {}
        for i, t in enumerate(self.types):
            name, kc = self._kv(i); g = self.group_of[name]
            if t == 'linear_attention':
                if not ids[g]: raise RuntimeError(f'empty block ids for group {g} layer {i}: ' + str(self.describe(rid)))
                gs[i] = int(ids[g][-1] if os.environ.get('E123_SLOT_LAST') == '1' else ids[g][0])
            else: ab[i] = list(ids[g])
        return gs, ab

    def attn_views(self, i, nkv=4, D=256):
        name, kc = self._kv(i)
        impl = getattr(self.layers[i][1], 'impl', None)
        return self.V.kv_views(impl, kc, nkv, D)

    # ---- partial demotion (bytes funding): groups [0, k) of every attention layer at qmax
    def demote_groups(self, ab, k, bits=8):
        if k <= 0: return
        for i, blocks in ab.items():
            K, Vv = self.attn_views(i)
            bt = torch.tensor([blocks], dtype=torch.int32, device=self.dev)
            _demote[(K.shape[2],)](K, Vv, bt, 0, k, float(2 ** bits - 1), bt.stride(0), K.shape[1], K.stride(0), K.stride(1), K.stride(2),
                                        Vv.stride(0), Vv.stride(1), Vv.stride(2), G=self.V.KVG, D=K.shape[3], num_warps=8, enable_fp_fusion=False)

    # ---- replay pieces
    def _gather(self, K, Vv, blocks, k0, k1):
        bs = K.shape[1]; idx = torch.arange(k0, k1, device=self.dev); bt = torch.as_tensor(blocks, device=self.dev)
        b = bt[idx // bs]; o = idx % bs
        return K[b, o], Vv[b, o]                                     # [n, 4, 256]

    def _attn(self, layer, h, pos, i, blocks, prec):
        """window queries of one segment over the request's cache K / V (positions <= query position), online softmax in fp32."""
        at = layer.self_attn; T = h.shape[0]; hd = at.head_dim; nq = at.config.num_attention_heads; nkv = at.config.num_key_value_heads; rep = nq // nkv
        qg = _lin(h, at.q_proj, prec).view(T, nq, hd * 2); q, gate = qg[..., :hd], qg[..., hd:]
        q = at.q_norm(q); q = apply_rope(q, pos, self.inv, self.rot)
        K, Vv = self.attn_views(i, nkv, hd); scale = hd ** -0.5
        qf = q.float().view(T, nkv, rep, hd).permute(1, 2, 0, 3).reshape(nkv, rep * T, hd)       # [4, rep*T, hd]
        pq = pos.view(1, 1, T).expand(nkv, rep, T).reshape(nkv, rep * T)
        m = torch.full((nkv, rep * T), -float('inf'), device=self.dev); l = torch.zeros(nkv, rep * T, device=self.dev)
        acc = torch.zeros(nkv, rep * T, hd, device=self.dev)
        kend = int(pos[-1]) + 1
        for k0 in range(0, kend, KC):
            k1 = min(k0 + KC, kend); kc, vc = self._gather(K, Vv, blocks, k0, k1)
            s = torch.bmm(qf, kc.float().permute(1, 2, 0)) * scale                                 # [4, rep*T, n]
            kp = torch.arange(k0, k1, device=self.dev)
            s = s.masked_fill(kp[None, None, :] > pq[:, :, None], -float('inf'))
            mn = torch.maximum(m, s.amax(-1)); corr = torch.exp(m - mn); p = torch.exp(s - mn[..., None])
            l = l * corr + p.sum(-1); acc = acc * corr[..., None] + torch.bmm(p, vc.float().permute(1, 0, 2)); m = mn
        o = (acc / l[..., None]).view(nkv, rep, T, hd).permute(2, 0, 1, 3).reshape(T, nq * hd)
        o = o.to(h.dtype) if prec == 'bf16' else o
        o = o * torch.sigmoid(gate.reshape(T, -1).to(o.dtype))
        return _lin(o, at.o_proj, prec)

    def _gdn_seg(self, layer, h, tail, S, prec):
        """one segment of one GDN layer: h [T, hid]; tail [C, 3] previous pre-activation conv inputs; S [1, H, K, V] fp32 or None."""
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule
        ga = layer.linear_attn; T = h.shape[0]
        qkv = _lin(h, ga.in_proj_qkv, prec); z = _lin(h, ga.in_proj_z, prec); b = _lin(h, ga.in_proj_b, prec); a = _lin(h, ga.in_proj_a, prec)
        x = qkv.t().contiguous(); xin = torch.cat([tail.to(x.dtype), x], 1)                         # [C, 3 + T]
        new_tail = xin[:, -3:].clone()
        w = ga.conv1d.weight if prec == 'bf16' else ga.conv1d.weight.float()
        y = F.conv1d(xin[None], w, groups=xin.shape[0])[0]                                         # [C, T] (kernel 4, no padding)
        y = F.silu(y.float()).to(x.dtype if prec == 'bf16' else torch.float32).t().contiguous()    # [T, C]
        kd, vd = ga.key_dim, ga.value_dim
        q = y[:, :kd].view(1, T, -1, ga.head_k_dim); k = y[:, kd:2 * kd].view(1, T, -1, ga.head_k_dim); v = y[:, 2 * kd:].view(1, T, -1, ga.head_v_dim)
        beta = b.sigmoid()[None]; g = (-ga.A_log.float().exp() * F.softplus(a.float() + ga.dt_bias.float()))[None]
        fn = torch_chunk_gated_delta_rule if prec == 'bf16' else torch_recurrent_gated_delta_rule
        Hv = v.shape[2]; rep = Hv // q.shape[2]; hg = min(self.hg, Hv); os_, Ss = [], []
        for h0 in range(0, Hv, hg):                                                 # value heads [h0, h0 + hg) read key heads [h0 // rep, (h0 + hg) // rep)
            o_, S_ = fn(q[:, :, h0 // rep:(h0 + hg) // rep], k[:, :, h0 // rep:(h0 + hg) // rep], v[:, :, h0:h0 + hg], g=g[:, :, h0:h0 + hg], beta=beta[:, :, h0:h0 + hg],
                        initial_state=None if S is None else S[:, h0:h0 + hg], output_final_state=True, use_qk_l2norm_in_kernel=True)
            os_.append(o_); Ss.append(S_)
        o = torch.cat(os_, 2); S = torch.cat(Ss, 1)
        o = ga.norm(o.reshape(-1, ga.head_v_dim), z.reshape(-1, ga.head_v_dim)).reshape(T, -1)
        return _lin(o, ga.out_proj, prec), new_tail, S

    def _mlp(self, layer, h, prec):
        m = layer.mlp
        if prec == 'bf16': return m.down_proj(m.act_fn(m.gate_proj(h)) * m.up_proj(h))
        return F.linear(F.silu(F.linear(h, m.gate_proj.weight.float())) * F.linear(h, m.up_proj.weight.float()), m.down_proj.weight.float())

    @torch.no_grad()
    def replay(self, ids, T, ab, prec='bf16', keep_fp32=False, encode=True):
        """ids: token ids of positions 0..T-1 (list); ab: attention layer -> block ids. -> dict(states (staging), conv tails, fp32 states?, ledger)."""
        V = self.V; win = min(self.win, T); p0 = T - win; dev = self.dev
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated(); t0 = time.time()
        ids_t = torch.tensor(ids[p0:T], dtype=torch.long, device=dev)
        x = self.lm.embed_tokens(ids_t)
        if prec != 'bf16': x = x.float()
        pos_all = torch.arange(p0, T, device=dev)
        stage, tails, fp = {}, {}, {}
        segs = [(s, min(s + self.seg, win)) for s in range(0, win, self.seg)]
        for i in range(self.NL):
            layer = self.lm.layers[i]; gdn = self.types[i] == 'linear_attention'
            if i > self.last_gdn: break
            out = torch.empty_like(x)
            if gdn:
                C = layer.linear_attn.conv_dim; tail = torch.zeros(C, 3, dtype=x.dtype, device=dev); S = None
            for (a_, b_) in segs:
                h = x[a_:b_]; hn = layer.input_layernorm(h)
                if gdn: mix, tail, S = self._gdn_seg(layer, hn, tail, S, prec)
                else: mix = self._attn(layer, hn, pos_all[a_:b_], i, ab[i], prec)
                h = h + mix.to(h.dtype)
                if not (gdn and i == self.last_gdn):
                    h = h + self._mlp(layer, layer.post_attention_layernorm(h), prec).to(h.dtype)
                out[a_:b_] = h
            x = out
            if gdn:
                j = i - i // 4; tails[j] = tail.to(torch.bfloat16)
                if keep_fp32: fp[j] = S[0].clone()                                    # [H, K, V] fp32
                if encode: stage[j] = self.encode(S[0], j)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        return dict(stage=stage, tails=tails, fp32=fp, peak_bytes=int(peak), sec=time.time() - t0, win=win, p0=p0)

    def encode(self, S, j):
        """fp32 state [H, K, V] -> staging dict(codes, aux) with the plan's codec (= vllm111r.gdn_prefill_encode with a given source)."""
        V = self.V; st = V.ST['store']; assert st is not None and st.kind != 'BF16'
        x = S[None].contiguous(); d = st.d[j]
        sub = dict(codes=torch.zeros(1, *d['codes'].shape[1:], dtype=d['codes'].dtype, device=x.device),
                   aux=torch.zeros(1, *d['aux'].shape[1:], dtype=d['aux'].dtype, device=x.device))
        st.SF.FastStore.enc(V._EncSelf(st, j), j, sub, x, x)
        return sub

    # ---- commit
    def conv_view(self, i):
        name, mod = self.layers[i]; c = mod.kv_cache[0]
        return c if self.conv_first else c.transpose(-1, -2)

    @torch.inference_mode()
    def commit(self, rep, gs):
        """the engine's cache tensors are inference tensors: in-place writes need inference mode."""
        V = self.V; st = V.ST['store']
        for j, sub in rep['stage'].items():
            i = j + j // 3; slot = gs[i]; d = st.d[j]
            for n in ('codes', 'aux'): d[n][slot] = sub[n][0]
            for n in ('qp', 'qps', 'qv', 'qvs'):
                if n in d: d[n][slot] = 0
        for j, tl_ in rep['tails'].items():
            i = j + j // 3; self.conv_view(i)[gs[i]] = tl_.to(self.conv_view(i).dtype)
        torch.cuda.synchronize()

    # ---- decision helpers (ledger)
    def plan_demotion(self, sch, T, transient_bytes):
        """smallest k (oldest g128 groups, 16 -> 8 b) such that the ledger with k groups at 8 b plus the transient <= M.
        sch = sched121.Sched (PK); ledger = kv(16, T) bytes + fixed + QRING; each demoted group saves 128 * (32768 - per_tok[8]) bytes."""
        import sched121 as S
        L = sch.L; save = 128 * (32768 - L.PT[8]); base = L.kv(16, T) + sch.fixed + S.QRING + S.STAGE
        ngroups = max(T // 128 - 2, 0)                                                     # groups the stage change would code (g < s // G - 1)
        for k in range(0, ngroups + 1):
            if base - k * save + transient_bytes <= sch.M: return dict(k=k, ok=True, base=base, save_per_group=save, ledger_peak=base - k * save + transient_bytes, ngroups=ngroups)
        return dict(k=ngroups, ok=False, base=base, save_per_group=save, ledger_peak=base - ngroups * save + transient_bytes, ngroups=ngroups)
