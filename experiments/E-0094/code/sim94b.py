"""E-0094 exec_2: sim94 updated to the engine93sp3 fake rule (experiments/E-0093/code/fake93k3.py = fake93k rule (a) + DeferMask;
PI decisions Q-031, Q-032). Everything else as sim94 (one parallel forward per (component, trace); the quantized layer's attention
reads quantized or raw K / V per query with the decode thresholds):
 - prompt queries (p < n) see raw K / V; a decode query at p >= n sees K quantized for j < (p // R) * R and V quantized for
   j < p - R (unchanged; fake93k3 quantizes K group [a, a + R) after the step that writes a + R - 1, V position p - R after step p).
 - masks m (ThinK, per KV head): decided at the row's first K-group quantization, from the SAME forward and pruner code as
   DeferMask (_fwd: HF forward with the KIVI cache at residual_length 1e9, q_norm hook outputs + RoPE as queries):
     n >= R: forward over the prompt, old part K[:n - R] (n > R) or K[:n] (n == R);
     n <  R: forward over the first R ids of prompt + trace (the decode step that feeds token R re-runs them), old part K[:R].
   No mask (all ones) when the option's prune dim is 0.
 - quantized K (fake93k._fk): j < fk = ceil(SINK / kg) * kg: m * K; j >= fk: scatter_kept(deq(Q(gather(K, kept) @ Hk)) @ Hk^T),
   Hk = block Hadamard over the Dk kept channels (engine93sp2.bhad), per-channel groups of kg tokens; pruned channels 0.
 - quantized V (fake93k._fv): j < SINK: m * V; j >= SINK: scatter_kept(deq(Q(gather(V, kept) @ Hv)) @ Hv^T), per-token groups of
   vg over the Dv kept rotated channels, last group partial.
SINK = 8, R = 128 (engine85). The arithmetic of _fk / _fv is fake93k's, applied to the whole quantized range at once (the same
groups; GEMM row shapes differ from the engine's per-block calls)."""
import torch
import engine93sp2 as SP2
from engine93x import quant_codes
from sim94 import Sim as Sim0, R
SINK = 8


class Sim(Sim0):
    def __init__(s, model, KC, qchunk=1024, hchunk=2048):
        super().__init__(model, KC, None, qchunk, hchunk)
        import model.tf5.convert as CV
        s.CV = CV; s.kc = model.config.kivi_config; assert bool(getattr(s.kc, 'enable_think', False)), 'think must be on'
        s.H = {}

    def bh(s, d):
        if d not in s.H: s.H[d] = SP2.bhad(d, dtype=torch.bfloat16)
        return s.H[d]

    # ---------------------------------------------------------------- masks (DeferMask._fwd / _set_masks, one row)
    @torch.no_grad()
    def mask_src(s, ids_all, n):
        """forward over ids[:n] (n >= R) or ids[:R] (n < R); returns per layer (kold, vold, q) for the pruners."""
        N = n if n >= R else R; ids = [int(t) for t in ids_all[:N]]; assert len(ids) == N
        kc = s.kc; keep = (kc.residual_length, kc.enable_think); qs = {}
        hk = [lay.self_attn.q_norm.register_forward_hook(lambda m_, i_, o_, l=l: qs.__setitem__(l, o_)) for l, lay in enumerate(s.layers)]
        kc.residual_length = 10 ** 9
        try:
            c = s.CV.make_kivi_cache(s.m.config)
            s.m(torch.tensor([ids], device='cuda'), cache=c, use_cache=True, logits_to_keep=1)
        finally:
            kc.residual_length, kc.enable_think = keep
            for h in hk: h.remove()
        cat = lambda a, b: a if b is None else (b if a is None else torch.cat([a, b], 2))
        no = N - R if N > R else N
        dm = torch.zeros(1, 1, device='cuda', dtype=torch.bfloat16); cos, sin = s.m.model.rotary_emb(dm, torch.arange(N, device='cuda')[None])
        out = []
        for l in range(s.nl):
            k = cat(c.key_states_quant_trans_cache[l], c.key_states_full_cache[l]); v = cat(c.value_states_quant_cache[l], c.value_states_full_cache[l])
            assert c.key_states_quant_trans_cache[l] is None and c.value_states_quant_cache[l] is None and k.shape[2] == N
            q = qs[l].transpose(1, 2); q, _ = s.rope(q, k, cos, sin)
            out.append((k[:, :, :no].clone(), v[:, :, :no].clone(), q.clone()))
        del c
        return out

    def mask(s, src, l, part, pd):
        if pd == 0: return torch.ones(8, 128, device='cuda', dtype=torch.bfloat16)
        kold, vold, q = src[l]
        if part == 'k': return s.KC._think_key_pruner_query_driven(kold, q, pruning_dim=pd)[1][0].to(torch.bfloat16)
        return s.KC._think_value_pruner_attention_driven(vold, q, kold, pruning_dim=pd)[1][0].to(torch.bfloat16)

    # ---------------------------------------------------------------- rule (a) quantize-dequantize (fake93k._fk / _fv)
    def _kept(s, M):
        return torch.stack([torch.nonzero(M[h]).flatten() for h in range(8)])

    def fk(s, x, M, b, g):
        idx = s._kept(M); dk = idx.shape[1]; H = s.bh(dk); L = x.shape[1]
        xr = torch.gather(x, -1, idx[:, None, :].expand(8, L, dk)) @ H
        q, sc, mn = quant_codes(xr.transpose(1, 2)[None].contiguous(), g, b)
        d = SP2.deq_t(q, sc.repeat_interleave(g, -1), mn.repeat_interleave(g, -1))[0].transpose(1, 2) @ H.T
        return torch.zeros_like(x).scatter_(-1, idx[:, None, :].expand(8, L, dk), d)

    def fv(s, x, M, b, g):
        idx = s._kept(M); dv = idx.shape[1]; H = s.bh(dv); L = x.shape[1]
        xr = torch.gather(x, -1, idx[:, None, :].expand(8, L, dv)) @ H
        q, sc, mn = SP2.qtok(xr, g, b); ng = sc.shape[-1]
        rep = torch.tensor([min(g, dv - j * g) for j in range(ng)], device=x.device)
        d = SP2.deq_t(q, sc.repeat_interleave(rep, -1), mn.repeat_interleave(rep, -1)) @ H.T
        return torch.zeros_like(x).scatter_(-1, idx[:, None, :].expand(8, L, dv), d)

    def quant_k(s, k, M, b, g):
        """k (1, 8, T, 128) -> the cache's quantized K (used for j < (p // R) * R only)."""
        T = k.shape[2]; G = (T // R) * R; f = -(-SINK // g) * g; out = k.clone()
        if G == 0: return out
        out[:, :, :f] = k[:, :, :f] * M[None, :, None, :]
        if G > f: out[0, :, f:G] = s.fk(k[0, :, f:G], M, b, g)
        return out

    def quant_v(s, v, M, b, g):
        """v (1, 8, T, 128) -> the cache's quantized V (used for j < p - R only)."""
        out = v.clone(); T = v.shape[2]
        out[:, :, :SINK] = v[:, :, :SINK] * M[None, :, None, :]
        if T > SINK: out[0, :, SINK:] = s.fv(v[0, :, SINK:], M, b, g)
        return out

    def kv_first(s, l, cs, qkv, M, n, part, bits, gs):
        q, k, v = qkv
        if part == 'k': kq, vq = s.quant_k(k, M, bits, gs), None
        else: kq, vq = None, s.quant_v(v, M, bits, gs)
        return lambda x: s.post(l, x, s.attn_q(q, k, v, kq, vq, n, part))
