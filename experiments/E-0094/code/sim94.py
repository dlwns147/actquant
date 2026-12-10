"""E-0094 step 2 core: decode-exact teacher-forced simulation of ONE quantized component (prereg 'Score').

Sequence = prompt (n tokens) + generated trace g_0..g_{m-1}. One parallel forward per (component, trace); the positions'
hidden states are what the production decoder computes token by token (engine93x fake rule = engine85 rule, which engine93s /
engine93sp reproduce in packed form; E-0093 steps 6 / 9 / 10):
 - prompt queries (p < n) see raw K / V in every layer (production prefill runs with residual_length = 1e9; the prefill logit
   that predicts g_0 is raw-cache);
 - a decode query at position p >= n sees, in the quantized layer:
     K_j quantized for j < (p // R) * R  (KIVI groups of R = 128 positions are quantized after the step that completes them),
     V_j quantized for j < p - R          (V position p - R is quantized after step p),
   raw otherwise. Quantized values follow engine93sp's fake-rule docstring:
     K: j < fk: m*K (sink, fk = ceil(SINK / kg) * kg); fk <= j < kq0: m * fq(m*K); j >= kq0: fq(m*K)  (kq0 = (n // R) * R when the
        ThinK mask exists, i.e. think and n > R; prefill-quantized region gets the post-mask);
     V: j < SINK: m*V; else m * fq(m*V).
   m = ThinK keep mask computed ONCE from the prompt (post-RoPE K[:n-R], all prompt queries) only if n > R and the prune dim > 0,
   else all ones. fq = the project's rotated fake_quant (Hadamard, model.kv_rotation), K 'channel' (groups of kg tokens), V
   'token' (groups of vg channels).
 - a W component = the model built by the AWQ table with that linear at b bits and every other linear at 16 (FP16).
The quantized layer's attention: keys / values of the two sources (quantized, raw) concatenated (2T) and one boolean mask per
query row selecting the source per position (equal to a softmax over the effective cache)."""
import torch
import torch.nn.functional as F
R, SINK = 128, 8


class Sim:
    def __init__(s, model, KC, fq, qchunk=1024, hchunk=2048):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        s.m, s.KC, s.fq, s.rope = model, KC, fq, apply_rotary_pos_emb
        s.layers = model.model.layers; s.nl = len(s.layers); c = model.config
        s.nh, s.nkv, s.hd = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        s.qchunk, s.hchunk = qchunk, hchunk

    # ---------------------------------------------------------------- pieces
    def embed(s, ids):
        x = s.m.model.embed_tokens(ids[None])
        pos = torch.arange(ids.shape[0], device=ids.device)[None]
        cos, sin = s.m.model.rotary_emb(x, pos)
        return x, (cos, sin)

    def qkv(s, l, x, cs):
        at = s.layers[l].self_attn; T = x.shape[1]; h = s.layers[l].input_layernorm(x)
        q = at.q_norm(at.q_proj(h).view(1, T, s.nh, s.hd)).transpose(1, 2)
        k = at.k_norm(at.k_proj(h).view(1, T, s.nkv, s.hd)).transpose(1, 2)
        v = at.v_proj(h).view(1, T, s.nkv, s.hd).transpose(1, 2)
        q, k = s.rope(q, k, *cs)
        return q, k, v

    def post(s, l, x, o):
        lay = s.layers[l]; T = x.shape[1]
        x = x + lay.self_attn.o_proj(o.transpose(1, 2).reshape(1, T, s.nh * s.hd))
        return x + lay.mlp(lay.post_attention_layernorm(x))

    def attn_fp(s, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, scale=s.hd ** -0.5)

    def layer_fp(s, l, x, cs):
        q, k, v = s.qkv(l, x, cs)
        return s.post(l, x, s.attn_fp(q, k, v))

    def logp(s, x, ids, n):
        """log p of the generated targets ids[n..] from positions n-1 .. T-2 (fp32 log-softmax of the bf16 lm_head row, as the
        engines' lm_head(...).float())."""
        T = ids.shape[0]; out = []
        for a in range(n - 1, T - 1, s.hchunk):
            b = min(T - 1, a + s.hchunk)
            lg = s.m.lm_head(s.m.model.norm(x[:, a:b]))[0].float()
            out.append(torch.log_softmax(lg, -1).gather(1, ids[a + 1:b + 1, None])[:, 0])
        return torch.cat(out)

    def run_from(s, l0, x, cs, ids, n, first=None):
        """layers l0..L-1 (layer l0 replaced by first(x) -> x' when given), then log p of the targets."""
        for l in range(l0, s.nl):
            x = first(x) if (l == l0 and first is not None) else s.layer_fp(l, x, cs)
        return s.logp(x, ids, n)

    # ---------------------------------------------------------------- the quantized cache of one layer
    def masks(s, q, k, v, n, kpd, vpd):
        dev = k.device; km = torch.ones(s.nkv, s.hd, device=dev, dtype=k.dtype); vm = km.clone()
        if n > R and (kpd > 0 or vpd > 0):
            kold = k[:, :, :n - R]; qn = q[:, :, :n]
            if kpd > 0: km = s.KC._think_key_pruner_query_driven(kold, qn, pruning_dim=kpd)[1][0].to(k.dtype)
            if vpd > 0: vm = s.KC._think_value_pruner_attention_driven(v[:, :, :n - R], qn, kold, pruning_dim=vpd)[1][0].to(k.dtype)
        return km, vm

    def quant_k(s, k, km, n, kb, kg, think):
        T = k.shape[2]; fk = -(-SINK // kg) * kg; G = (T // R) * R
        kq0 = (n // R) * R if (think and n > R) else 0
        m = km[None, :, None, :]; xk = k * m; out = k.clone()
        if G > fk: out[:, :, fk:G] = s.fq(xk[:, :, fk:G].contiguous(), kg, kb, 'channel')
        e = min(fk, G); out[:, :, :e] = xk[:, :, :e]
        if kq0 > 0: out[:, :, :kq0] = out[:, :, :kq0] * m
        return out

    def quant_v(s, v, vm, vb, vg):
        m = vm[None, :, None, :]; xv = v * m
        out = s.fq(xv.contiguous(), vg, vb, 'token') * m
        out[:, :, :SINK] = xv[:, :, :SINK]
        return out

    def attn_q(s, q, k, v, kq, vq, n, part):
        """part 'k': keys [kq | k], values [v | v]; part 'v': keys [k | k], values [vq | v]. Query p < n: raw only."""
        T = q.shape[2]; dev = q.device
        K2 = torch.cat([kq, k], 2) if part == 'k' else torch.cat([k, k], 2)
        V2 = torch.cat([v, v], 2) if part == 'k' else torch.cat([vq, v], 2)
        K2 = K2.repeat_interleave(s.nh // s.nkv, 1); V2 = V2.repeat_interleave(s.nh // s.nkv, 1)
        j = torch.arange(T, device=dev); out = []
        for c0 in range(0, T, s.qchunk):
            p = torch.arange(c0, min(T, c0 + s.qchunk), device=dev)
            thr = (p // R) * R if part == 'k' else (p - R).clamp_min(0)
            thr = torch.where(p >= n, thr, torch.zeros_like(thr))
            mq = j[None] < thr[:, None]; mr = (j[None] >= thr[:, None]) & (j[None] <= p[:, None])
            M = torch.cat([mq, mr], 1)[None, None]
            out.append(F.scaled_dot_product_attention(q[:, :, c0:c0 + len(p)], K2, V2, attn_mask=M, scale=s.hd ** -0.5))
        return torch.cat(out, 2)

    def kv_first(s, l, cs, qkv, msk, n, part, bits, gs, think):
        """returns first(x) for a K or V option of layer l; qkv = (q, k, v) of the fp input (unchanged by a KV option)."""
        q, k, v = qkv; km, vm = msk
        if part == 'k': kq, vq = s.quant_k(k, km, n, bits, gs, think), None
        else: kq, vq = None, s.quant_v(v, vm, bits, gs)
        return lambda x: s.post(l, x, s.attn_q(q, k, v, kq, vq, n, part))
