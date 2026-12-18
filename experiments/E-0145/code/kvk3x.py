"""E-0145 copy of E-0144 kvk3 (same maturity rule; KV stored as bf16 even if the model runs fp32). E-0144: the deployed K3 KV operating point inside HF attention (calibration only). Coding arithmetic = the decode kernel itself
(vllm121._kvq_mix, qmax 7, prefill mode over the whole window: groups g with (g + 2) 128 <= T - 1); rotation = vllm111 (x.float() @ H -> bf16).
Query position p reads key j coded iff j < 128 * max(0, (p - 128) // 128) (the decode rule), else the stored bf16 value. Identity STE."""
import torch, torch.nn.functional as F
import vllm111 as V
import vllm121 as V121

G, D = 128, 256
STATS = dict(layers=set(), calls=0, coded_tokens=0, rel_k=0.0, rel_v=0.0)


def code_kv(K, Vv):
    """K, V [T, nkv, D] bf16 (rotated) -> coded copies, by the deployed kernel."""
    T, nkv, d = K.shape
    Kq, Vq = K.clone().contiguous(), Vv.clone().contiguous()
    dev = K.device
    bt = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    qsl = torch.tensor([0, T], dtype=torch.int32, device=dev)
    sl = torch.tensor([T], dtype=torch.int32, device=dev)
    nr = torch.tensor([1], dtype=torch.int32, device=dev)
    cnt = torch.zeros(3, dtype=torch.int64, device=dev)
    qm = torch.full((nkv, 2), 7.0, dtype=torch.float32, device=dev)
    V121._kvq_mix[(1, nkv)](Kq[None], Vq[None], bt, qsl, sl, nr, bt.stride(0), T, Kq.numel(), Kq.stride(0), Kq.stride(1),
                            Vq.numel(), Vq.stride(0), Vq.stride(1), cnt, qm, MODE=1, G=G, D=d, num_warps=8, enable_fp_fusion=False)
    return Kq, Vq


class _STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v):
        return code_kv(k.detach(), v.detach())

    @staticmethod
    def backward(ctx, gk, gv):
        return gk, gv


def attention(module, query, key, value, attention_mask=None, dropout=0.0, scaling=None, **kw):
    B, nh, T, d = query.shape
    assert B == 1 and d == D and T % G == 0
    nkv = key.shape[1]; dt = query.dtype; dev = query.device
    H = V.hadamard(D, dev)
    rot = lambda x: (x.reshape(-1, D).float() @ H).to(dt).view(x.shape)
    q, k, v = rot(query), rot(key).to(torch.bfloat16), rot(value).to(torch.bfloat16)      # E-0145: the cache holds bf16 (fp32 model)
    kp = k[0].transpose(0, 1).contiguous(); vp = v[0].transpose(0, 1).contiguous()                  # [T, nkv, D] as the paged cache
    Kq, Vq = _STE.apply(kp, vp)
    p = torch.arange(T, device=dev)
    tg = ((p - G) // G).clamp_min(0) * G                                                           # coded keys per query position
    j = p[None, :]
    causal = j <= p[:, None]
    coded = j < tg[:, None]
    mask = torch.cat([causal & ~coded, causal & coded], 1)                                         # [T, 2T]
    rep = nh // nkv
    def cat(x, xq):
        y = torch.cat([x.transpose(0, 1), xq.transpose(0, 1)], 1)                                  # [nkv, 2T, D]
        return y[None, :, None].expand(1, nkv, rep, 2 * T, D).reshape(1, nh, 2 * T, D)
    out = F.scaled_dot_product_attention(q, cat(kp, Kq).to(dt), cat(vp, Vq).to(dt), attn_mask=mask, scale=module.scaling if scaling is None else scaling)
    out = out.transpose(1, 2).contiguous()                                                         # [1, T, nh, D]
    out = (out.reshape(-1, D).float() @ H.t()).to(out.dtype).view(out.shape)
    with torch.no_grad():
        STATS['calls'] += 1; STATS['layers'].add(int(module.layer_idx))
        n = int(tg[-1]); STATS['coded_tokens'] = n
        if STATS['calls'] <= 8:
            STATS['rel_k'] = max(STATS['rel_k'], float((Kq[:n].float() - kp[:n].float()).norm() / kp[:n].float().norm()))
            STATS['rel_v'] = max(STATS['rel_v'], float((Vq[:n].float() - vp[:n].float()).norm() / vp[:n].float().norm()))
    return out, None


class _Reg:
    def get_interface(self, impl, default):
        return attention


def install(MQ):
    MQ.ALL_ATTENTION_FUNCTIONS = _Reg()
