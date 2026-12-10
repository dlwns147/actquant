"""E-0095 dense runner engine = E-0093 engine93's 'fp' mode (no KV quantization; batch-invariant fixed-MF-row dense ops, Triton split-KV decode
attention at fixed absolute chunk positions, batch-1 prefill, K / V stored from each row's own position 0, continuous batching) made
independent of the Qwen3-8B / KIVI machinery: plain HF Qwen3 model (weights swapped to the dequantized builds), arbitrary q-head count
(G = nq / nkv; kernels from engine93 take nkv, G). Only the pieces of engine93 that fp mode uses are kept; the attention kernels,
_pad and MF / CH are imported from engine93 unchanged. Sampling: per-row E-0064 sampler (sampler.py: SEED_BASE + idx float64 draw,
T 1.0 top-k 20 top-p .95, inverse CDF), identical definition to the hybrid runner's, run on the row alone (shape (1, V))."""
import os, time
import torch
import engine93 as E93
from engine93 import MF, CH, _pad, attn_decode
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


class Engine:
    def __init__(s, model):
        c = model.config
        s.m, s.layers = model, model.model.layers; s.nl = len(s.layers)
        s.nq, s.nkv, s.D = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        assert s.D == 128 and s.nq % s.nkv == 0 and s.nkv * (s.nq // s.nkv) == s.nq and s.nq // s.nkv <= 16
        s.G = s.nq // s.nkv
        s.dtype = torch.bfloat16; s.on_step = None

    def alloc(s, B, Tmax):
        s.B, s.Tmax = B, (Tmax + CH - 1) // CH * CH
        z = lambda: torch.zeros(B, s.nkv, s.Tmax, s.D, device='cuda', dtype=s.dtype)    # zeros: no NaN tail
        s.K = [z() for _ in range(s.nl)]; s.V = [z() for _ in range(s.nl)]

    def free(s):
        s.K = s.V = None; torch.cuda.empty_cache()

    @torch.no_grad()
    def prefill(s, ids, r):
        from transformers import DynamicCache
        c = DynamicCache(config=s.m.config); n = len(ids)
        lg = s.m(torch.tensor([ids], device='cuda'), past_key_values=c, use_cache=True, logits_to_keep=1).logits[:, -1]
        for l in range(s.nl):
            k, v = c.layers[l].keys, c.layers[l].values
            assert k.shape[2] == v.shape[2] == n and k.dtype == s.dtype
            s.K[l][r, :, :n] = k[0]; s.V[l][r, :, :n] = v[0]
        del c
        return lg[0].float()

    def move(s, src, dst, n):
        for l in range(s.nl):
            s.K[l][dst, :, :n] = s.K[l][src, :, :n]; s.V[l][dst, :, :n] = s.V[l][src, :, :n]

    @torch.no_grad()
    def step(s, toks, lens):
        A = len(toks); outs = []
        for a0 in range(0, A, MF):
            outs.append(s._step(toks[a0:a0 + MF], lens[a0:a0 + MF], a0))
        return outs[0] if len(outs) == 1 else torch.cat(outs, 0)

    def _step(s, toks, lens, r0):
        A = len(toks); dev = 'cuda'; rows = torch.arange(r0, r0 + A, device=dev); ln = torch.tensor(lens, device=dev)
        ln32 = ln.to(torch.int32); lnp = _pad(ln, MF); nch = (max(lens) + 1 + CH - 1) // CH
        x = s.m.model.embed_tokens(_pad(torch.tensor(toks, device=dev), MF)[:, None]); cos, sin = s.m.model.rotary_emb(x, lnp[:, None])
        nq, nkv, D = s.nq, s.nkv, s.D
        for l, lay in enumerate(s.layers):
            at = lay.self_attn; h = lay.input_layernorm(x)
            q = at.q_norm(at.q_proj(h).view(MF, 1, nq, D)).transpose(1, 2); k = at.k_norm(at.k_proj(h).view(MF, 1, nkv, D)).transpose(1, 2)
            v = at.v_proj(h).view(MF, 1, nkv, D); q, k = apply_rotary_pos_emb(q, k, cos, sin)
            K, V = s.K[l], s.V[l]; K[rows, :, ln] = k[:A, :, 0]; V[rows, :, ln] = v[:A, 0]
            o = attn_decode(q[:A, :, 0], ln32, K[r0:], V[r0:], nch, nkv, s.G)
            o = _pad(o, MF).to(s.dtype)
            x = x + at.o_proj(o.reshape(MF, 1, nq * D)); x = x + lay.mlp(lay.post_attention_layernorm(x))
        return s.m.lm_head(s.m.model.norm(x))[:, 0].float()[:A]

    def run(s, items, bs, Tmax, choose, on_done, stops, log=print):
        """items: dicts with ids, cap, key and per-item state used by choose(lg_row, it, n_generated) -> token id; on_done(it) after item['_gen'] is set."""
        s.alloc(min(bs, len(items)), Tmax); B = s.B
        q = list(items); act = []; t0 = time.time(); nstep = 0; ntok = 0
        def feed(it, t):
            it['_g'].append(int(t)); return int(t) in stops or len(it['_g']) == it['cap']
        def finish(it):
            it['_gen'] = it['_g']; it['sec'] = time.time() - it['_t0']; it['step_end'] = nstep; on_done(it)
        while q or act:
            while q and len(act) < B:
                it = q.pop(0); it['_g'] = []; it['_t0'] = time.time(); lg = s.prefill(it['ids'], len(act))
                if feed(it, choose(lg, it, 0)): finish(it)
                else: act.append(it)
            if not act: continue
            lens = [len(it['ids']) + len(it['_g']) - 1 for it in act]
            lg = s.step([it['_g'][-1] for it in act], lens); nstep += 1; ntok += len(act)
            toks = [choose(lg[i], it, len(it['_g'])) for i, it in enumerate(act)]
            dead = [i for i, (it, t) in enumerate(zip(act, toks)) if feed(it, t)]
            for i in sorted(dead, reverse=True):
                finish(act[i]); j = len(act) - 1
                if i != j:
                    s.move(j, i, len(act[j]['ids']) + len(act[j]['_g'])); act[i] = act[j]
                act.pop()
            if nstep % 500 == 0: log(f'[e95] step {nstep} active {len(act)} queue {len(q)} maxlen {max(lens)} tok {ntok} {ntok / (time.time() - t0):.0f} tok/s')
        s.free()
        return dict(steps=nstep, tokens=ntok, wall_s=time.time() - t0)
