"""E-0154 grad154 v1: token-local gradient g^loc_{l,t} = d loss_t / d y_{l,t} at the 24 GDN modules' return value (after gated norm + out_proj), and the
full-sequence gradient g^full_{l,t} = d (sum_t loss_t) / d y_{l,t}, on one stream, fp32 HF model with the W4 weights (fp KV: the HF path has no K3 KV).
Construction of g^loc (DIAG mode): every cross-position path is cut except the same-position one, so d(sum_t loss_t)/d y_{l,t} = d loss_t / d y_{l,t}:
  - causal conv: out = conv(x.detach()) + w_last * (x - x.detach())   (own-tap only carries gradient)
  - GDN recurrence: o_t = e^g (A_t - beta (q.k) U_t) + beta (q.k) v,  A_t = P_t^T q, U_t = P_t^T k with P_t = state before token t, a CONSTANT (custom autograd fn,
    P recomputed in backward; gradient flows into q_t, k_t only)
  - attention: scores/values of other positions detached; own-position score q_t.k_t and value v_t attached (exact diagonal), q_t attached for the whole row.
Known-answer test (--verify): for chosen positions t the same quantity from the STOCK model with only loss_t backpropagated (single-token backward).
usage: python grad154.py --stream s.pt --T 16384 --out dir [--verify 96] """
import argparse, json, time, types, os
import torch, torch.nn.functional as F
import torch.utils.checkpoint as ckpt
from transformers import AutoModelForCausalLM
p = argparse.ArgumentParser()
p.add_argument('--stream', required=True); p.add_argument('--T', type=int, default=16384); p.add_argument('--out', required=True)
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--verify', type=int, default=0)
p.add_argument('--tag', default='s0'); p.add_argument('--skip-full', action='store_true'); p.add_argument('--chunk', type=int, default=256)
a = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = 'cuda'
import transformers.models.qwen3_5.modeling_qwen3_5 as MQ
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
DIAG = [False]; EADD = {}           # EADD[j] = zero tensor [1,T,2560] requires_grad (added to the GDN output)


class PRead(torch.autograd.Function):
    """A_t = P_t^T q_t, U_t = P_t^T k_t with P_t (fp32 [H,K,V]) the state BEFORE token t, treated as constant. q, k [T,H,K]; v [T,H,V]; g, beta [T,H]."""
    @staticmethod
    def _loop(q, k, v, g, beta, dA=None):
        T, H, K = q.shape; V = v.shape[-1]
        P = torch.zeros(H, K, V, dtype=torch.float32, device=q.device)
        if dA is None: A = torch.empty(T, H, V, device=q.device); U = torch.empty(T, H, V, device=q.device)
        else: dq = torch.empty_like(q); dk = torch.empty_like(k)
        dec = g.exp()
        for t in range(T):
            qk = torch.stack([q[t], k[t]], 1)                                   # [H,2,K]
            r = torch.bmm(qk, P)                                                 # [H,2,V] = (P^T q, P^T k)
            if dA is None: A[t] = r[:, 0]; U[t] = r[:, 1]
            else:
                d = torch.stack([dA[0][t], dA[1][t]], 2)                         # [H,V,2]
                o = torch.bmm(P, d); dq[t] = o[:, :, 0]; dk[t] = o[:, :, 1]
            P.mul_(dec[t][:, None, None])
            delta = (v[t] - dec[t][:, None] * r[:, 1]) * beta[t][:, None]
            P.baddbmm_(k[t][:, :, None], delta[:, None, :])
        return (A, U) if dA is None else (dq, dk)

    @staticmethod
    def forward(ctx, q, k, v, g, beta):
        ctx.save_for_backward(q, k, v, g, beta)
        with torch.no_grad(): return PRead._loop(q, k, v, g, beta)

    @staticmethod
    def backward(ctx, dA, dU):
        q, k, v, g, beta = ctx.saved_tensors
        with torch.no_grad(): dq, dk = PRead._loop(q, k, v, g, beta, dA=(dA.contiguous(), dU.contiguous()))
        return dq, dk, None, None, None


def gdn_diag(self, hidden_states, cache=None, attention_mask=None, **kw):
    B, T, _ = hidden_states.shape; assert B == 1
    C = self.conv_dim
    mixed = self.in_proj_qkv(hidden_states).transpose(1, 2)                     # [1,C,T]
    z = self.in_proj_z(hidden_states).reshape(B, T, -1, self.head_v_dim)
    b = self.in_proj_b(hidden_states); aa = self.in_proj_a(hidden_states)
    w = self.conv1d.weight                                                      # [C,1,4]
    pre = F.conv1d(mixed.detach(), w, None, padding=3, groups=C)[..., :T] + w[:, 0, 3][None, :, None] * (mixed - mixed.detach())
    mixed = F.silu(pre).transpose(1, 2)
    q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    q = q.reshape(B, T, -1, self.head_k_dim); k = k.reshape(B, T, -1, self.head_k_dim); v = v.reshape(B, T, -1, self.head_v_dim)
    beta = b.sigmoid(); g = -self.A_log.float().exp() * F.softplus(aa.float() + self.dt_bias)
    rep = self.num_v_heads // self.num_k_heads
    q = MQ.l2norm(q.float(), dim=-1, eps=1e-6).repeat_interleave(rep, dim=2); k = MQ.l2norm(k.float(), dim=-1, eps=1e-6).repeat_interleave(rep, dim=2)
    q = q / (q.shape[-1] ** 0.5); v = v.float(); beta = beta.float()
    A, U = PRead.apply(q[0].contiguous(), k[0].contiguous(), v[0].contiguous(), g[0].contiguous(), beta[0].contiguous())
    qk = (q[0] * k[0]).sum(-1)[..., None]; dec = g[0].exp()[..., None]; bt = beta[0][..., None]
    o = dec * (A - bt * qk * U) + bt * qk * v[0]
    o = o[None].reshape(-1, self.head_v_dim); z = z.reshape(-1, self.head_v_dim)
    o = self.norm(o, z).reshape(B, T, -1)
    return self.out_proj(o)


def attn_chunk(q4, katt, vatt, Kd, Vd, t0, scaling):
    """q4 [4,4,B,D] (kv group, rep, rows); katt/vatt [4,B,D] attached own-position k, v; Kd/Vd [4,n,D] detached keys/values 0..n-1 (n = t0+B)."""
    Bq = q4.shape[2]; n = Kd.shape[1]
    sc = torch.einsum('grbd,gsd->grbs', q4, Kd) * scaling
    ar = torch.arange(Bq, device=q4.device)
    dgt = (q4 * katt[:, None]).sum(-1) * scaling                                # [4,4,B]
    sc = sc.clone(); sc[:, :, ar, t0 + ar] = dgt
    mask = torch.triu(torch.ones(Bq, n, dtype=torch.bool, device=q4.device), diagonal=t0 + 1)
    sc = sc.masked_fill(mask, float('-inf'))
    pr = torch.softmax(sc, -1)
    out = torch.einsum('grbs,gsd->grbd', pr, Vd)
    pd = pr[:, :, ar, t0 + ar]                                                  # [4,4,B]
    return out + pd[..., None] * (vatt[:, None] - Vd[:, t0:t0 + Bq][:, None])


_sdpa0 = ALL_ATTENTION_FUNCTIONS['sdpa']


def attn_diag(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    if not DIAG[0]: return _sdpa0(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)
    nh, nkv = query.shape[1], key.shape[1]; rep = nh // nkv; T = query.shape[2]; D = query.shape[3]
    q4 = query[0].reshape(nkv, rep, T, D); Kd = key[0].detach(); Vd = value[0].detach(); outs = []
    for t0 in range(0, T, a.chunk):
        t1 = min(t0 + a.chunk, T)
        o = ckpt.checkpoint(attn_chunk, q4[:, :, t0:t1], key[0][:, t0:t1], value[0][:, t0:t1], Kd[:, :t1], Vd[:, :t1], t0, scaling, use_reentrant=False)
        outs.append(o)
    o = torch.cat(outs, 2).reshape(nh, T, D)
    return o.transpose(0, 1)[None].contiguous(), None


ALL_ATTENTION_FUNCTIONS['sdpa'] = attn_diag
print('[grad154] loading', flush=True)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, device_map='cuda', attn_implementation='sdpa').eval()
lm = model.model; layers = lm.layers; print(type(model).__name__, type(lm).__name__, flush=True)
GJ = {}                                                                         # decoder index -> j
for i, ly in enumerate(layers):
    if lm.config.layer_types[i] == 'linear_attention':
        m = ly.linear_attn; j = i - i // 4; GJ[i] = j; m._orig_forward = m.forward

        def fw(self, *args, _j=j, **kw):
            y = gdn_diag(self, *args, **kw) if DIAG[0] else self._orig_forward(*args, **kw)
            return y + EADD[_j] if _j in EADD else y
        m.forward = types.MethodType(fw, m)
assert len(GJ) == 24, len(GJ)
for q_ in model.parameters(): q_.requires_grad_(False)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.train()


def lossfn(h, tgt):
    return F.cross_entropy(model.lm_head(h).float(), tgt, reduction='none')


def run(ids, diag, only=None, want_loss_vec=False):
    """ids [T+1]; returns (loss vec [T], E grads dict). only = list of positions whose loss is summed (None = all)."""
    T = ids.shape[0] - 1; DIAG[0] = diag
    for j in range(24): EADD[j] = torch.zeros(1, T, 2560, device=dev, requires_grad=True)
    x = lm.embed_tokens(ids[None, :T].to(dev))
    hid = lm(inputs_embeds=x, use_cache=False).last_hidden_state[0]
    tg = ids[1:T + 1].to(dev); lv = []
    for c0 in range(0, T, 2048): lv.append(ckpt.checkpoint(lossfn, hid[c0:c0 + 2048], tg[c0:c0 + 2048], use_reentrant=False))
    lv = torch.cat(lv)
    tot = lv.sum() if only is None else lv[only].sum()
    tot.backward()
    g = {j: EADD[j].grad[0].detach() for j in range(24)}
    out = (lv.detach(), g)
    EADD.clear(); DIAG[0] = False
    return out


ST = torch.load(a.stream, weights_only=False); ids_all = torch.tensor(ST['ids'][:a.T + 1])
res = {}
if a.verify:
    n = a.verify; ids = ids_all[:n + 1]; t0 = time.time()
    lv_d, g_d = run(ids, True)                                                  # diag graph, one backward
    lv_s, g_s = run(ids, False)                                                 # stock graph, full-sequence gradient
    res['loss_diag_vs_stock_maxabs'] = float((lv_d - lv_s).abs().max()); res['loss_mean'] = float(lv_s.mean())
    pos = [3, 17, 40, n // 2, n - 17, n - 1]; rows = []
    for t in pos:
        _, g1 = run(ids, False, only=[t])                                       # stock graph, loss_t only
        for j in range(24):
            ref = g1[j][t]; d = g_d[j][t]; f = g_s[j][t]
            rows.append(dict(t=t, j=j, rel_err_diag_vs_single=float((d - ref).norm() / ref.norm().clamp_min(1e-30)), norm_ref=float(ref.norm()),
                             rel_diff_full_vs_single=float((f - ref).norm() / ref.norm().clamp_min(1e-30))))
    res['rows'] = rows
    res['max_rel_err_diag_vs_single'] = max(r['rel_err_diag_vs_single'] for r in rows if r['norm_ref'] > 1e-12)
    res['median_rel_err_diag_vs_single'] = float(torch.tensor([r['rel_err_diag_vs_single'] for r in rows if r['norm_ref'] > 1e-12]).median())
    res['median_rel_diff_full_vs_single'] = float(torch.tensor([r['rel_diff_full_vs_single'] for r in rows if r['norm_ref'] > 1e-12]).median())
    res['n_zero_ref'] = sum(r['norm_ref'] <= 1e-12 for r in rows); res['wall_s'] = time.time() - t0
    res['kv'] = 'fp KV (HF sdpa attention, no K3 coder)'
    os.makedirs(a.out, exist_ok=True); json.dump(res, open(f'{a.out}/verify_{a.verify}.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}), flush=True)
else:
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    lv, g = run(ids_all, True); torch.cuda.synchronize(); t1 = time.time()
    torch.save(torch.stack([g[j] for j in range(24)]).cpu(), f'{a.out}/gloc_{a.tag}.pt'); res.update(loss_mean_diag=float(lv.mean()), diag_s=t1 - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
    del g; torch.cuda.empty_cache()
    if not a.skip_full:
        t2 = time.time(); lv2, g2 = run(ids_all, False); torch.cuda.synchronize()
        torch.save(torch.stack([g2[j] for j in range(24)]).cpu(), f'{a.out}/gfull_{a.tag}.pt'); res.update(loss_mean_stock=float(lv2.mean()), loss_maxabs_diag_vs_stock=float((lv - lv2).abs().max()), full_s=time.time() - t2,
                                                                                          peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
    json.dump(res, open(f'{a.out}/grad_{a.tag}.json', 'w'), indent=1); print(json.dumps(res), flush=True)
