"""E-0128 p3g pieces_p3d: the GPU 2K pass for the p3c closed form (HF fp32 autograd, NOT a benchmark run, no decode replay; D-108).
Outputs (npz) per GDN layer j (0..23) / head h (0..31): F[j,h] = mean over the scored positions of ||dL/do_t||^2 (o = recurrent readout before the gated norm; L = -log p of a token SAMPLED from the model = Fisher),
  sig2[j,h] = time-mean of Var_elements(S_t), mu[j,h] = time-mean of mean_elements(S_t) (S_t = carried state of the head, sampled every 16 tokens), abar[j,h] = exp(mean_t g_t).
Per attention layer l (0..7): FK[l], FV[l] = (1/T) sum_{j < T-256} ||dL/dK_j||^2 resp. V (post-RoPE K as cached), rho2K[l] = quantized attention mass at the scored positions of the 2K window
  (keys older than 2 groups of 128), DK[l,b], DV[l,b] (b = 4, 3, 2) = mean per-token ||x - fq_b(x)||^2 (KIVI: K per channel over 128-token groups, V per token over the head dim; no Hadamard),
  rhoT[l, trace] = same mass at the last 512 positions of each full-length benchmark trace (no grad pass, chunked attention).
usage: python pieces_p3d.py --out p3d/pieces.npz [--ntr 4] [--T 2048] [--nrho 16]"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as Fn
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--ntr', type=int, default=4); p.add_argument('--T', type=int, default=2048); p.add_argument('--nrho', type=int, default=16)
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--traces', default='p6/traces118p6.json'); p.add_argument('--items', default='items/pilot118.json'); p.add_argument('--sub', default='sub16.json')
a = p.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.models.qwen3_5.modeling_qwen3_5 as M
dev = torch.device('cuda'); torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation='eager').to(dev).eval()
for q in model.parameters(): q.requires_grad_(False)
TR = json.load(open(a.traces)); items = {x['id']: x for x in json.load(open(a.items))}; sub = json.load(open(a.sub))
def ids_of(t):
    pr = tok(tok.apply_chat_template([{'role': 'user', 'content': items[t['id']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(pr) == t['n_in']; return pr + t['gen_ids']
CAP = dict(gdn=[], att=[]); CNT = dict(gdn=0, att=0); MODE = dict(grad=True, rho=None)
orig_chunk = M.torch_chunk_gated_delta_rule; orig_eager = M.eager_attention_forward
def chunk_wrap(q, k, v, g, beta, **kw):
    out = orig_chunk(q, k, v, g=g, beta=beta, **kw); o = out[0]
    if MODE['grad']: o.retain_grad()
    CAP['gdn'].append(dict(q=q.detach(), k=k.detach(), v=v.detach(), g=g.detach(), beta=beta.detach(), o=o)); return out
def fq_k(K, b):          # K [H, T, D] per channel over 128-token groups
    H, T, D = K.shape; n = T // 128 * 128; x = K[:, :n].reshape(H, -1, 128, D); lo = x.amin(2, keepdim=True); hi = x.amax(2, keepdim=True); s = (hi - lo).clamp_min(1e-8) / (2 ** b - 1)
    return (((x - lo) / s).round() * s + lo - x).pow(2).sum(-1).reshape(H, n)      # [H, n] per-token squared error
def fq_v(V, b):          # per token over the head dim
    lo = V.amin(-1, keepdim=True); hi = V.amax(-1, keepdim=True); s = (hi - lo).clamp_min(1e-8) / (2 ** b - 1)
    return (((V - lo) / s).round() * s + lo - V).pow(2).sum(-1)
def eager_wrap(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    T = query.shape[2]
    if MODE['grad']:
        key.retain_grad(); value.retain_grad(); out, w = orig_eager(module, query, key, value, attention_mask, scaling, dropout=dropout, **kw)
        pos = torch.arange(T, device=dev); lim = (pos // 128 - 1) * 128          # keys j < lim are in a coded group
        mass = (w[0].float() * (pos[None, None, :] < lim[:, None])[None]).sum(-1)    # [H, T]
        CAP['att'].append(dict(k=key, v=value, rho=mass[:, -512:].mean().item())); return out, None
    with torch.no_grad():                                                           # chunked, memory-light, mass of the last 512 queries only
        kk = M.repeat_kv(key, module.num_key_value_groups); vv = M.repeat_kv(value, module.num_key_value_groups); outs = []; ms = []
        for s0 in range(0, T, 512):
            qc = query[:, :, s0:s0 + 512]; n = qc.shape[2]; sc = torch.matmul(qc, kk[:, :, :s0 + n].transpose(2, 3)) * scaling
            pos = torch.arange(s0, s0 + n, device=dev); cols = torch.arange(s0 + n, device=dev); sc = sc.masked_fill(cols[None, :] > pos[:, None], float('-inf')); pw = sc.softmax(-1)
            outs.append(torch.matmul(pw, vv[:, :, :s0 + n]))
            if s0 + n > T - 512: lim = (pos // 128 - 1) * 128; keep = pos >= T - 512; ms.append((pw[0] * (cols[None, None, :] < lim[None, :, None])).sum(-1)[:, keep])
        CAP['att'].append(dict(rho=torch.cat(ms, 1).mean().item())); return torch.cat(outs, 2).transpose(1, 2).contiguous(), None
M.torch_chunk_gated_delta_rule = chunk_wrap; M.eager_attention_forward = eager_wrap
def l2n(x): return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)
def state_stats(c, stride=16):
    """sequential recurrence of the head states from the captured inputs -> (mean, var) over elements, averaged over time (sampled every stride tokens)."""
    q, k, v, g, beta = c['k'][:, :0], c['k'], c['v'], c['g'], c['beta']; Hv = v.shape[2]; k = l2n(k.float()); k = k.repeat_interleave(Hv // k.shape[2], 2) if k.shape[2] != Hv else k
    v = v.float(); g = g.float(); beta = beta.float(); T = k.shape[1]; S = torch.zeros(Hv, k.shape[-1], v.shape[-1], device=dev); m1 = torch.zeros(Hv, device=dev); m2 = torch.zeros(Hv, device=dev); n = 0
    with torch.no_grad():
        for t in range(T):
            S = S * g[0, t].exp()[:, None, None]; kv = (S * k[0, t][:, :, None]).sum(1); d = (v[0, t] - kv) * beta[0, t][:, None]; S = S + k[0, t][:, :, None] * d[:, None, :]
            if t % stride == stride - 1: m1 += S.mean((1, 2)); m2 += S.pow(2).mean((1, 2)); n += 1
    return (m1 / n).cpu().numpy(), (m2 / n).cpu().numpy()
def run(ids, grad):
    MODE['grad'] = grad; CAP['gdn'].clear(); CAP['att'].clear(); x = torch.tensor([ids], device=dev)
    with torch.set_grad_enabled(grad):
        e = model.get_input_embeddings()(x).detach()
        if grad: e.requires_grad_(True)
        return model(inputs_embeds=e).logits
# ---------------- grad pass (Fisher)
t0 = time.time(); NG, NH, NA = 24, 32, 8; Facc = np.zeros((NG, NH)); sig2 = np.zeros((NG, NH)); mu = np.zeros((NG, NH)); abar = np.zeros((NG, NH)); FK = np.zeros(NA); FV = np.zeros(NA); rho2 = np.zeros(NA); DK = np.zeros((NA, 3)); DV = np.zeros((NA, 3))
cand = [i for i in sub if len(ids_of(TR[i])) >= a.T + 8][:a.ntr] if isinstance(sub, list) else []
print('2K traces', cand, flush=True)
for ti in cand:
    ids = ids_of(TR[ti])[-a.T - 1:]; x = ids[:-1]; T = len(x); logits = run(x, True)[0].float()
    pr = logits[-512:].log_softmax(-1); y = torch.multinomial(pr.exp(), 1)[:, 0]; L = -pr.gather(1, y[:, None]).sum(); L.backward()
    assert len(CAP['gdn']) == NG and len(CAP['att']) == NA, (len(CAP['gdn']), len(CAP['att']))
    for j, c in enumerate(CAP['gdn']):
        gr = c['o'].grad[0, -512:].float(); Facc[j] += gr.pow(2).sum(-1).mean(0).cpu().numpy() / a.ntr           # [512, Hv, Dv] -> per head
        m, s2 = state_stats(c); mu[j] += m / a.ntr; sig2[j] += (s2 - m * m) / a.ntr; abar[j] += torch.exp(c['g'][0].float().mean(0)).cpu().numpy() / a.ntr
    for l, c in enumerate(CAP['att']):
        for nm, F_, Dd, fq in (('k', FK, DK, fq_k), ('v', FV, DV, fq_v)):
            t_ = c[nm]; gr = t_.grad[0]                                                   # [Hkv, T, D]
            F_[l] += gr[:, :T - 256].pow(2).sum(-1).mean().item() * gr.shape[0] / a.ntr
            for bi, b in enumerate((4, 3, 2)): Dd[l, bi] += fq(t_[0].detach(), b).mean().item() / a.ntr
        rho2[l] += c['rho'] / a.ntr
    del logits, pr, L; CAP['gdn'].clear(); CAP['att'].clear(); torch.cuda.empty_cache(); print('trace', ti, 'done', round(time.time() - t0), 's', flush=True)
# ---------------- rho(T) of the benchmark traces (no grad, full length)
rho = np.zeros((NA, 0)); R = []
for ti in sub[:a.nrho]:
    ids = ids_of(TR[ti])[:20000]; run(ids, False); R.append([c['rho'] for c in CAP['att']]); CAP['gdn'].clear(); CAP['att'].clear(); torch.cuda.empty_cache(); print('rho trace', ti, len(ids), np.round(R[-1], 3), flush=True)
np.savez(a.out, F=Facc, sig2=sig2, mu=mu, abar=abar, FK=FK, FV=FV, rho2K=rho2, DK=DK, DV=DV, rhoT=np.array(R).T, traces=np.array(cand), sec=time.time() - t0)
print('saved', a.out, round(time.time() - t0), 's')
