"""E-0179 termination-hazard gradients. Standalone single-token torch forward of Qwen3.5-4B (same model + teacher-forced stream as b2probe178; bf16 teacher path builds the prefix caches
with its own fp32 GDN state), and at every rep read token t (readpos179.read_positions) one extra FP32 'smooth' forward of token t (no bf16 roundings, fp32 weights, prefix caches read-only/detached) with
autograd on the 24 GDN decoder-layer outputs h_j(t) (residual stream right after decoder layer GDN[j]).  Objectives (fp32 stable logsumexp, temperature 1, next-token distribution at position t):
  O1 = log(1 - p_close),  O2 = log p_close,  p_close = softmax(logits)[</think>].   Saves g = dO1/dh_j, g2 = dO2/dh_j  [24, n_reads, 2560] fp32, positions, p_close, teacher argmax stats.
usage: grad179.py --traces 0 --out DIR [--streams DIR] [--T N] [--fd]  (--fd: finite-difference check of g at one read position, written to the json)"""
import sys, os, json, time, argparse, math, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
from safetensors import safe_open
import readpos179 as RP
p = argparse.ArgumentParser(); p.add_argument('--traces', required=True); p.add_argument('--out', required=True); p.add_argument('--T', type=int, default=0)
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--streams', default='/SSD/actquant_rloop/E-0178/streams')
p.add_argument('--fd', action='store_true'); p.add_argument('--fd_layer', type=int, default=10); p.add_argument('--fd_pos', type=int, default=0, help='index into the read positions')
p.add_argument('--maxreads', type=int, default=0)
a = p.parse_args(); dev = 'cuda'; os.makedirs(a.out, exist_ok=True)
D = 2560; NL = 32; LT = ['linear_attention' if i % 4 != 3 else 'full_attention' for i in range(NL)]; GDN = [i for i in range(NL) if LT[i] == 'linear_attention']; NG = len(GDN)
HK, HV, KD, VD, NH, NKV, HDm, EPS = 16, 32, 128, 128, 16, 4, 256, 1e-6
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def load_weights():
    W = {}; idx = json.load(open(a.model + '/model.safetensors.index.json'))['weight_map']
    for f in sorted(set(idx.values())):
        with safe_open(f'{a.model}/{f}', 'pt', device='cuda') as sf:
            for k in sf.keys():
                if k.startswith('model.language_model.'): W[k[len('model.language_model.'):]] = sf.get_tensor(k)
    return W


from transformers import AutoTokenizer
CLOSE = AutoTokenizer.from_pretrained(a.model).convert_tokens_to_ids('</think>'); assert CLOSE == 248069, CLOSE
W16 = load_weights(); W32 = {k: v.float() for k, v in W16.items()}
INV = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64))


class M:
    """model view: weights dict + fp flag (fp=True: fp32 smooth function, no bf16 roundings; fp=False: the bf16 teacher of b2probe178)."""
    def __init__(s, fp): s.fp = fp; s.W = W32 if fp else W16
    def R(s, t): return t if s.fp else t.to(torch.bfloat16)


MT, MG = M(False), M(True)


def rms(x, w): return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w.float())).to(x.dtype)
def l2n(x): return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def rot(x, cos, sin):
    xr, xp = x[..., :64], x[..., 64:]; h = xr.shape[-1] // 2
    return torch.cat([xr * cos + torch.cat([-xr[..., h:], xr[..., :h]], -1) * sin, xp], -1)


class Cache:
    def __init__(s, T):
        s.conv = {i: torch.zeros(8192, 3, dtype=torch.bfloat16, device=dev) for i in GDN}; s.S = {i: torch.zeros(HV, KD, VD, device=dev) for i in GDN}
        s.K = {i: torch.zeros(T, NKV, HDm, dtype=torch.bfloat16, device=dev) for i in range(NL) if LT[i] != 'linear_attention'}; s.V = {i: torch.zeros_like(s.K[i]) for i in s.K}


def gdn(m, i, x, C):
    W = m.W; P = f'layers.{i}.linear_attn.'; B = x.shape[0]
    mixed = x @ W[P + 'in_proj_qkv.weight'].T; z = x @ W[P + 'in_proj_z.weight'].T; b = x @ W[P + 'in_proj_b.weight'].T; aa = x @ W[P + 'in_proj_a.weight'].T
    win = torch.cat([C.conv[i][None].to(x.dtype).expand(B, -1, -1), mixed[:, :, None]], -1)
    co = m.R(F.silu((win.float() * W[P + 'conv1d.weight'][:, 0, :].float()[None]).sum(-1)))
    q, k, v = co[:, :2048].view(B, HK, KD).float(), co[:, 2048:4096].view(B, HK, KD).float(), co[:, 4096:].view(B, HV, VD).float()
    q = l2n(q) / math.sqrt(KD); k = l2n(k); q = q.repeat_interleave(2, 1); k = k.repeat_interleave(2, 1)
    beta = b.float().sigmoid(); g = -W[P + 'A_log'].float().exp() * F.softplus(aa.float() + W[P + 'dt_bias'].float())
    S = C.S[i][None] * g.exp()[..., None, None]; kv = (S * k[..., None]).sum(-2); delta = (v - kv) * beta[..., None]
    S = S + k[..., None] * delta[..., None, :]; o = (S * q[..., None]).sum(-2)
    o = m.R(o).float(); on = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS)
    on = (W[P + 'norm.weight'].float() * m.R(on).float()) * F.silu(z.view(B, HV, VD).float())
    out = m.R(on).reshape(B, HV * VD) @ W[P + 'out_proj.weight'].T
    return out, (win[0, :, 1:].to(torch.bfloat16).detach().clone() if B == 1 else None, S[0].detach().clone() if B == 1 else None)


def attn(m, i, x, pos, C):
    W = m.W; P = f'layers.{i}.self_attn.'; B = x.shape[0]
    qg = (x @ W[P + 'q_proj.weight'].T).view(B, NH, 2 * HDm); q, gate = qg[..., :HDm], qg[..., HDm:]
    q = rms(q, W[P + 'q_norm.weight']); k = rms((x @ W[P + 'k_proj.weight'].T).view(B, NKV, HDm), W[P + 'k_norm.weight']); v = (x @ W[P + 'v_proj.weight'].T).view(B, NKV, HDm)
    fr = pos * INV; emb = torch.cat([fr, fr]); cos, sin = m.R(emb.cos()), m.R(emb.sin())
    q, k = rot(q, cos, sin), rot(k, cos, sin)
    Kp, Vp = C.K[i][:pos], C.V[i][:pos]
    nr = NH // NKV; qh = q.view(B, NKV, nr, HDm).float()
    sp = torch.einsum('bgrd,pgd->bgrp', qh, Kp.float()) * HDm ** -0.5; so = (qh * k.float()[:, :, None]).sum(-1, keepdim=True) * HDm ** -0.5
    pr = torch.softmax(torch.cat([sp, so], -1), -1)
    ov = torch.einsum('bgrp,pgd->bgrd', pr[..., :-1], Vp.float()) + pr[..., -1:] * v.float()[:, :, None]
    o = m.R(ov.reshape(B, NH, HDm)) * m.R(torch.sigmoid(gate.float()))
    return o.reshape(B, NH * HDm) @ W[P + 'o_proj.weight'].T, ((k[0].detach().to(torch.bfloat16).clone(), v[0].detach().to(torch.bfloat16).clone()) if B == 1 else None)


def layer(m, i, h, pos, C):
    W = m.W; x = rms(h, W[f'layers.{i}.input_layernorm.weight'])
    mx, new = (gdn(m, i, x, C) if LT[i] == 'linear_attention' else attn(m, i, x, pos, C))
    h = h + mx; y = rms(h, W[f'layers.{i}.post_attention_layernorm.weight']); P = f'layers.{i}.mlp.'
    return h + (F.silu(y @ W[P + 'gate_proj.weight'].T) * (y @ W[P + 'up_proj.weight'].T)) @ W[P + 'down_proj.weight'].T, new


def logits_of(m, h): return (rms(h, m.W['norm.weight']) @ m.W['embed_tokens.weight'].T).float()


def commit(i, new, pos, C):
    if LT[i] == 'linear_attention': C.conv[i], C.S[i] = new
    else: C.K[i][pos], C.V[i][pos] = new


def teacher_step(tok, pos, C):
    h = MT.W['embed_tokens.weight'][tok][None]
    with torch.no_grad():
        for i in range(NL):
            h, new = layer(MT, i, h, pos, C); commit(i, new, pos, C)
    return h


def objectives(lg):
    """lg [1,V] fp32 logits -> (log(1-p_close), log p_close). log(1-p) = log1p(-exp(lp)) (or log(-expm1(lp)) near p~1): the gradient is exactly -p/(1-p) * dlp, with no catastrophic cancellation
    (logsumexp(others) - logsumexp(all) loses ~all digits when p_close ~ 1e-7)."""
    lse = torch.logsumexp(lg, -1)[0]; lp = lg[0, CLOSE] - lse
    l1p = torch.log1p(-lp.exp()) if float(lp) < -0.6931 else torch.log(-torch.expm1(lp))
    return l1p, lp


def grad_forward(tok, pos, C, inject=None, want_grad=True):
    """FP32 smooth forward of one token, prefix caches read-only. Returns (O1, O2, hs list [NG] of GDN layer outputs, logits). inject=(decoder layer, delta[D]) adds delta to that layer's output."""
    with torch.set_grad_enabled(want_grad):
        h = MG.W['embed_tokens.weight'][tok][None].clone().requires_grad_(want_grad); hs = []
        for i in range(NL):
            h, _ = layer(MG, i, h, pos, C)
            if inject is not None and inject[0] == i: h = h + inject[1][None]
            if LT[i] == 'linear_attention': hs.append(h)
        lg = logits_of(MG, h); o1, o2 = objectives(lg)
    return o1, o2, hs, lg


def run_trace(k):
    st = torch.load(f'{a.streams}/stream{k}.pt', weights_only=False); ids = st['ids'][:a.T] if a.T else st['ids']; T = len(ids)
    rpos = RP.read_positions(T)
    if a.maxreads: rpos = rpos[:a.maxreads]
    rset = {t: i for i, t in enumerate(rpos)}; nR = len(rpos)
    C = Cache(T + 1); g1 = np.zeros((NG, nR, D), np.float32); g2 = np.zeros((NG, nR, D), np.float32); pcl = np.zeros(nR, np.float64); am_s = np.zeros(nR, bool); am_t = np.zeros(nR, bool)
    top1_all = 0; n_all = 0; res = dict(trace=k, T=T, n_reads=nR, close_id=CLOSE); t0 = time.time(); tg = 0.0; fd = None
    last = (rpos[-1] if nR else -1); assert last < T - 1, (last, T)
    for pos in range(min(T - 1, last + 1) if nR else 0):
        tok = ids[pos]
        if pos in rset:
            r = rset[pos]; torch.cuda.synchronize(); t1 = time.time()
            o1, o2, hs, lg = grad_forward(tok, pos, C)
            gr1 = torch.autograd.grad(o1, hs, retain_graph=True); gr2 = torch.autograd.grad(o2, hs)
            g1[:, r] = torch.stack([x[0] for x in gr1]).cpu().numpy(); g2[:, r] = torch.stack([x[0] for x in gr2]).cpu().numpy()
            pcl[r] = float(o2.detach().exp()); am_s[r] = int(lg.argmax()) == ids[pos + 1]
            if a.fd and fd is None and r == a.fd_pos:
                fd = fd_check(tok, pos, C, a.fd_layer, gr1[a.fd_layer][0].detach(), gr2[a.fd_layer][0].detach(), hs[a.fd_layer][0].detach())
                print('[grad179] FD', json.dumps(fd), flush=True)
            torch.cuda.synchronize(); tg += time.time() - t1; del hs, o1, o2
        h = teacher_step(tok, pos, C)
        with torch.no_grad():
            at = int(logits_of(MT, h)[0].argmax()); top1_all += int(at == ids[pos + 1]); n_all += 1
            if pos in rset: am_t[rset[pos]] = at == ids[pos + 1]
        if (pos + 1) % 2048 == 0: print(f'[grad179] t{k} pos {pos + 1}/{T} {time.time() - t0:.0f}s (grad {tg:.0f}s)', flush=True)
    torch.cuda.synchronize(); tot = time.time() - t0
    res.update(total_s=tot, grad_s=tg, teacher_s=tot - tg, argmax_match_teacher_reads=float(am_t.mean()) if nR else None, argmax_match_fp32_reads=float(am_s.mean()) if nR else None,
               argmax_match_teacher_all=top1_all / max(n_all, 1), p_close_mean=float(pcl.mean()) if nR else None, p_close_max=float(pcl.max()) if nR else None,
               g_rms=float(np.sqrt((g1 ** 2).mean())), g2_rms=float(np.sqrt((g2 ** 2).mean())), fd=fd, ids_sha256=hashlib.sha256(np.array(ids, np.int64).tobytes()).hexdigest())
    torch.save(dict(g=torch.from_numpy(g1), g2=torch.from_numpy(g2), pos=torch.tensor(rpos), p_close=torch.from_numpy(pcl), argmax_ok_teacher=torch.from_numpy(am_t), nin=RP.NIN, stride=RP.STRIDE, T=T, trace=k), f'{a.out}/grad_t{k}.pt')
    json.dump(res, open(f'{a.out}/grad_t{k}.json', 'w')); print('[grad179]', json.dumps({x: y for x, y in res.items() if x != 'fd'}), flush=True)


def fd_check(tok, pos, C, jl, gA, gB, hj):
    """directional-derivative check of g (O1) and g2 (O2) at GDN layer jl output: central differences of the SAME smooth fp32 function with the perturbation added after decoder layer GDN[jl]."""
    dl = GDN[jl]; gen = torch.Generator(device=dev); gen.manual_seed(1790); u = torch.randn(D, generator=gen, device=dev); u = u / u.norm(); hn = float(hj.norm()); out = dict(layer=jl, decoder_layer=dl, h_norm=hn, pos=pos)
    for name, uu in (('rand', u), ('gdir', gA / gA.norm())):
        for rel in (1e-3, 1e-2):
            e = rel * hn; o1p, o2p, _, _ = grad_forward(tok, pos, C, inject=(dl, e * uu), want_grad=False); o1m, o2m, _, _ = grad_forward(tok, pos, C, inject=(dl, -e * uu), want_grad=False)
            d1 = float((o1p - o1m) / (2 * e)); d2 = float((o2p - o2m) / (2 * e)); a1 = float((gA * uu).sum()); a2 = float((gB * uu).sum())
            out[f'{name}_rel{rel:g}'] = dict(fd1=d1, ad1=a1, rel_err1=abs(d1 - a1) / (abs(a1) + 1e-30), fd2=d2, ad2=a2, rel_err2=abs(d2 - a2) / (abs(a2) + 1e-30))
    return out


for k in [int(x) for x in a.traces.split(',')]: run_trace(k)
