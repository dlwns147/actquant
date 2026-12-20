"""E-0179 S4 (grad3_179.py) = grad179 forward + label gradient g5 = d log p(y_{t+1}) and Fisher draws g6..g9 = d log p(y~_k), y~_k ~ teacher softmax (T=1, no top-k/top-p, seed per (trace, read)). Earlier docstring: E-0179 S1 (grad2_179.py) = grad179 + g3 (repeat-continuation mass) + g4 (pivot-word mass) readouts + per-read features. Original docstring:
E-0179 termination-hazard gradients. Standalone single-token torch forward of Qwen3.5-4B (same model + teacher-forced stream as b2probe178; bf16 teacher path builds the prefix caches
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



NDRAW = 4; SEEDB = 1790000


def lpv(lg, tok):
    return lg[0, tok] - torch.logsumexp(lg, -1)[0]


def run_trace(k):
    st = torch.load(f'{a.streams}/stream{k}.pt', weights_only=False); ids = st['ids'][:a.T] if a.T else st['ids']; T = len(ids)
    rpos = RP.read_positions(T)
    if a.maxreads: rpos = rpos[:a.maxreads]
    rset = {t: i for i, t in enumerate(rpos)}; nR = len(rpos)
    C = Cache(T + 1); GG = np.zeros((5, NG, nR, D), np.float32); draws = np.zeros((nR, NDRAW), np.int64); lpd = np.zeros((nR, NDRAW)); lpl = np.zeros(nR); ent = np.zeros(nR); pcl = np.zeros(nR); am_t = np.zeros(nR, bool)
    top1_all = n_all = 0; res = dict(trace=k, T=T, n_reads=nR); t0 = time.time(); tg = 0.0; fd = None
    last = (rpos[-1] if nR else -1); assert last < T - 1, (last, T)
    for pos in range(min(T - 1, last + 1) if nR else 0):
        tok = ids[pos]
        if pos in rset:
            r = rset[pos]; torch.cuda.synchronize(); t1 = time.time()
            o1, o2, hs, lg = grad_forward(tok, pos, C)
            with torch.no_grad():
                pr = torch.softmax(lg[0].detach().float(), -1).cpu(); gen = torch.Generator(); gen.manual_seed(SEEDB + k * 100000 + r)
                dr = torch.multinomial(pr, NDRAW, replacement=True, generator=gen); draws[r] = dr.numpy(); ent[r] = float(-(pr * torch.log(pr.clamp_min(1e-30))).sum()); pcl[r] = float(pr[CLOSE])
            tgt = [ids[pos + 1]] + [int(x) for x in dr]
            outs = [lpv(lg, x) for x in tgt]
            for i_, o in enumerate(outs):
                gi = torch.autograd.grad(o, hs, retain_graph=(i_ < len(outs) - 1)); GG[i_, :, r] = torch.stack([x[0] for x in gi]).cpu().numpy()
            lpl[r] = float(outs[0]); lpd[r] = [float(o) for o in outs[1:]]
            am_t[r] = int(lg.argmax()) == ids[pos + 1]
            if a.fd and fd is None and r >= a.fd_pos and float(outs[0]) < -1.0 and float(outs[1]) < -1.0 and tgt[0] != tgt[1]:   # informative position: label and first draw both non-trivial and different
                fd = fd_check(tok, pos, C, a.fd_layer, [GG[i_, a.fd_layer, r] for i_ in range(5)], tgt); fd['read_index'] = r; print('[grad3] FD', json.dumps(fd), flush=True)
            torch.cuda.synchronize(); tg += time.time() - t1; del hs, outs, o1, o2
        h = teacher_step(tok, pos, C)
        with torch.no_grad():
            at = int(logits_of(MT, h)[0].argmax()); top1_all += int(at == ids[pos + 1]); n_all += 1
        if (pos + 1) % 2048 == 0: print(f'[grad3] t{k} pos {pos + 1}/{T} {time.time() - t0:.0f}s (grad {tg:.0f}s)', flush=True)
    torch.cuda.synchronize(); tot = time.time() - t0
    res.update(total_s=tot, grad_s=tg, teacher_s=tot - tg, argmax_match_teacher_reads=float(am_t.mean()), argmax_match_teacher_all=top1_all / max(n_all, 1), mean_lp_label=float(lpl.mean()), mean_entropy=float(ent.mean()),
               g_rms=[float(np.sqrt((GG[i] ** 2).mean())) for i in range(5)], fd=fd, ids_sha256=hashlib.sha256(np.array(ids, np.int64).tobytes()).hexdigest())
    torch.save(dict(g5=torch.from_numpy(GG[0]), g6=torch.from_numpy(GG[1]), g7=torch.from_numpy(GG[2]), g8=torch.from_numpy(GG[3]), g9=torch.from_numpy(GG[4]), pos=torch.tensor(rpos),
                    features=dict(draws=torch.from_numpy(draws), lp_draw=torch.from_numpy(lpd), lp_label=torch.from_numpy(lpl), entropy=torch.from_numpy(ent), p_close=torch.from_numpy(pcl), label=torch.tensor([ids[p_ + 1] for p_ in rpos])),
                    nin=RP.NIN, stride=RP.STRIDE, T=T, trace=k, draw_seed=f'torch.Generator CPU seed {SEEDB}+trace*100000+read_index, multinomial(softmax fp32 logits of the fp32 smooth forward, T=1, no top-k/p, 4 draws with replacement)'), f'{a.out}/grad_t{k}.pt')
    json.dump(res, open(f'{a.out}/grad_t{k}.json', 'w')); print('[grad3]', json.dumps({x: y for x, y in res.items() if x != 'fd'}), flush=True)


def fd_check(tok, pos, C, jl, gs, tgt):
    """directional-derivative check of g5 (label) and g6 (first draw) at GDN layer jl output: central differences of the same smooth fp32 function."""
    dl = GDN[jl]; gen = torch.Generator(device=dev); gen.manual_seed(1790); u = torch.randn(D, generator=gen, device=dev); u = u / u.norm(); gt = [torch.from_numpy(x).to(dev) for x in gs]; out = dict(layer=jl, decoder_layer=dl, pos=pos)
    def vals(inj):
        _, _, _, lg = grad_forward(tok, pos, C, inject=inj, want_grad=False); return [lpv(lg, x) for x in tgt[:2]]
    for name, uu in (('rand', u), ('g5dir', gt[0] / gt[0].norm()), ('g6dir', gt[1] / gt[1].norm())):
        for rel in (1e-3, 1e-2):
            e = rel * 8.0; vp = vals((dl, e * uu)); vm = vals((dl, -e * uu)); d = {}
            for i in range(2):
                fdv = float((vp[i] - vm[i]) / (2 * e)); ad = float((gt[i] * uu).sum()); d[f'g{i + 5}'] = dict(fd=fdv, ad=ad, rel_err=abs(fdv - ad) / (abs(ad) + 1e-30))
            out[f'{name}_e{rel:g}'] = d
    return out


for k in [int(x) for x in a.traces.split(',')]: run_trace(k)
