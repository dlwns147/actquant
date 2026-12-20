"""E-0178 B2 decision-boundary exposure: fixed-prefix suffix probes, standalone single-token torch forward of Qwen3.5-4B (bf16 fake-quant AWQ checkpoint, dense weights).
Teacher: teacher-forced stream, one token at a time, own fp32 GDN state / bf16 conv state / bf16 KV (no HF cache API).  At every 32nd token p (p = 16 + 32c, c >= 2):
  for each GDN layer l (24 rows, batched): inject a unit Gaussian direction u (norm 1, absolute residual units) after the decoder layer's output, radius r = RMS(h_l(p)) * 2^k doubling until the common-randomness sampled
  token (argmax(logits/TEMP + Gumbel_p), Gumbel fixed per p) differs from the teacher token or r > 2 ||h_l(p)|| (uncrossed -> S contribution 0), then 8 bisections; the remaining decoder layers l+1..31 run for that token only
  with the prefix caches read-only (own k/v appended in-register, GDN state update local).  S_l = mean over probe tokens of 1 / r*^2 (r* = midpoint after bisection).
usage: b2probe178.py --traces 0,1 --out DIR [--maxprobes N] [--selftest] [--T N]"""
import sys, os, json, time, argparse, math
import numpy as np, torch, torch.nn.functional as F
from safetensors import safe_open
p = argparse.ArgumentParser(); p.add_argument('--traces', required=True); p.add_argument('--out', required=True); p.add_argument('--maxprobes', type=int, default=0); p.add_argument('--selftest', action='store_true')
p.add_argument('--T', type=int, default=0); p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--streams', default='/SSD/actquant_rloop/E-0178/streams')
p.add_argument('--temp', type=float, default=float(os.environ.get('B2_TEMP', '1.0'))); p.add_argument('--hf', type=int, default=256)
a = p.parse_args(); dev = 'cuda'; os.makedirs(a.out, exist_ok=True)
D = 2560; NL = 32; LT = ['linear_attention' if i % 4 != 3 else 'full_attention' for i in range(NL)]; GDN = [i for i in range(NL) if LT[i] == 'linear_attention']; NG = len(GDN)
HK, HV, KD, VD, NH, NKV, HDm, EPS = 16, 32, 128, 128, 16, 4, 256, 1e-6
torch.backends.cuda.matmul.allow_tf32 = False


def load_weights():
    W = {}; idx = json.load(open(a.model + '/model.safetensors.index.json'))['weight_map']; files = sorted(set(idx.values()))
    for f in files:
        with safe_open(f'{a.model}/{f}', 'pt', device='cuda') as sf:
            for k in sf.keys():
                if k.startswith('model.language_model.'): W[k[len('model.language_model.'):]] = sf.get_tensor(k)
    return W


W = load_weights(); EMB = W['embed_tokens.weight']; NORM_F = W['norm.weight']
INV = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64))


def rms(x, w): return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w.float())).to(x.dtype)


def l2n(x): return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def rot(x, cos, sin):                                  # x [..., 256]; partial rotary on the first 64 dims, rotate_half layout
    xr, xp = x[..., :64], x[..., 64:]; h = xr.shape[-1] // 2
    return torch.cat([xr * cos + torch.cat([-xr[..., h:], xr[..., :h]], -1) * sin, xp], -1)


class Cache:
    def __init__(s, T):
        s.conv = {i: torch.zeros(8192, 3, dtype=torch.bfloat16, device=dev) for i in GDN}; s.S = {i: torch.zeros(HV, KD, VD, device=dev) for i in GDN}
        s.K = {i: torch.zeros(T, NKV, HDm, dtype=torch.bfloat16, device=dev) for i in range(NL) if LT[i] != 'linear_attention'}; s.V = {i: torch.zeros_like(s.K[i]) for i in s.K}


def gdn(i, x, C):
    """x [B, D] (normed input). Returns (mixer out [B,D], (conv_new, S_new)) for shared prefix state C (B rows read the same state)."""
    P = f'layers.{i}.linear_attn.'; B = x.shape[0]
    mixed = x @ W[P + 'in_proj_qkv.weight'].T; z = x @ W[P + 'in_proj_z.weight'].T; b = x @ W[P + 'in_proj_b.weight'].T; aa = x @ W[P + 'in_proj_a.weight'].T
    win = torch.cat([C.conv[i][None].expand(B, -1, -1), mixed[:, :, None]], -1)                             # [B, 8192, 4]
    co = F.silu((win.float() * W[P + 'conv1d.weight'][:, 0, :].float()[None]).sum(-1)).to(torch.bfloat16)
    q, k, v = co[:, :2048].view(B, HK, KD).float(), co[:, 2048:4096].view(B, HK, KD).float(), co[:, 4096:].view(B, HV, VD).float()
    q = l2n(q) / math.sqrt(KD); k = l2n(k); q = q.repeat_interleave(2, 1); k = k.repeat_interleave(2, 1)
    beta = b.float().sigmoid(); g = -W[P + 'A_log'].float().exp() * F.softplus(aa.float() + W[P + 'dt_bias'].float())
    S = C.S[i][None] * g.exp()[..., None, None]; kv = (S * k[..., None]).sum(-2); delta = (v - kv) * beta[..., None]
    S = S + k[..., None] * delta[..., None, :]; o = (S * q[..., None]).sum(-2)                                  # [B, 32, 128]
    o = o.to(torch.bfloat16).float(); on = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS)
    on = (W[P + 'norm.weight'].float() * on.to(torch.bfloat16).float()) * F.silu(z.view(B, HV, VD).float())
    out = on.to(torch.bfloat16).reshape(B, HV * VD) @ W[P + 'out_proj.weight'].T
    return out, (win[0, :, 1:].clone() if B == 1 else None, S[0].clone() if B == 1 else None)


def attn(i, x, pos, C):
    P = f'layers.{i}.self_attn.'; B = x.shape[0]
    qg = (x @ W[P + 'q_proj.weight'].T).view(B, NH, 2 * HDm); q, gate = qg[..., :HDm], qg[..., HDm:]
    q = rms(q, W[P + 'q_norm.weight']); k = rms((x @ W[P + 'k_proj.weight'].T).view(B, NKV, HDm), W[P + 'k_norm.weight']); v = (x @ W[P + 'v_proj.weight'].T).view(B, NKV, HDm)
    fr = pos * INV; emb = torch.cat([fr, fr]); cos, sin = emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)
    q, k = rot(q, cos, sin), rot(k, cos, sin)
    Kp, Vp = C.K[i][:pos], C.V[i][:pos]                                                                        # prefix [pos, 4, 256] (read-only)
    nr = NH // NKV; qh = q.view(B, NKV, nr, HDm).float()
    sp = torch.einsum('bgrd,pgd->bgrp', qh, Kp.float()) * HDm ** -0.5; so = (qh * k.float()[:, :, None]).sum(-1, keepdim=True) * HDm ** -0.5          # prefix scores, own score
    pr = torch.softmax(torch.cat([sp, so], -1), -1)
    ov = torch.einsum('bgrp,pgd->bgrd', pr[..., :-1], Vp.float()) + pr[..., -1:] * v.float()[:, :, None]
    o = (ov.reshape(B, NH, HDm).to(torch.bfloat16)) * torch.sigmoid(gate.float()).to(torch.bfloat16)
    return o.reshape(B, NH * HDm) @ W[P + 'o_proj.weight'].T, (k[0].clone(), v[0].clone()) if B == 1 else None


def layer(i, h, pos, C):
    x = rms(h, W[f'layers.{i}.input_layernorm.weight'])
    m, new = (gdn(i, x, C) if LT[i] == 'linear_attention' else attn(i, x, pos, C))
    h = h + m; y = rms(h, W[f'layers.{i}.post_attention_layernorm.weight']); P = f'layers.{i}.mlp.'
    return h + (F.silu(y @ W[P + 'gate_proj.weight'].T) * (y @ W[P + 'up_proj.weight'].T)) @ W[P + 'down_proj.weight'].T, new


def logits_of(h): return (rms(h, NORM_F) @ EMB.T).float()


def commit(i, new, pos, C):
    if LT[i] == 'linear_attention': C.conv[i], C.S[i] = new
    else: C.K[i][pos], C.V[i][pos] = new


def teacher_step(tok, pos, C, keep=False, do_commit=True):
    h = EMB[tok][None]; Hin, news = [], []
    for i in range(NL):
        Hin.append(h); h, new = layer(i, h, pos, C); news.append(new)
        if do_commit: commit(i, new, pos, C)
    return h, Hin, news


def probe(p_, Hin_out, C, pos, G, tok_ref, seed):
    """Hin_out: list of per-layer teacher INPUT residuals [1,D] and the final-layer output as Hin_out[NL]; returns r* [NG], crossed [NG], evals."""
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    U = torch.randn(NG, D, generator=gen, device=dev); U = U / U.norm(dim=-1, keepdim=True)
    Hlay = [Hin_out[i + 1][0] for i in range(NL)]                                                              # teacher output residual of decoder layer i  (= input of layer i+1)
    hl = torch.stack([Hlay[GDN[b]].float() for b in range(NG)]); nrm = hl.norm(dim=-1); r0 = nrm / math.sqrt(D); rmax = 2 * nrm
    first = min(GDN) + 1
    inj = {i: [b for b in range(NG) if GDN[b] + 1 == i] for i in range(first, NL)}; pre = {i: torch.tensor([b for b in range(NG) if GDN[b] + 1 > i], dtype=torch.long, device=dev) for i in range(first, NL)}
    def flips(rad):                                                                                             # rad [NG] radii (0 = unperturbed); returns bool [NG]
        h = Hin_out[first].expand(NG, -1).clone()
        for i in range(first, NL):
            if pre[i].numel(): h[pre[i]] = Hin_out[i][0]
            for b in inj[i]: h[b] = (Hin_out[i][0].float() + rad[b] * U[b]).to(torch.bfloat16)
            h, _ = layer(i, h, pos, C)
        lg = logits_of(h) / a.temp + G[None]
        return lg.argmax(-1) != tok_ref
    lo = torch.zeros(NG, device=dev); hi = torch.full((NG,), float('nan'), device=dev); r = r0.clone(); ne = 0; live = torch.ones(NG, dtype=torch.bool, device=dev)
    while live.any():
        f = flips(torch.where(live, r, torch.zeros_like(r))); ne += 1
        hit = live & f; hi = torch.where(hit, r, hi); lo = torch.where(live & ~f, r, lo)
        nxt = live & ~f; r = torch.where(nxt, r * 2, r); live = nxt & (r <= rmax)
    crossed = ~torch.isnan(hi)
    for _ in range(8):
        mid = torch.where(crossed, (lo + hi) / 2, torch.zeros_like(lo)); f = flips(mid); ne += 1
        hi = torch.where(crossed & f, mid, hi); lo = torch.where(crossed & ~f, mid, lo)
    rstar = torch.where(crossed, (lo + hi) / 2, torch.full_like(lo, float('nan')))
    return rstar.cpu().numpy(), crossed.cpu().numpy(), ne


def run_trace(k):
    st = torch.load(f'{a.streams}/stream{k}.pt', weights_only=False); ids = st['ids'][:a.T] if a.T else st['ids']; T = len(ids)
    C = Cache(T + 1); res = dict(trace=k, T=T); R, CR, PS = [], [], []; t0 = time.time(); tprobe = 0.0; logit_ref = []
    for pos in range(T - 1):
        tok = ids[pos]; probing = (pos >= 16 + 64) and ((pos - 16) % 32 == 0) and (not a.maxprobes or len(PS) < a.maxprobes)
        h, Hin, news = teacher_step(tok, pos, C, do_commit=not probing)
        if a.selftest and pos < a.hf: logit_ref.append(logits_of(h)[0].cpu())
        if probing:
            Hio = Hin + [h]; G = -torch.log(-torch.log(torch.rand(EMB.shape[0], generator=torch.Generator(device=dev).manual_seed(178000 + pos), device=dev).clamp_min(1e-20)))
            lg = logits_of(h)[0]; tref = int((lg / a.temp + G).argmax()); torch.cuda.synchronize(); t1 = time.time()
            rs, cr, ne = probe(pos, Hio, C, pos, G, tref, 178000 + pos); torch.cuda.synchronize(); tprobe += time.time() - t1
            R.append(rs); CR.append(cr); PS.append(pos)
            for i in range(NL): commit(i, news[i], pos, C)
            if len(PS) <= 4 or a.selftest and len(PS) <= 4: print(f'[b2] probe pos {pos} evals {ne} crossed {int(cr.sum())}/{NG} r* min {np.nanmin(rs) if cr.any() else float("nan"):.3g} {time.time() - t1:.2f}s', flush=True)
    torch.cuda.synchronize(); tot = time.time() - t0
    R = np.array(R); CR = np.array(CR); inv = np.where(CR, 1.0 / np.where(CR, R, 1.0) ** 2, 0.0); S = inv.mean(0)
    res.update(probes=len(PS), teacher_s=tot - tprobe, probe_s=tprobe, s_per_probe=tprobe / max(len(PS), 1), ms_per_teacher_token=(tot - tprobe) / max(T - 1, 1) * 1e3, crossed_frac=float(CR.mean()), S=S.tolist(), nS_cross=CR.mean(0).tolist())
    np.savez_compressed(f'{a.out}/b2_t{k}.npz', r=R, crossed=CR, pos=np.array(PS), S=S); json.dump(res, open(f'{a.out}/b2_t{k}.json', 'w')); print('[b2]', json.dumps({x: y for x, y in res.items() if x not in ('S', 'nS_cross')}), flush=True)
    return res, logit_ref, ids


for k in [int(x) for x in a.traces.split(',')]:
    res, lref, ids = run_trace(k)
    if a.selftest and lref:
        try:
            from transformers import AutoModelForCausalLM
            m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval(); n = len(lref)
            with torch.no_grad(): hl = m(torch.tensor([ids[:n]], device=dev)).logits[0].float().cpu()
            mine = torch.stack(lref); top1 = float((mine.argmax(-1) == hl.argmax(-1)).float().mean()); mx = float((mine - hl).abs().max())
            print(f'[b2 selftest] teacher vs HF over {n} tokens: top-1 agreement {top1:.4f}, max|dlogit| {mx:.3f}, mean|dlogit| {float((mine - hl).abs().mean()):.4f}', flush=True)
        except Exception as e: print('[b2 selftest] HF comparison failed:', repr(e)[:300], flush=True)
