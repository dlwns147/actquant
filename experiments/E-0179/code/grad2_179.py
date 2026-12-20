"""E-0179 S1 (grad2_179.py) = grad179 + g3 (repeat-continuation mass) + g4 (pivot-word mass) readouts + per-read features. Original docstring:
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



PIV_WORDS = [' Wait', 'Wait', ' But', 'But', ' Alternatively', 'Alternatively', ' Hmm', 'Hmm']
TOK = AutoTokenizer.from_pretrained(a.model)
PIV = []
for w_ in PIV_WORDS:
    e_ = TOK.encode(w_, add_special_tokens=False)
    if len(e_) == 1 and e_[0] not in PIV: PIV.append(e_[0])
PIV_T = torch.tensor(PIV, device=dev); TOPK, TOPP = 20, 0.95        # production sampler (E-0068 sampler.py): temperature 1.0, top_k 20, top_p 0.95, min_p 0
EPS_M = 1e-4


def rep_set(arr, t):
    """tokens that would extend the longest earlier suffix match of arr[..t]: candidates s<t with arr[s-3..s]==arr[t-3..t] (4-gram), keep those with the longest match length L(s) (s-L+1..s == t-L+1..t, capped 512), Rep = {arr[s+1]}."""
    if t < 3: return [], 0, 0
    c = np.where((arr[3:t] == arr[t]) & (arr[2:t - 1] == arr[t - 1]) & (arr[1:t - 2] == arr[t - 2]) & (arr[0:t - 3] == arr[t - 3]))[0] + 3
    if len(c) == 0: return [], 0, 0
    Ls = []
    for s_ in c:
        L = 4
        while L < 512 and s_ - L >= 0 and arr[s_ - L] == arr[t - L]: L += 1
        Ls.append(L)
    Lm = max(Ls); return sorted({int(arr[s_ + 1]) for s_, L in zip(c, Ls) if L == Lm}), len(c), Lm


def loop_flags(arr, n=64, win=512):
    """rep64[e] = the n-gram ending at e occurred earlier (ending at e' < e); loop[t] = any rep64[e], e in (t-win, t]."""
    T_ = len(arr); seen = {}; rp = np.zeros(T_, bool)
    for e in range(n - 1, T_):
        key = hash(arr[e - n + 1:e + 1].tobytes())
        if key in seen:
            if (arr[e - n + 1:e + 1] == arr[seen[key] - n + 1:seen[key] + 1]).all(): rp[e] = True
        else: seen[key] = e
    cs = np.concatenate([[0], np.cumsum(rp)]); return rp, cs                     # window sum via prefix sums


def objs34(lg, rs):
    lse = torch.logsumexp(lg, -1)[0]; lm = math.log(EPS_M)
    o3 = torch.logaddexp(torch.logsumexp(lg[0, torch.tensor(rs, device=dev)], -1) - lse, torch.tensor(lm, device=dev)) if rs else None
    o4 = torch.logaddexp(torch.logsumexp(lg[0, PIV_T], -1) - lse, torch.tensor(lm, device=dev))
    return o3, o4


def support_info(lgv):
    v, ix = torch.topk(lgv, TOPK); p = torch.softmax(v, -1); cb = torch.cumsum(p, -1) - p; keep = cb < TOPP; keep[0] = True
    hit = (ix == CLOSE).nonzero()
    if len(hit) == 0 or not bool(keep[int(hit[0, 0])]): return False, 0.0
    return True, float(p[int(hit[0, 0])] / p[keep].sum())


def run_trace(k):
    st = torch.load(f'{a.streams}/stream{k}.pt', weights_only=False); ids = st['ids'][:a.T] if a.T else st['ids']; T = len(ids); arr = np.array(ids, np.int64)
    rpos = RP.read_positions(T)
    if a.maxreads: rpos = rpos[:a.maxreads]
    rset = {t: i for i, t in enumerate(rpos)}; nR = len(rpos)
    C = Cache(T + 1); GG = np.zeros((4, NG, nR, D), np.float32); am_t = np.zeros(nR, bool)
    names = ['p_close', 'rank', 'in_support', 'p_support', 'boundary', 'loop', 'tfrac', 'n_cand', 'rep_L', 'n_rep', 'rep_hit', 'p_rep', 'p_piv', 'tok']
    FT = {n: np.zeros(nR, np.float64) for n in names}
    rp, cs = loop_flags(arr); btxt = {}
    top1_all = n_all = 0; res = dict(trace=k, T=T, n_reads=nR, close_id=CLOSE, piv_ids=PIV, piv_words=[TOK.decode([x]) for x in PIV]); t0 = time.time(); tg = 0.0; fd = None
    last = (rpos[-1] if nR else -1); assert last < T - 1, (last, T)
    for pos in range(min(T - 1, last + 1) if nR else 0):
        tok = ids[pos]
        if pos in rset:
            r = rset[pos]; torch.cuda.synchronize(); t1 = time.time()
            o1, o2, hs, lg = grad_forward(tok, pos, C)
            rs, ncand, rL = rep_set(arr, pos); o3, o4 = objs34(lg, rs)
            outs = [o1, o2] + ([o3] if o3 is not None else []) + [o4]
            grs = [torch.autograd.grad(o, hs, retain_graph=(i < len(outs) - 1)) for i, o in enumerate(outs)]
            idx_o = [0, 1] + ([2] if o3 is not None else []) + [3]
            for gi, ki in zip(grs, idx_o): GG[ki, :, r] = torch.stack([x[0] for x in gi]).cpu().numpy()
            with torch.no_grad():
                lgv = lg[0].detach(); lse = torch.logsumexp(lgv, -1); pcl = float((lgv[CLOSE] - lse).exp()); rank = int((lgv > lgv[CLOSE]).sum()); ins, ps = support_info(lgv)
                FT['p_close'][r] = pcl; FT['rank'][r] = rank; FT['in_support'][r] = ins; FT['p_support'][r] = ps; FT['n_cand'][r] = ncand; FT['rep_L'][r] = rL; FT['n_rep'][r] = len(rs)
                FT['rep_hit'][r] = int(ids[pos + 1] in rs); FT['p_rep'][r] = float((torch.logsumexp(lgv[torch.tensor(rs, device=dev)], -1) - lse).exp()) if rs else 0.0
                FT['p_piv'][r] = float((torch.logsumexp(lgv[PIV_T], -1) - lse).exp()); FT['tfrac'][r] = pos / T; FT['tok'][r] = tok
                if tok not in btxt: btxt[tok] = TOK.decode([tok])
                FT['boundary'][r] = btxt[tok].endswith(('\n', '.', '?', '!', '}')); FT['loop'][r] = (cs[pos + 1] - cs[max(pos - 512 + 1, 0)]) > 0
            am_t[r] = int(lgv.argmax()) == ids[pos + 1]
            if a.fd and fd is None and r >= a.fd_pos and rs:
                fd = fd_check(tok, pos, C, a.fd_layer, [GG[ki, a.fd_layer, r] for ki in range(4)], rs); fd['read_index'] = r; fd['rep_set'] = rs[:8]
                print('[grad2] FD', json.dumps(fd), flush=True)
            torch.cuda.synchronize(); tg += time.time() - t1; del hs, o1, o2, o3, o4, grs
        h = teacher_step(tok, pos, C)
        with torch.no_grad():
            at = int(logits_of(MT, h)[0].argmax()); top1_all += int(at == ids[pos + 1]); n_all += 1
        if (pos + 1) % 2048 == 0: print(f'[grad2] t{k} pos {pos + 1}/{T} {time.time() - t0:.0f}s (grad {tg:.0f}s)', flush=True)
    torch.cuda.synchronize(); tot = time.time() - t0
    res.update(total_s=tot, grad_s=tg, teacher_s=tot - tg, argmax_match_teacher_reads=float(am_t.mean()) if nR else None, argmax_match_teacher_all=top1_all / max(n_all, 1),
               p_close_mean=float(FT['p_close'].mean()), n_rep_nonempty=int((FT['n_rep'] > 0).sum()), in_support_frac=float(FT['in_support'].mean()), loop_frac=float(FT['loop'].mean()), boundary_frac=float(FT['boundary'].mean()),
               g_rms=[float(np.sqrt((GG[i] ** 2).mean())) for i in range(4)], fd=fd, ids_sha256=hashlib.sha256(np.array(ids, np.int64).tobytes()).hexdigest())
    torch.save(dict(g=torch.from_numpy(GG[0]), g2=torch.from_numpy(GG[1]), g3=torch.from_numpy(GG[2]), g4=torch.from_numpy(GG[3]), pos=torch.tensor(rpos), features={n: torch.from_numpy(v) for n, v in FT.items()},
                    feature_notes=dict(rank='0-based rank of </think> among all logits', in_support='in top_k=20 and top_p=0.95 (T=1) support of the production sampler', p_support='renormalised prob after top_k/top_p', boundary='decoded ids[t] ends with \\n . ? ! }',
                    loop='a 64-gram ending in (t-512, t] repeats an earlier 64-gram', rep_hit='next stream token in Rep(t)', p_rep='raw softmax mass of Rep(t)', p_piv='raw softmax mass of Piv', tok='ids[t]'),
                    nin=RP.NIN, stride=RP.STRIDE, T=T, trace=k, sampler=dict(temperature=1.0, top_k=TOPK, top_p=TOPP, min_p=0.0)), f'{a.out}/grad_t{k}.pt')
    json.dump(res, open(f'{a.out}/grad_t{k}.json', 'w')); print('[grad2]', json.dumps({x: y for x, y in res.items() if x != 'fd'}), flush=True)


def fd_check(tok, pos, C, jl, gs, rs):
    """directional-derivative check of g..g4 at GDN layer jl output (central differences of the SAME smooth fp32 function, perturbation added after decoder layer GDN[jl])."""
    dl = GDN[jl]; gen = torch.Generator(device=dev); gen.manual_seed(1790); u = torch.randn(D, generator=gen, device=dev); u = u / u.norm(); gt = [torch.from_numpy(x).to(dev) for x in gs]
    _, _, hs0, _ = grad_forward(tok, pos, C, want_grad=False); out = dict(layer=jl, decoder_layer=dl, pos=pos)
    def vals(inj):
        o1, o2, _, lg = grad_forward(tok, pos, C, inject=inj, want_grad=False); o3, o4 = objs34(lg, rs); return [o1, o2, o3, o4]
    for name, uu in (('rand', u), ('g3dir', gt[2] / gt[2].norm()), ('g4dir', gt[3] / gt[3].norm())):
        for rel in (1e-3, 1e-2):
            e = rel * 8.0; vp = vals((dl, e * uu)); vm = vals((dl, -e * uu)); d = {}
            for i in range(4):
                fdv = float((vp[i] - vm[i]) / (2 * e)); ad = float((gt[i] * uu).sum()); d[f'g{i + 1}'] = dict(fd=fdv, ad=ad, rel_err=abs(fdv - ad) / (abs(ad) + 1e-30))
            out[f'{name}_e{rel:g}'] = d
    return out


for k in [int(x) for x in a.traces.split(',')]: run_trace(k)
