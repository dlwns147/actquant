"""E-0128 p61 (b)/(c): cak1 step-8 one-step estimates for the short stride-1 decode windows of p61. HF model (W4 checkpoint, bf16), the 128 p47 windows (p47/calib_wt2_ids.pt, 2048 tokens).
Decode window = the last D tokens (D in {32, 128}); the state is rounded at the prefill end (t = 2048 - D tokens processed) and after every decode token (t = 2049 - D ... 2047; the state after the last token is never read).
Gradient: model-sampled labels (K independent draws y_t ~ q_t of the model itself, p57's pseudo-label channel), summed CE over the D scored tokens (rows [-D:]), writeback adjoint G^wb_t (Eq. 6 recursion, only t >= 2048-128 kept).
 (b) REFERENCE trace: S_t = unquantized fp32 delta-rule state of the layer, e_t = fit(S_t, width b) - S_t (statequant.step_quant.fit = the GGA row/column codec; NO PW queue), cw_ref = sum_kv (G^wb_t e_t)^2 summed over the D events,
     mean over draws.  Eq. 8 prediction of a group's JSD cost: 0.25 * 0.5 * cw / D per token (JSD ~ KL / 4).
 (c) DEPLOYED-LIKE trajectory (first --nsim windows): FIXED layer inputs (q,k,v,beta,a of the reference run: the layer's own state path is the only thing quantized; downstream layers' input shifts are NOT modelled),
     start at fit(S_{2048-D}) and re-round EVERY token: S~ <- fit(a S~ + beta k (v - k^T a S~)^T); e~_t = S~_t - (a S~_{t-1} + write); cw_dep = sum (G_ref^wb_t e~_t)^2 (G from the reference run).
 phi = share of (kv) coordinates with |write| < Delta/2, write = beta k (v - k^T a S_prev)^T, Delta = (max-min over each row group of 32 columns of the full state)/(2^b - 1) (a PROXY of the codec step: the codec's own
     row/column scales are not exposed; the PW queue is not modelled).  phi_ref on the reference trajectory, phi_dep on the deployed-like one.
Also stored: mean decay a = exp(log decay) per head (all tokens and last 128) for the share of heads whose memory window 1/(1-gamma) exceeds D.
usage: python calib161.py --model <W4 hf dir> --corpus p47/calib_wt2_ids.pt --out p61/calib161.npz [--K 2] [--n 128] [--nsim 64]"""
import argparse, json, time
import numpy as np, torch
from transformers import AutoModelForCausalLM
from statequant.step_quant import fit, impact_factors, row_impact, _normalised_inputs
from statequant.patch import _LAYER, _patched
from statequant.schedule import Schedule
from statequant.families import Piece

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--corpus", required=True); p.add_argument("--out", required=True); p.add_argument("--K", type=int, default=2)
p.add_argument("--n", type=int, default=128); p.add_argument("--nsim", type=int, default=64); p.add_argument("--Ds", default="32,128"); p.add_argument("--widths", default="2,3,4")
p.add_argument("--seed", type=int, default=1234); p.add_argument("--gamma", type=float, default=0.25); p.add_argument("--group", type=int, default=32)
a = p.parse_args()
DS = [int(x) for x in a.Ds.split(',')]; WS = [int(x) for x in a.widths.split(',')]; DM = max(DS); K = a.K
calib = torch.load(a.corpus)[:a.n]; T = calib.shape[1]; assert T == 2048
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
dev = next(model.parameters()).device; emb = model.get_input_embeddings()
T0 = T - DM                                                                     # first event (tokens processed) kept
recs = {}


class Recorder:
    def __init__(self, orig, sch, bnd, pos, fam, op): self.orig, self.fam, self.op = orig, fam, op

    def __call__(self, *args, **kw):
        out = self.orig(*args, **kw); kw = {**dict(zip(self.op.positional, args)), **kw}; o = out[0] if isinstance(out, tuple) else out
        if o.requires_grad: o.retain_grad()
        recs[_LAYER.get()] = (kw, o, self.fam); return out


def ctx(): return _patched(model, Schedule(prefill=1 << 30, decode=1, buffer_bits=0), None, carry=lambda *a_: Recorder(*a_))


def inputs(layer):
    kw, o, fam = recs[layer]; pc = Piece(kw, fam, layer); q, k, lg, beta = _normalised_inputs(pc); v = pc.inputs()['v'].float()
    return q[0].float(), k[0].float(), v[0], beta[0].float(), lg[0].float().exp()


# ---- pass 1: impact factors (forward only)
t0 = time.time(); omega, count = {}, {}
with torch.no_grad(), ctx():
    for i in range(len(calib)):
        recs.clear(); model(inputs_embeds=emb(calib[i:i + 1].to(dev)), use_cache=False)
        for layer in recs:
            kw, o, fam = recs[layer]; pc = Piece(kw, fam, layer); q, k, lg, beta = _normalised_inputs(pc)
            omega[layer] = omega.get(layer, 0) + row_impact(q[0], k[0], lg[0], beta[0]).double().sum(0).cpu(); count[layer] = count.get(layer, 0) + q.shape[1]
names = sorted(omega); NL = len(names); Wf = {l: impact_factors(omega[l] / count[l], a.gamma).to(dev) for l in names}
print(f'pass1 {time.time() - t0:.0f}s layers {NL}', flush=True)
H = Wf[names[0]].shape[0]; NW_ = len(WS); ND = len(DS)
cw_ref = np.zeros((len(calib), ND, NL, H, NW_), np.float32); cw_dep = np.full((len(calib), ND, NL, H, NW_), np.nan, np.float32)
phi_ref = np.zeros_like(cw_ref); phi_dep = np.full_like(cw_ref, np.nan); gam_all = np.zeros((len(calib), NL, H), np.float32); gam_last = np.zeros_like(gam_all)
cfgs = [(D, k) for D in DS for k in range(K)]; V = len(cfgs)
vidx = {D: [j for j, c in enumerate(cfgs) if c[0] == D] for D in DS}


def groupdelta(S, b):
    """proxy codec step: (max - min over 32-column groups of each row) / (2^b - 1); S [..., dk, dv] -> same shape"""
    g = S.reshape(*S.shape[:-1], S.shape[-1] // a.group, a.group); d = (g.amax(-1) - g.amin(-1)) / (2 ** b - 1)
    return d.repeat_interleave(a.group, -1)


def analyse(i, grads):
    for li, layer in enumerate(names):
        q0, k0, v0, b0, a_ = inputs(layer); w = Wf[layer]
        g = torch.cat([gg[0] for gg in grads[layer]], 1)                           # [T, V*H, dv]
        gam_all[i, li] = a_.mean(0).cpu().numpy(); gam_last[i, li] = a_[-DM:].mean(0).cpu().numpy()
        S = torch.zeros(H, k0.shape[-1], v0.shape[-1], device=dev); Sev, Wev = [], []
        for t in range(T):
            Sa = a_[t][:, None, None] * S; u = b0[t][:, None] * (v0[t] - torch.einsum('hkv,hk->hv', Sa, k0[t])); Wt = k0[t][:, :, None] * u[:, None, :]; S = Sa + Wt
            if t + 1 >= T0 and t + 1 <= T - 1: Sev.append(S.clone()); Wev.append(Wt)
        Sev = torch.stack(Sev); Wev = torch.stack(Wev); NE = Sev.shape[0]               # event j <-> t = T0 + j tokens processed, j = 0 .. DM - 1
        rep = lambda x: torch.cat([x] * V, 1); qr, kr, br, ar = rep(q0), rep(k0), rep(b0), rep(a_)
        G = torch.zeros(V * H, k0.shape[-1], v0.shape[-1], device=dev); Gs = [None] * NE
        for t in range(T, T0 - 1, -1):
            if t <= T - 1: Gs[t - T0] = G.clone()
            if t == T0: break
            J = qr[t - 1][:, :, None] * g[t - 1][:, None, :] + G; kk = kr[t - 1]
            J = J - br[t - 1][:, None, None] * kk[:, :, None] * torch.einsum('hk,hkv->hv', kk, J)[:, None, :]; G = ar[t - 1][:, None, None] * J
        Gst = torch.stack(Gs).view(NE, V, H, *Gs[0].shape[1:])                       # [NE, V, H, dk, dv]
        del Gs
        for wi, b in enumerate(WS):
            x = Sev.reshape(1, NE * H, *Sev.shape[2:]); e = (fit(x, torch.full((NE * H,), b, dtype=torch.long, device=dev), w.repeat(NE, 1), a.group) - x)[0].view_as(Sev)
            cw = (Gst * e[:, None]).square().sum((-1, -2))                           # [NE, V, H]
            ph = (Wev.abs() < groupdelta(Sev, b) / 2).float().mean((-1, -2))         # [NE, H]
            for di, D in enumerate(DS):
                sel = slice(NE - D, NE); cw_ref[i, di, li, :, wi] = cw[sel][:, vidx[D]].mean(1).sum(0).cpu().numpy(); phi_ref[i, di, li, :, wi] = ph[sel].mean(0).cpu().numpy()
            del e, cw
        if i < a.nsim:
            for wi, b in enumerate(WS):
                bits = torch.full((H,), b, dtype=torch.long, device=dev)
                for di, D in enumerate(DS):
                    j0 = NE - D; Sq = fit(Sev[j0][None], bits, w, a.group)[0]; e = Sq - Sev[j0]
                    acc = (Gst[j0][vidx[D]] * e[None]).square().sum((-1, -2)).mean(0); phs = []
                    for j in range(j0 + 1, NE):
                        t = T0 + j - 1; Sa = a_[t][:, None, None] * Sq; u = b0[t][:, None] * (v0[t] - torch.einsum('hkv,hk->hv', Sa, k0[t])); Wd = k0[t][:, :, None] * u[:, None, :]; Sf = Sa + Wd
                        Sq = fit(Sf[None], bits, w, a.group)[0]; e = Sq - Sf
                        acc = acc + (Gst[j][vidx[D]] * e[None]).square().sum((-1, -2)).mean(0); phs.append((Wd.abs() < groupdelta(Sf, b) / 2).float().mean((-1, -2)))
                    cw_dep[i, di, li, :, wi] = acc.cpu().numpy(); phi_dep[i, di, li, :, wi] = torch.stack(phs).mean(0).cpu().numpy() if phs else np.nan
        del Sev, Wev, Gst


def save():
    np.savez(a.out, cw_ref=cw_ref, cw_dep=cw_dep, phi_ref=phi_ref, phi_dep=phi_dep, gam_all=gam_all, gam_last=gam_last, Ds=np.array(DS), widths=np.array(WS), names=np.array(names), K=K, nsim=a.nsim, n=len(calib))


rng = torch.Generator(device=dev).manual_seed(a.seed); t1 = time.time()
with torch.enable_grad(), ctx():
    for p_ in model.parameters(): p_.requires_grad_(False)
    for i in range(len(calib)):
        recs.clear(); ts = time.time(); idv = calib[i:i + 1].to(dev)
        x = emb(idv).detach().requires_grad_(True); lg = model(inputs_embeds=x, use_cache=False).logits[0, :-1].float()
        with torch.no_grad(): pr = torch.softmax(lg, -1); labs = [torch.multinomial(pr, 1, generator=rng)[:, 0] for _ in range(K)]
        grads = {l: [] for l in recs}
        for ci, (D, k) in enumerate(cfgs):
            loss = torch.nn.functional.cross_entropy(lg[-D:], labs[k][-D:], reduction='sum'); loss.backward(retain_graph=(ci < V - 1))
            for l, (kw, o, fam) in recs.items(): grads[l].append(o.grad.detach().float().clone()); o.grad = None
        with torch.no_grad(): analyse(i, grads)
        del lg, pr, x, grads
        print(f'win {i} {time.time() - ts:.1f}s total {time.time() - t1:.0f}s', flush=True)
        if i % 16 == 15: save()
save(); print('done', time.time() - t0, flush=True)
