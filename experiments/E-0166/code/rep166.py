"""E-0166 rep166: common-control replay of single heads at widths 2,3,4,6,8 with the FROZEN codec ref163.step (state and queue apart, PW-S8).
Inputs: captured full-precision-state-run inputs of E-0165 (cap/, read only). Per layer: sampled heads x 5 widths = pseudo-heads P; chains
 Q  full codec (RF.step) on P pseudo-heads (prompt-end fit as in the codec),
 D  queue-error-alone chain on the nh heads: same RF.step with the tile fit replaced by identity (no tile rounding at all; start from the exact S0). The queue does not depend on O or the width, so D is width free,
 F  fp32 chain on the nh heads (reference).
Logical state S = tile + sum_j Pq_j (x) Vq_j. Checkpoints (tokens processed) 1024..16384; reads every 32 steps (aligned to the checkpoints), binned by the 1024-token window ending at the checkpoint.
usage: rep166.py --layers 0,1 --traces 0..11 --capdir D --out D --heads heads166.json [--steps N] [--check]"""
import sys, os, time, json, argparse
sys.path.insert(0, '/SSD/actquant_rloop/E-0163/code')
import numpy as np, torch
import ref163 as RF
p = argparse.ArgumentParser()
p.add_argument('--layers', required=True); p.add_argument('--traces', required=True); p.add_argument('--capdir', required=True); p.add_argument('--out', required=True)
p.add_argument('--heads', required=True); p.add_argument('--plan', default='/SSD/actquant_rloop/E-0128/p73/conv/plan_HX1017.pt'); p.add_argument('--wtn', required=True)
p.add_argument('--T0', type=int, default=16384); p.add_argument('--steps', type=int, default=0); p.add_argument('--check', action='store_true'); p.add_argument('--tag', default='')
a = p.parse_args()
dev = 'cuda'; M = 8; KD = 128; HD = 32; NIN = 16; T = a.T0
CP = [1024, 2048, 4096, 8192, 16384]; WID = [2, 3, 4, 6, 8]; NH_B = 48; HLO, HHI = 1e-3, 1e3
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def norm_pre(q, k, Kd, Hn):
    return q.float() * Kd ** -0.5, k.float()


RF.norm_qk = norm_pre
FIT0 = RF.fit_parts


def fit_id(x, bits, w, group=32):
    return x, None, None, None


def Aop(x, k, beta, a_):
    kx = (k[..., :, None] * x).sum(-2)
    return a_[..., None, None] * (x - beta[..., None, None] * k[..., :, None] * kx[..., None, :])


def fp_step(S, q, k, v, g, beta):
    qf = q * KD ** -0.5; S = Aop(S, k, beta, g.exp()) + (beta[..., None] * k)[..., :, None] * v[..., None, :]
    return S, torch.einsum('nhkv,nhk->nhv', S, qf)


def gnorm(o, z, nw, eps):
    return o * torch.rsqrt((o * o).mean(-1, keepdim=True) + eps) * nw * torch.nn.functional.silu(z)


def logical(O, Pq, Vq):
    return O.double() + torch.einsum('nmhk,nmhv->nhkv', Pq.double(), Vq.double())


def qstep(O, Pq, Vq, q, k, v, g, b, bits, w, nofit):
    RF.fit_parts = fit_id if nofit else FIT0
    try: r = RF.step(O, Pq, Vq, q, k, v, g, b, bits, w)
    finally: RF.fit_parts = FIT0
    Pq = torch.stack([r['Rr'][i + 1][0] for i in range(M - 1)] + [r['pc'][0]], 1); Vq = torch.cat([Vq[:, 1:], r['vc'][0][:, None]], 1)
    return r, r['On'], Pq, Vq


H = json.load(open(a.heads)); SAMP = [tuple(x) for x in H['sampled']]; FB = [tuple(x) for x in H['feedback']]
plan = torch.load(a.plan, map_location='cpu', weights_only=False); keys = sorted(plan['plan']); WTN = torch.load(a.wtn, map_location='cpu', weights_only=False)
TR = [int(x) for x in a.traces.split(',')]; N = len(TR); os.makedirs(a.out, exist_ok=True)
SP = {}


def spacing(zz, bits_p):
    """level spacing per width from the first fit: min gap between unique signed levels."""
    for b in WID:
        m = bits_p == b
        if b in SP or not m.any(): continue
        u = torch.unique(zz[:, m].flatten()); SP[b] = float((u[1:] - u[:-1]).min()); print(f'[rep] width {b} levels {u.numel()} min {float(u.min())} max {float(u.max())} spacing {SP[b]}', flush=True)


def run_layer(j):
    t00 = time.time()
    hs = sorted(set([h for (l, h) in SAMP if l == j] + [h for (l, h) in FB if l == j])); nh = len(hs); P = nh * len(WID)
    hp = torch.tensor([h for h in hs for b in WID], device=dev); bp = torch.tensor([b for h in hs for b in WID], device=dev, dtype=torch.int32)   # pseudo-head -> head, width
    hsd = torch.tensor(hs, device=dev); ph = torch.tensor([i for i in range(nh) for b in WID], device=dev)                                             # pseudo-head -> index in hs
    C = [torch.load(f'{a.capdir}/t{k}_L{j}.pt', map_location='cpu', weights_only=False) for k in TR]
    def sel(n, idx): return torch.stack([c[n][:T][:, idx] for c in C]).to(dev)
    kvi = (hsd // 2).cpu()                                                                                          # k/q head of v head h (GQA 16 -> 32)
    Qe = sel('q', kvi).float(); Ke = sel('k', kvi).float(); Ve = sel('v', hsd.cpu()).float(); Ge = sel('g', hsd.cpu()); Be = sel('beta', hsd.cpu())    # [N,T,nh,...]
    Z = torch.stack([c['z'][:T].view(T, HD, KD)[:, hsd.cpu()] for c in C]).to(dev)                              # bf16 [N,T,nh,128]
    S0 = torch.stack([c['S0'][hsd.cpu()] for c in C]).to(dev).transpose(-1, -2).contiguous(); del C                # [N,nh,K,V]
    w_all = plan['plan'][keys[j]][1].float().to(dev); w_p = w_all[hp].contiguous(); w_h = w_all[hsd].contiguous()
    nw = WTN[('norm', j)]['w'].to(dev); eps = WTN[('norm', j)]['eps']; WT = WTN[j].to(dev).view(HD, KD, 2560)[hsd]
    bits_h = torch.full((nh,), 8, dtype=torch.int32, device=dev)                                                  # D chain: widths unused (fit replaced)
    O, zz0 = None, None
    O, rf0, cc0, zz0 = FIT0(S0[:, ph].contiguous(), bp, w_p)                                                       # prompt-end encode at each width
    spacing(zz0, bp)
    spv = torch.tensor([SP[int(b)] for b in bp.tolist()], device=dev).view(1, P, 1, 1)
    Pq = torch.zeros(N, M, P, KD, device=dev); Vq = torch.zeros(N, M, P, KD, device=dev)
    OD = S0.clone(); PqD = torch.zeros(N, M, nh, KD, device=dev); VqD = torch.zeros(N, M, nh, KD, device=dev)
    Sf = S0.clone()
    nC = len(CP); cpi = {c - 1: i for i, c in enumerate(CP)}
    out = {k: np.zeros((N, P, nC)) for k in ('A', 'tan2', 'Aown', 'cross', 'Edec', 'own2', 'full2')}
    out.update({k: np.zeros((N, nh, nC)) for k in ('AD', 'tan2D', 'fnorm2', 'D2')})
    rd = {k: torch.zeros(N, P, nC, device=dev, dtype=torch.float64) for k in ('eq', 'eown')}
    rdD = {k: torch.zeros(N, nh, nC, device=dev, dtype=torch.float64) for k in ('eD', 'ref')}
    Ed = torch.zeros(N, P, device=dev, dtype=torch.float64)
    NB = 64; hb = torch.linspace(np.log(HLO), np.log(HHI), NB + 1, device=dev)
    st = {k: torch.zeros(N, P, nC, device=dev, dtype=torch.float64) for k in ('r2', 'step2', 'cnt', 'below1', 'mov2', 'rf_cc')}
    hist = torch.zeros(N, P, nC, NB, device=dev, dtype=torch.float64)
    nsteps = a.steps if a.steps else T - NIN; tend = NIN + nsteps
    torch.cuda.synchronize(); t0 = time.time()
    for t in range(NIN, tend):
        bi = next((i for i, c in enumerate(CP) if t < c), nC - 1)                                                     # window bin containing token t
        q_, k_, v_, g_, b_ = Qe[:, t], Ke[:, t], Ve[:, t], Ge[:, t], Be[:, t]
        r, On, Pq, Vq = qstep(O, Pq, Vq, q_[:, ph], k_[:, ph], v_[:, ph], g_[:, ph], b_[:, ph], bp, w_p, False)
        rD, OD_n, PqD, VqD = qstep(OD, PqD, VqD, q_, k_, v_, g_, b_, bits_h, w_h, True)
        Sf, of = fp_step(Sf, q_, k_, v_, g_, b_)
        res = (On - r['Om'])                                                                                          # one re-rounding residual [N,P,K,V]
        r2 = res.double().pow(2).sum((-1, -2)); Ed = (g_[:, ph].double().exp() ** 2) * Ed + r2                         # injected energies through the decay alone
        if t % 5 == 0 and bi < nC:
            stp = r['rf'] * r['cc'][:, :, None, :] * spv; ok = stp > 0
            mv = (r['Om'] - O).abs() / stp.clamp_min(1e-30)
            st['r2'][:, :, bi] += r2; st['step2'][:, :, bi] += (stp.double() ** 2).sum((-1, -2)); st['cnt'][:, :, bi] += ok.double().sum((-1, -2))
            st['below1'][:, :, bi] += ((mv < 1) & ok).double().sum((-1, -2)); st['mov2'][:, :, bi] += 1
            lm = mv.clamp_min(1e-30).log()
            bidx = ((lm - hb[0]) / (hb[1] - hb[0])).floor().clamp(0, NB - 1).long()
            hh = torch.zeros(N * P, NB, device=dev, dtype=torch.float64); hh.scatter_add_(1, torch.where(ok, bidx, torch.zeros_like(bidx)).reshape(N * P, -1), ok.reshape(N * P, -1).double()); hist[:, :, bi] += hh.view(N, P, NB)
        O, OD = On, OD_n
        if (t + 1) % 32 == 0 and bi < nC:                                                                              # read (aligned to the checkpoints)
            zt = Z[:, t].float()
            gq = gnorm(r['o'], zt[:, ph], nw, eps); gD = gnorm(rD['o'], zt, nw, eps); gf = gnorm(of, zt, nw, eps)
            yq = torch.einsum('npv,pvo->npo', gq.double(), WT[ph].double())
            yD = torch.einsum('nhv,hvo->nho', gD.double(), WT.double()); yf = torch.einsum('nhv,hvo->nho', gf.double(), WT.double())
            rd['eq'][:, :, bi] += (yq - yf[:, ph]).pow(2).sum(-1); rd['eown'][:, :, bi] += (yq - yD[:, ph]).pow(2).sum(-1)
            rdD['eD'][:, :, bi] += (yD - yf).pow(2).sum(-1); rdD['ref'][:, :, bi] += yf.pow(2).sum(-1)
        if t in cpi:
            ci = cpi[t]
            Sq = logical(O, Pq, Vq); SD = logical(OD, PqD, VqD); SF = Sf.double()
            def tan2(Sx, Sr):
                e = Sx - Sr; nr = Sr.pow(2).sum((-1, -2)); ip = (e * Sr).sum((-1, -2)); e2 = e.pow(2).sum((-1, -2))
                perp = (e2 - ip ** 2 / nr).clamp_min(0); return perp * nr / (nr + ip) ** 2, e2 / nr
            SFp, SDp = SF[:, ph], SD[:, ph]
            tq, Aq = tan2(Sq, SFp); tD, AD_ = tan2(SD, SF)
            eown = Sq - SDp; eD = SDp - SFp; nr = SFp.pow(2).sum((-1, -2))
            out['A'][:, :, ci] = Aq.cpu().numpy(); out['tan2'][:, :, ci] = tq.cpu().numpy(); out['Aown'][:, :, ci] = (eown.pow(2).sum((-1, -2)) / nr).cpu().numpy()
            out['cross'][:, :, ci] = ((eown * eD).sum((-1, -2)) / nr).cpu().numpy(); out['Edec'][:, :, ci] = (Ed / nr).cpu().numpy()
            out['own2'][:, :, ci] = eown.pow(2).sum((-1, -2)).cpu().numpy(); out['full2'][:, :, ci] = (Sq - SFp).pow(2).sum((-1, -2)).cpu().numpy()
            out['AD'][:, :, ci] = AD_.cpu().numpy(); out['tan2D'][:, :, ci] = tD.cpu().numpy(); out['fnorm2'][:, :, ci] = SF.pow(2).sum((-1, -2)).cpu().numpy(); out['D2'][:, :, ci] = (SD - SF).pow(2).sum((-1, -2)).cpu().numpy()
        if a.check and t == NIN + 199:
            torch.cuda.synchronize(); print(f'[rep] layer {j} 200 chain steps {time.time() - t0:.2f}s', flush=True); break
    torch.cuda.synchronize(); chain_s = time.time() - t0
    np.savez_compressed(f'{a.out}/L{j}{a.tag}.npz', hs=np.array(hs), widths=np.array(WID), cps=np.array(CP), bp=bp.cpu().numpy(), ph=ph.cpu().numpy(), spacing=np.array([SP[b] for b in WID]),
                        **{k: v for k, v in out.items()}, **{'rd_' + k: v.cpu().numpy() for k, v in rd.items()}, **{'rdD_' + k: v.cpu().numpy() for k, v in rdD.items()},
                        **{'st_' + k: v.cpu().numpy() for k, v in st.items()}, hist=hist.cpu().numpy(), hedges=hb.cpu().numpy(), Ed=Ed.cpu().numpy())
    print('[rep]', json.dumps(dict(layer=j, nh=nh, P=P, chain_s=chain_s, steps=nsteps, total_s=time.time() - t00)), flush=True)
    return dict(O=O, Pq=Pq, Vq=Vq, Qe=Qe, Ke=Ke, Ve=Ve, Ge=Ge, Be=Be, ph=ph, bp=bp, w_p=w_p, hs=hs)


if __name__ == '__main__':
    for j in [int(x) for x in a.layers.split(',')]:
        run_layer(j)
