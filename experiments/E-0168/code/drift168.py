"""E-0168 p3 drift table for A1 (derived from E-0166 rep166.py; same frozen codec ref163.step, common head inputs for every width).
Per layer: all 32 heads x requested widths = pseudo-heads P; Q chain = full codec (RF.step) on P; F chain = fp32 recurrence on the 32 heads.
Every 1024 tokens (1024..16384) records ln||S_logical_q|| - ln||S_fp32|| (S_logical = tile + sum Pq (x) Vq), plus relative error^2. Traces shorter than 16384
are zero-padded (k=v=beta=g=0 = identity update); their checkpoints beyond their own length are ignored by the analysis (field 'lens').
usage: drift168.py --layers 0,1 --traces 0,1 --lens 16384,.. --capdir D --out D --wtn WT --widths 2,3 [--steps N]"""
import sys, os, time, json, argparse
sys.path.insert(0, '/SSD/actquant_rloop/E-0163/code')
import numpy as np, torch
import ref163 as RF
p = argparse.ArgumentParser()
p.add_argument('--layers', required=True); p.add_argument('--traces', required=True); p.add_argument('--lens', default=''); p.add_argument('--capdir', required=True); p.add_argument('--out', required=True)
p.add_argument('--plan', default='/SSD/actquant_rloop/E-0128/p73/conv/plan_HX1017.pt'); p.add_argument('--widths', default='2,3,4,6,8'); p.add_argument('--heads', default='')
p.add_argument('--T0', type=int, default=16384); p.add_argument('--steps', type=int, default=0); p.add_argument('--tag', default=''); p.add_argument('--chunk', type=int, default=0)
a = p.parse_args()
dev = 'cuda'; M = 8; KD = 128; HD = 32; NIN = 16; T = a.T0
CP = list(range(1024, 16385, 1024)); WID = [int(x) for x in a.widths.split(',')]
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
RF.norm_qk = lambda q, k, Kd, Hn: (q.float() * Kd ** -0.5, k.float())
FIT0 = RF.fit_parts


def Aop(x, k, beta, a_):
    kx = (k[..., :, None] * x).sum(-2)
    return a_[..., None, None] * (x - beta[..., None, None] * k[..., :, None] * kx[..., None, :])


def fp_step(S, q, k, v, g, beta):
    qf = q * KD ** -0.5; S = Aop(S, k, beta, g.exp()) + (beta[..., None] * k)[..., :, None] * v[..., None, :]
    return S


def logical(O, Pq, Vq): return O.double() + torch.einsum('nmhk,nmhv->nhkv', Pq.double(), Vq.double())


plan = torch.load(a.plan, map_location='cpu', weights_only=False); keys = sorted(plan['plan'])
TR = [int(x) for x in a.traces.split(',')]; N = len(TR); LENS = [int(x) for x in a.lens.split(',')] if a.lens else [T] * N
os.makedirs(a.out, exist_ok=True)


def run_layer(j):
    t00 = time.time(); hs = list(range(32)) if not a.heads else [int(x) for x in a.heads.split(',')]; nh = len(hs); P = nh * len(WID)
    bp = torch.tensor([b for h in hs for b in WID], device=dev, dtype=torch.int32); hsd = torch.tensor(hs, device=dev)
    ph = torch.tensor([i for i in range(nh) for b in WID], device=dev)
    C = [torch.load(f'{a.capdir}/t{k}_L{j}.pt', map_location='cpu', weights_only=False) for k in TR]
    def sel(n, idx):
        out = []
        for c, L in zip(C, LENS):
            x = c[n][:min(L, T)][:, idx]
            if x.shape[0] < T: x = torch.cat([x, torch.zeros((T - x.shape[0],) + tuple(x.shape[1:]), dtype=x.dtype)], 0)
            out.append(x)
        return torch.stack(out).to(dev)
    kvi = (hsd // 2).cpu()
    Qe = sel('q', kvi).float(); Ke = sel('k', kvi).float(); Ve = sel('v', hsd.cpu()).float(); Ge = sel('g', hsd.cpu()); Be = sel('beta', hsd.cpu())
    S0 = torch.stack([c['S0'][hsd.cpu()] for c in C]).to(dev).transpose(-1, -2).contiguous(); del C
    w_all = plan['plan'][keys[j]][1].float().to(dev); w_p = w_all[hsd][ph].contiguous()
    O, rf0, cc0, zz0 = FIT0(S0[:, ph].contiguous(), bp, w_p)
    Pq = torch.zeros(N, M, P, KD, device=dev); Vq = torch.zeros(N, M, P, KD, device=dev); Sf = S0.clone()
    nC = len(CP); cpi = {c - 1: i for i, c in enumerate(CP)}
    lnr = np.zeros((N, P, nC)); rel2 = np.zeros((N, P, nC)); fn = np.zeros((N, nh, nC))
    nsteps = a.steps if a.steps else T - NIN; tend = NIN + nsteps; torch.cuda.synchronize(); t0 = time.time()
    for t in range(NIN, tend):
        q_, k_, v_, g_, b_ = Qe[:, t], Ke[:, t], Ve[:, t], Ge[:, t], Be[:, t]
        RF.fit_parts = FIT0
        r = RF.step(O, Pq, Vq, q_[:, ph], k_[:, ph], v_[:, ph], g_[:, ph], b_[:, ph], bp, w_p)
        Pq = torch.stack([r['Rr'][i + 1][0] for i in range(M - 1)] + [r['pc'][0]], 1); Vq = torch.cat([Vq[:, 1:], r['vc'][0][:, None]], 1); O = r['On']
        Sf = fp_step(Sf, q_, k_, v_, g_, b_)
        if t in cpi:
            ci = cpi[t]; Sq = logical(O, Pq, Vq); SF = Sf.double()[:, ph]; nf = SF.pow(2).sum((-1, -2))
            lnr[:, :, ci] = (0.5 * (torch.log(Sq.pow(2).sum((-1, -2))) - torch.log(nf))).cpu().numpy()
            rel2[:, :, ci] = ((Sq - SF).pow(2).sum((-1, -2)) / nf).cpu().numpy(); fn[:, :, ci] = (0.5 * torch.log(Sf.double().pow(2).sum((-1, -2)))).cpu().numpy()
    torch.cuda.synchronize(); cs = time.time() - t0
    np.savez_compressed(f'{a.out}/L{j}{a.tag}.npz', hs=np.array(hs), widths=np.array(WID), cps=np.array(CP), bp=bp.cpu().numpy(), ph=ph.cpu().numpy(), traces=np.array(TR), lens=np.array(LENS), lnr=lnr, rel2=rel2, lnF=fn)
    print('[drift]', json.dumps(dict(layer=j, nh=nh, P=P, N=N, chain_s=cs, steps=nsteps, total_s=time.time() - t00)), flush=True)


for j in [int(x) for x in a.layers.split(',')]: run_layer(j)
