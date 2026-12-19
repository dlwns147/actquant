"""E-0165 rep165: offline head-recurrence replay with the FROZEN codec of E-0163 (ref163.step: state and queue apart, PW-S8, live scales) on the inputs captured by cap165.py.
Per layer j, batched over traces (rows): width-2 and width-3 chains for all 32 heads (pseudo-heads 0..31 = width 2, 32..63 = width 3; each width from its own history, prompt-end encode of S0),
the FP32 chain and an FP64 chain (the floor), the live-style readout error c_{h,t} = u_{h,t} . (gn_b - gn_fp32)_h with u = W^T g_loc (C_w, offline analogue of E-0157), the snapshots at the fork
points, then the paired payload forks (branch 1 = actual v_tau, branch 0 = preceding v_{tau-1}; same k, g, beta and suffix), 512 steps, reads every 32 steps:
per (trace, fork, lag, head, width): C_h term, fork MSE term, resolved flag (FP32 direction d against the FP64 direction), ||d||^2.
usage: rep165.py --layers 0,1 --traces 0,..,11 --capdir D --gdir D --out D --plan plan.pt [--T0 N] [--nf 16] [--smoke]"""
import sys, os, time, json, argparse
sys.path.insert(0, '/SSD/actquant_rloop/E-0163/code')
import numpy as np, torch
import ref163 as RF
p = argparse.ArgumentParser()
p.add_argument('--layers', required=True); p.add_argument('--traces', required=True); p.add_argument('--capdir', required=True); p.add_argument('--gdir', default=''); p.add_argument('--out', required=True)
p.add_argument('--plan', default='/SSD/actquant_rloop/E-0128/p73/conv/plan_HX1017.pt'); p.add_argument('--T0', type=int, default=16384); p.add_argument('--nf', type=int, default=16)
p.add_argument('--smoke', action='store_true'); p.add_argument('--val', default=''); p.add_argument('--wtn', default='')
a = p.parse_args()
dev = 'cuda'; M = 8; KD = 128; HD = 32; NIN = 16; T = a.T0; NF = a.nf; LAGS = list(range(32, 513, 32)); LEN = 512
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def norm_pre(q, k, Kd, Hn):
    """captured q, k are already l2-normed by vLLM (the engine's fused decode runs NORM=0): only q's K^-0.5 scale; heads are expanded by this script (rep = 1)."""
    return q.float() * Kd ** -0.5, k.float()


RF.norm_qk = norm_pre


def Aop(x, k, beta, a_):
    """A x = a (x - beta k (k^T x)) on a tile [N,H,K,V]; k [N,H,K]; beta, a [N,H] (generic dtype)."""
    kx = (k[..., :, None] * x).sum(-2)
    return a_[..., None, None] * (x - beta[..., None, None] * k[..., :, None] * kx[..., None, :])


def fp_step(S, q, k, v, g, beta):
    """plain recurrence S' = A S + beta k v^T, o = S'^T (q K^-0.5); q, k already normed."""
    qf = q * KD ** -0.5; S = Aop(S, k, beta, g.exp()) + (beta[..., None] * k)[..., :, None] * v[..., None, :]
    return S, torch.einsum('nhkv,nhk->nhv', S, qf)


def gnorm(o, z, nw, eps):
    """RMSNormGated (norm_before_gate, silu): o/sqrt(mean(o^2)+eps) * w * silu(z); o, z [..., 128]."""
    return o * torch.rsqrt((o * o).mean(-1, keepdim=True) + eps) * nw * torch.nn.functional.silu(z)


plan = torch.load(a.plan, map_location='cpu', weights_only=False); keys = sorted(plan['plan'])
WTN = torch.load(a.wtn, map_location='cpu', weights_only=False)
TR = [int(x) for x in a.traces.split(',')]; N = len(TR)
bits2 = torch.tensor([2] * HD + [3] * HD, dtype=torch.int32, device=dev)
os.makedirs(a.out, exist_ok=True)


def tau_of(k):
    rng = np.random.default_rng(165000 + k); stride = (T - 1000 - LEN - 900) // NF
    return [1000 + f * stride + int(rng.integers(0, 900)) for f in range(NF)]


def run_layer(j):
    t00 = time.time()
    C = [torch.load(f'{a.capdir}/t{k}_L{j}.pt', map_location='cpu', weights_only=False) for k in TR]
    def st(n): return torch.stack([c[n][:T] for c in C]).to(dev)
    Q, Kk, Vv, Z = st('q'), st('k'), st('v'), st('z'); Gt, Bt = st('g'), st('beta'); S0 = torch.stack([c['S0'] for c in C]).to(dev)          # S0 [N,H,V,K]
    def ex(x):          # [N,T,16,128] -> [N,T,64,128] (head m reads k head (m%32)//2)
        e = x.repeat_interleave(2, 2); return torch.cat([e, e], 2)
    Qe, Ke = ex(Q), ex(Kk); del Q, Kk
    Ve = torch.cat([Vv, Vv], 2); Ge = torch.cat([Gt, Gt], 2); Be = torch.cat([Bt, Bt], 2)
    w = plan['plan'][keys[j]][1].float().to(dev); w2 = torch.cat([w, w], 0).contiguous()
    nw = WTN[('norm', j)]['w'].to(dev); eps = WTN[('norm', j)]['eps']; WT = WTN[j].to(dev).view(HD, KD, 2560)          # y = gn @ WT : head h block WT[h]
    St = S0.transpose(-1, -2).contiguous()                                                                                   # [N,H,K,V]
    O = RF.fit_parts(torch.cat([St, St], 1).contiguous(), bits2, w2)[0]; Pq = torch.zeros(N, M, 2 * HD, KD, device=dev); Vq = torch.zeros(N, M, 2 * HD, KD, device=dev)
    Sf = St.clone(); Sd = St.double()
    taus = {k_: tau_of(k_) for k_ in TR}; at = {}
    for ni, k_ in enumerate(TR):
        for f, tt in enumerate(taus[k_]): at.setdefault(tt, []).append((ni, f))
    snap = {}                                                                                                                # (ni,f) -> (O,Pq,Vq,Sf,Sd) before token tau
    Ob = torch.zeros(N, T, 2 * HD, KD, device=dev); Of = torch.zeros(N, T, HD, KD, device=dev)
    torch.cuda.synchronize(); t0 = time.time()
    for t in range(NIN, T):
        if t in at:
            for ni, f in at[t]: snap[(ni, f)] = (O[ni].clone(), Pq[ni].clone(), Vq[ni].clone(), Sf[ni].clone(), Sd[ni].clone())
        q_, k_, v_, g_, b_ = Qe[:, t], Ke[:, t], Ve[:, t], Ge[:, t], Be[:, t]
        r = RF.step(O, Pq, Vq, q_, k_, v_, g_, b_, bits2, w2)
        O = r['On']; Pq = torch.stack([r['Rr'][i + 1][0] for i in range(M - 1)] + [r['pc'][0]], 1); Vq = torch.cat([Vq[:, 1:], r['vc'][0][:, None]], 1)
        Ob[:, t] = r['o']
        Sf, of = fp_step(Sf, q_[:, :HD].float(), k_[:, :HD].float(), v_[:, :HD].float(), g_[:, :HD], b_[:, :HD]); Of[:, t] = of
        Sd, _ = fp_step(Sd, q_[:, :HD].double(), k_[:, :HD].double(), v_[:, :HD].double(), g_[:, :HD].double(), b_[:, :HD].double())
        if a.smoke and (t - NIN) == 199:
            torch.cuda.synchronize(); print(f'[rep] layer {j} 200 chain steps {time.time() - t0:.2f}s', flush=True)
    torch.cuda.synchronize(); chain_s = time.time() - t0
    # ---- validation against the captured engine output (FP32 plan): gn from the FP32 chain vs captured zin
    res = dict(layer=j, chain_s=chain_s, steps=T - NIN)
    if a.val and j in (0, 12):
        V_ = torch.load(a.val, map_location='cpu'); n0 = 2048 if T >= 2048 else T
        oc = V_[('o', j)][NIN:n0].to(dev); zc = V_[('z', j)][NIN:n0].to(dev); zin = V_[('zin', j)][NIN:n0].to(dev)
        ofc = Of[0, NIN:n0]
        res['val_o_rel'] = float((ofc - oc).norm() / oc.norm()); res['val_o_maxrel_tok'] = float(((ofc - oc).flatten(1).norm(dim=1) / oc.flatten(1).norm(dim=1)).max())
        zq = Ze = Z[0, NIN:n0].float().view(-1, HD, KD)
        res['val_z_rel_bf16'] = float((Ze - zc).norm() / zc.norm())
        gn_c = gnorm(oc, zc, nw, eps).reshape(-1, 4096); res['val_gn_vs_zin_rel'] = float((gn_c - zin).norm() / zin.norm())
        print('[rep] validation', {k_: v_ for k_, v_ in res.items() if k_.startswith('val')}, flush=True)
    # ---- C_w (offline C_w: c_{h,t} = u_h . dz_h, u = W^T g_loc)
    cw = torch.zeros(N, HD, 2, device=dev); ncw = 0
    if a.gdir:
        GL = [torch.load(f'{a.gdir}/gloc_s{k_}.pt', map_location='cpu', weights_only=False, mmap=True)[j][:T] for k_ in TR]
        for t0_ in range(NIN, T, 1024):
            t1_ = min(T, t0_ + 1024); zc_ = Z[:, t0_:t1_].float().view(N, -1, HD, KD)
            gref = gnorm(Of[:, t0_:t1_], zc_, nw, eps)
            def gch(i):
                x = GL[i][t0_:t1_].to(dev)
                return x if x.shape[0] == t1_ - t0_ else torch.cat([x, torch.zeros(t1_ - t0_ - x.shape[0], x.shape[1], device=dev)])          # the last position has no next-token target: gradient 0
            u = torch.stack([gch(i) @ WT.view(4096, 2560).T for i in range(N)]).view(N, -1, HD, KD)
            for bi in range(2):
                dz = gnorm(Ob[:, t0_:t1_, bi * HD:(bi + 1) * HD], zc_, nw, eps) - gref
                cw[:, :, bi] += ((u * dz).sum(-1) ** 2).sum(1)
            ncw += t1_ - t0_
        cw /= ncw; del GL
    # ---- forks
    nfk = NF; R = N * nfk * 2; tr_r = torch.tensor([ni for ni in range(N) for f in range(nfk) for c in range(2)], device=dev); c_r = torch.tensor([c for ni in range(N) for f in range(nfk) for c in range(2)], device=dev)
    tau_r = torch.tensor([taus[TR[ni]][f] for ni in range(N) for f in range(nfk) for c in range(2)], device=dev)
    sn = [snap[(ni, f)] for ni in range(N) for f in range(nfk) for c in range(2)]
    Of_ = torch.stack([s_[0] for s_ in sn]); Pf_ = torch.stack([s_[1] for s_ in sn]); Vf_ = torch.stack([s_[2] for s_ in sn]); Sf_ = torch.stack([s_[3] for s_ in sn]); Sd_ = torch.stack([s_[4] for s_ in sn]); del sn, snap
    reads = {}; torch.cuda.synchronize(); t1 = time.time()
    for s in range(LEN + 1):
        pos = tau_r + s; vpos = torch.where((c_r == 0) & (s == 0), pos - 1, pos)
        q_, k_, g_, b_ = Qe[tr_r, pos], Ke[tr_r, pos], Ge[tr_r, pos], Be[tr_r, pos]; v_ = Ve[tr_r, vpos]
        r = RF.step(Of_, Pf_, Vf_, q_, k_, v_, g_, b_, bits2, w2)
        Of_ = r['On']; Pf_ = torch.stack([r['Rr'][i + 1][0] for i in range(M - 1)] + [r['pc'][0]], 1); Vf_ = torch.cat([Vf_[:, 1:], r['vc'][0][:, None]], 1)
        Sf_, o32 = fp_step(Sf_, q_[:, :HD].float(), k_[:, :HD].float(), v_[:, :HD].float(), g_[:, :HD], b_[:, :HD])
        Sd_, o64 = fp_step(Sd_, q_[:, :HD].double(), k_[:, :HD].double(), v_[:, :HD].double(), g_[:, :HD].double(), b_[:, :HD].double())
        if s in LAGS: reads[s] = (r['o'].clone(), o32.clone(), o64.clone(), Z[tr_r, pos].float().view(R, HD, KD))
    torch.cuda.synchronize(); fork_s = time.time() - t1
    nr = len(LAGS); CH = np.zeros((N, nfk, nr, 2, HD), np.float32); MSE = np.zeros_like(CH); RES = np.zeros((N, nfk, nr, HD), np.bool_); DN2 = np.zeros((N, nfk, nr, HD), np.float32); REL = np.zeros((N, nfk, nr, HD), np.float32)
    WTh = WT
    for li, s in enumerate(LAGS):
        ob, o32, o64, z = reads[s]
        def proj(x): return torch.einsum('rhv,hvo->rho', x, WTh)
        y32 = proj(gnorm(o32, z, nw, eps)); y64 = torch.einsum('rhv,hvo->rho', gnorm(o64, z.double(), nw.double(), eps), WTh.double())          # FP64 chain, projection in double (the floor)
        yb = [proj(gnorm(ob[:, bi * HD:(bi + 1) * HD], z, nw, eps)) for bi in range(2)]
        def br(x): return x.view(N, nfk, 2, *x.shape[1:])
        y32b, y64b = br(y32), br(y64)
        d32 = y32b[:, :, 1] - y32b[:, :, 0]; d64 = y64b[:, :, 1] - y64b[:, :, 0]
        dn2 = (d32 ** 2).sum(-1); rel = (d32 - d64).norm(dim=-1) / d64.norm(dim=-1).clamp_min(1e-30)
        RES[:, :, li] = ((rel <= 0.1) & (dn2 > 0)).cpu().numpy(); DN2[:, :, li] = dn2.cpu().numpy(); REL[:, :, li] = rel.cpu().numpy()
        for bi in range(2):
            ybb = br(yb[bi]); D = ybb[:, :, 1] - ybb[:, :, 0]
            pj = (d32 * D).sum(-1) - dn2; CH[:, :, li, bi] = (pj ** 2 / dn2.clamp_min(1e-30)).cpu().numpy()
            MSE[:, :, li, bi] = (0.5 * (((ybb[:, :, 1] - y32b[:, :, 1]) ** 2).sum(-1) + ((ybb[:, :, 0] - y32b[:, :, 0]) ** 2).sum(-1))).cpu().numpy()
    res.update(fork_s=fork_s, fork_steps=LEN + 1, fork_rows=R, total_s=time.time() - t00, resolved_frac=float(RES.mean()), resolved_frac_b1=float(RES[:, :, :4].mean()), resolved_frac_b2=float(RES[:, :, 4:].mean()))
    np.savez_compressed(f'{a.out}/L{j}.npz', ch=CH, mse=MSE, res=RES, dn2=DN2, rel=REL, cw=cw.cpu().numpy(), taus=np.array([taus[k_] for k_ in TR]), traces=np.array(TR), lags=np.array(LAGS))
    json.dump(res, open(f'{a.out}/L{j}.json', 'w')); print('[rep]', json.dumps(res), flush=True)


for j in [int(x) for x in a.layers.split(',')]:
    run_layer(j)
