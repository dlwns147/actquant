"""E-0182 step 1: codec residual statistics + noise gain G on the non-benchmark capture cap_c24.pt (4 DeepScaleR-derived cal76 prompts, T=2099 decode writes, 24 GDN layers x 32 heads).
Same chain as E-0178 rep178 / E-0180 dith180 (ref169base PW-S8 + fit_parts + E-0170 quad dither on the 2-bit class only), for ALL five widths on ALL 32 heads of a layer:
  blocks of 32 pseudo-heads: [2 quad, 3, 4, 6, 8, 2 nearest] x 32 heads, each with its OWN history; widths >= 3 round to nearest under quad (so quad == nearest there).
  prompt-end encode = count 0 (dithered for the quad 2-bit block), write number k = count k (rep178 convention); --conv180 = dith180 convention (t from 0, prompt-end NOT dithered) for the reproduction check.
Per write t (all blocks):  U = A O + W (W = flush of the oldest PW queue slot, shared by all blocks);  O' = encode(U);  R = O' - U  (writeback residual);  s = rf*c (scale tile).
Recorded per (row n, block, head):
  mean / second moment of r = R/s (scale-normalised), clip rate P(|U/s| > qmax_w), lag 1..32 autocorrelation of r (pooled over K,V,time),
  readout error at every read tau: e_tau = E_tau^T q_tau with E = O + Q - Sx (Q = PW queue contribution, Sx = FP32 chain), q = normalised + K^-0.5 scaled query,
  noise gain at tau: p_{tau,s} = A_{s+1}^T ... A_tau^T q_tau  (A_s = a_s (I - beta_s k_s k_s^T), key/gate/beta forced from the capture),
     contribution of write s to the read:  c_{tau,s} = R_s^T p_{tau,s}  [V]
     G_diag(tau)   = sum_s || c_{tau,s} ||^2             (sum of propagated residual energies, cross-time terms dropped)
     G_signed(tau) = || sum_s c_{tau,s} ||^2            (squared norm of the sum of propagated SIGNED residuals)
  and the queue-injection read (fp8 re-encode of the queued k/v) so that  sum_s c + queue read == e_tau  (identity check, chk).
usage: rep182.py --cap F --out D --layers 0,1 [--T 2048] [--stride 128] [--conv180] [--plan P]"""
import sys, os, time, json, argparse
sys.path.insert(0, '/SSD/actquant_rloop/E-0169/p1'); sys.path.insert(0, '/SSD/actquant_rloop/E-0180/code')
import numpy as np, torch
import ref169base as RF
import dithlib170 as D
p = argparse.ArgumentParser()
p.add_argument('--cap', default='/SSD/actquant_rloop/E-0169/p1/cap_c24.pt'); p.add_argument('--out', required=True); p.add_argument('--layers', default=','.join(str(i) for i in range(24)))
p.add_argument('--T', type=int, default=2048); p.add_argument('--stride', type=int, default=128); p.add_argument('--conv180', action='store_true'); p.add_argument('--nolag', action='store_true')
p.add_argument('--plan', default='/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt'); p.add_argument('--rows', default='')
a = p.parse_args()
dev = 'cuda'; torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
WL = [2, 3, 4, 6, 8, 2]; NB = 6; HA = 32; NLAG = 32; QMAX = torch.tensor([3., 3., 7., 31., 127., 3.], device=dev)
os.makedirs(a.out, exist_ok=True)
C = torch.load(a.cap, map_location='cpu'); plan = torch.load(a.plan, map_location='cpu', weights_only=False)['plan']
ROWS = [int(x) for x in a.rows.split(',')] if a.rows else list(range(len(C['layers'])))
T = min(a.T, C['layers'][0][0]['q'].shape[0]); TAU = list(range(a.stride - 1, T, a.stride)); NT = len(TAU); tau_t = torch.tensor(TAU, device=dev)
bits = torch.tensor([w for w in WL for _ in range(HA)], dtype=torch.int32, device=dev)
meta = dict(cap=a.cap, items=C['items'], rows=ROWS, T=T, tau=TAU, widths=WL, blocks='2q,3,4,6,8,2n', nlag=NLAG, conv180=a.conv180, plan=a.plan)
json.dump(meta, open(f'{a.out}/meta.json', 'w'))


def Av(x, k, be, a_):          # vector / matrix A on [n,H,K] / [n,H,K,V] with k [n,H,K]
    return RF._A(x, k, be, a_)


def run_layer(j):
    t00 = time.time(); lay = [C['layers'][r][j] for r in ROWS]; n = len(lay)
    S0 = torch.stack([x['S0'] for x in lay]).to(dev).float().transpose(-1, -2).contiguous(); K, V = S0.shape[-2:]       # [n,32,K,V]
    st = lambda nm: torch.stack([x[nm][:T] for x in lay], 1).to(dev)                                                   # [T,n,...]
    q, k, v = st('q'), st('k'), st('v'); aa, bb = st('a').reshape(T, n, HA), st('b').reshape(T, n, HA)
    g = -lay[0]['A_log'].to(dev).float().exp() * torch.nn.functional.softplus(aa.float() + lay[0]['dt_bias'].to(dev).float()); be = bb.float().sigmoid(); dec = g.exp()   # [T,n,32]
    qk = [RF.norm_qk(q[t], k[t], K, HA) for t in range(T)]                                                             # (q [n,32,K] scaled, k [n,32,K] normed)
    w = plan[j][1].to(dev).float(); wP = w.repeat(NB, 1).contiguous()
    psi = D.psi32(D.keys(j, torch.arange(HA), K, V, dev))                                                              # [32,K,V]
    rep = lambda x: x.repeat(1, NB, *([1] * (x.dim() - 2)))                                                            # [n,32,...] -> [n,192,...]
    # ---- backward propagation vectors p_{tau,s} [T, n, NT, 32, K] -------------------------------------------------------------------------------------------------
    Pall = torch.zeros(T, n, NT, HA, K, device=dev); cur = torch.zeros(n, NT, HA, K, device=dev); tix = {t: i for i, t in enumerate(TAU)}
    for s in range(T - 1, -1, -1):
        if s in tix: cur[:, tix[s]] = qk[s][0]
        Pall[s] = cur
        kf, bs, ds = qk[s][1], be[s], dec[s]                                                                           # A_s^T p = a (p - beta k (k.p)), symmetric
        cur = ds[:, None, :, None] * (cur - bs[:, None, :, None] * kf[:, None] * (kf[:, None] * cur).sum(-1, keepdim=True))
    # ---- forward chain ---------------------------------------------------------------------------------------------------------------------------------------------
    O, rf0, cc0, _ = RF.fit_parts(rep(S0), bits, wP)
    if not a.conv180:
        s0 = rf0[:, :HA] * cc0[:, :HA, None, :]; O[:, :HA] = D.enc_dec(rep(S0)[:, :HA], s0, D.dither_quad(0, psi))
    Pq = torch.zeros(n, 8, HA, K, device=dev); Vq = torch.zeros(n, 8, HA, V, device=dev); Sx = S0.clone()
    Gd = torch.zeros(n, NB, NT, HA, device=dev); Sg = torch.zeros(n, NB, NT, HA, V, device=dev); Sq = torch.zeros(n, NT, HA, V, device=dev)
    err = torch.zeros(n, NB, NT, HA, device=dev); errS = torch.zeros(n, NB, NT, HA, device=dev); chk = torch.zeros(n, NB, NT, HA, device=dev); ref = torch.zeros(n, NT, HA, device=dev)
    m1 = torch.zeros(n, NB, HA, device=dev); m2 = torch.zeros_like(m1); clip = torch.zeros_like(m1); cnt = 0
    hist = torch.zeros(NLAG, n, NB, HA, K * V, device=dev); hsq = torch.zeros(NLAG, n, NB, HA, device=dev); ac = torch.zeros(NLAG, n, NB, HA, device=dev); acA = torch.zeros_like(ac); acB = torch.zeros_like(ac)
    R0 = O - rep(S0); Pi = cur; cs0 = torch.einsum('nbhkv,nthk->nbthv', R0.view(n, NB, HA, K, V), Pi); Gd += (cs0 ** 2).sum(-1); Sg += cs0
    Rrec = {}                                                                                                          # sum of propagated write residuals needs R_s for active taus only (done online)
    for t in range(T):
        kf, bs, ds = qk[t][1], be[t], dec[t]; vf = v[t].float()
        Ap = [Av(Pq[:, i], kf, bs, ds) for i in range(8)]; Rr = [RF.enc8(x)[0] for x in Ap]
        W = Rr[0][..., None] * Vq[:, 0][..., None, :]                                                                   # [n,32,K,V]
        U = Av(O, rep(kf), rep(bs), rep(ds)) + rep(W)
        d0, rf, c, z0 = RF.fit_parts(U, bits, wP); s = rf * c[:, :, None, :]
        te = t if a.conv180 else t + 1
        On = d0.clone(); On[:, :HA] = D.enc_dec(U[:, :HA], s[:, :HA], D.dither_quad(te, psi))
        R = On - U; s4 = s.view(n, NB, HA, K, V); y = torch.where(s != 0, U / s, torch.zeros_like(U)).view(n, NB, HA, K, V); r = torch.where(s != 0, R / s, torch.zeros_like(R)).view(n, NB, HA, K, V)
        # ---- statistics of the scale-normalised residual
        m1 += r.mean((-1, -2)); m2 += (r * r).mean((-1, -2)); clip += (y.abs() > QMAX.view(1, NB, 1, 1, 1)).float().mean((-1, -2)); cnt += 1
        if not a.nolag:
            rv = r.reshape(n, NB, HA, K * V); nl = min(t, NLAG); sq = (rv * rv).sum(-1)
            if nl:
                prod = torch.einsum('lnbhe,nbhe->lnbh', hist, rv); sl = (t - torch.arange(1, nl + 1, device=dev)) % NLAG
                ac[:nl] += prod[sl]; acA[:nl] += sq[None]; acB[:nl] += hsq[sl]
            hist[t % NLAG] = rv; hsq[t % NLAG] = sq
        # ---- noise gain contributions of this write to every read tau >= t
        i0 = next((i for i, x in enumerate(TAU) if x >= t), None)
        Rv = R.view(n, NB, HA, K, V)
        if i0 is not None:
            cs = torch.einsum('nbhkv,nthk->nbthv', Rv, Pall[t][:, i0:]); Gd[:, :, i0:] += (cs ** 2).sum(-1); Sg[:, :, i0:] += cs
        # ---- queue injection of this step (fp8 re-encode of queued k and incoming k, v), read through p
        bk = bs[..., None] * kf; ck, cv = RF.enc8(bk)[0], RF.enc8(vf)[0]
        Rq = sum((Rr[i] - Ap[i])[..., None] * Vq[:, i][..., None, :] for i in range(8)) + ck[..., None] * cv[..., None, :] - bk[..., None] * vf[..., None, :]
        if i0 is not None: Sq[:, i0:] += torch.einsum('nhkv,nthk->nthv', Rq, Pall[t][:, i0:])
        O = On; Pq = torch.stack(Rr[1:] + [ck], 1); Vq = torch.cat([Vq[:, 1:], cv[:, None]], 1); Sx = Av(Sx, kf, bs, ds) + bk[..., None] * vf[..., None, :]
        if t in tix:
            i = tix[t]; Qm = torch.einsum('nmhk,nmhv->nhkv', Pq, Vq); qq = qk[t][0]
            Es = O.view(n, NB, HA, K, V) + Qm[:, None] - Sx[:, None]
            e = torch.einsum('nbhkv,nhk->nbhv', Es, qq); err[:, :, i] = (e ** 2).sum(-1); errS[:, :, i] = (Es ** 2).sum((-1, -2))
            tot = Sg[:, :, i] + Sq[:, i][:, None]; chk[:, :, i] = ((tot - e) ** 2).sum(-1) / (e ** 2).sum(-1).clamp_min(1e-30)
            ref[:, i] = (torch.einsum('nhkv,nhk->nhv', Sx, qq) ** 2).sum(-1)
    res = dict(layer=j, n=n, T=T, secs=time.time() - t00)
    np.savez_compressed(f'{a.out}/L{j}.npz', gd=Gd.cpu().numpy(), gs=(Sg ** 2).sum(-1).cpu().numpy(), gq=(Sq ** 2).sum(-1).cpu().numpy(), err=err.cpu().numpy(), err_state=errS.cpu().numpy(), chk=chk.cpu().numpy(), ref=ref.cpu().numpy(),
                        m1=(m1 / cnt).cpu().numpy(), m2=(m2 / cnt).cpu().numpy(), clip=(clip / cnt).cpu().numpy(), ac=ac.cpu().numpy(), acA=acA.cpu().numpy(), acB=acB.cpu().numpy(), tau=np.array(TAU))
    json.dump(res, open(f'{a.out}/L{j}.json', 'w')); print('[rep182]', json.dumps(res), flush=True)


for j in [int(x) for x in a.layers.split(',')]: run_layer(j)
