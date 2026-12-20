"""E-0179 S4 (rep3_179.py: readouts g5..g9 from grad3, proj5..proj9; gnorm = |g5|). Earlier: E-0179 S1 (rep2_179.py) = rep179 + rtn2 block (width axis = [2-quad,3,4,6,8,2-nearest]) + four readouts proj..proj4 (grad2_179 g,g2,g3,g4). Original docstring:
E-0179 = rep178 + gradient projection (--graddir: grad_t{k}.pt of grad179.py; proj[blk,16,NW,32] = (y_w,h - y32_h) . g_{j,t}, proj2 with g2; t = readpos179 position, asserted).
E-0178 B1 replay (quad/PW, uninterrupted width-specific chains).
Per GDN layer j and trace k (captures t{k}_L{j}.pt of cap178.sh = cap165 format: q,k l2-normed bf16 [T,16,128], v [T,32,128], z [T,4096], g, beta [T,32] fp32, S0 [32,V,K]):
  160 pseudo-heads = 5 widths {2,3,4,6,8} x 32 heads, each from its OWN history (prompt-end encode of S0 at count 0, then one encode per write, counts 1, 2, ...), frozen E-0163 codec
  (ref163.step: state and queue apart, PW-S8) with the E-0170 quad dither on the 2-bit class only (dithlib170.dither_quad, key = (layer*64 + head)*128*128..., exactly the engine's DM=1 branch: widths >= 3 round to nearest),
  plus the FP32 chain. Reads: every 32 writes, e[w, h] = || W_h (gn(o_{w,h}) - gn(o32_h)) ||^2 (projected readout error, no direction filter); 16 reads per 512-write block (lag = ((w-1) % 512) + 1).
Output per (trace, layer): npz err[blk, 16, 5, 32] (+ optional rtn2 [blk, 16, 32] when --rtn2) and json timing.
usage: rep178.py --layers 0,1 --traces 0,1 --capdir D --out D --wtn WT_norm.pt [--plan DB7.pt] [--steps N] [--rtn2] [--selftest] [--smoke]"""
import sys, os, time, json, argparse
sys.path.insert(0, '/SSD/actquant_rloop/E-0163/code'); sys.path.insert(0, '/SSD/actquant_rloop/E-0170/code')
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import readpos179 as RP
import ref163 as RF
import dithlib170 as DL
p = argparse.ArgumentParser()
p.add_argument('--layers', required=True); p.add_argument('--traces', required=True); p.add_argument('--capdir', required=True); p.add_argument('--out', required=True); p.add_argument('--wtn', required=True)
p.add_argument('--plan', default='/SSD/actquant_rloop/E-0172/plans/DB7.pt'); p.add_argument('--steps', type=int, default=0); p.add_argument('--rtn2', action='store_true'); p.add_argument('--selftest', action='store_true'); p.add_argument('--smoke', action='store_true')
p.add_argument('--graddir', required=True); p.add_argument('--val', default=''); p.add_argument('--split', default='/SSD/actquant_rloop/E-0178/split178.json')
a = p.parse_args()
dev = 'cuda'; KD = 128; HD = 32; NIN = 16; WL = [2, 3, 4, 6, 8]; NW = len(WL); BLK = 512; STRIDE = 32; NR = BLK // STRIDE
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def norm_pre(q, k, Kd, Hn):
    """captured q, k are already l2-normed by vLLM; q gets the K^-0.5 scale only; heads are expanded by this script (no repeat)."""
    return q.float() * Kd ** -0.5, k.float()


RF.norm_qk = norm_pre


def Aop(x, k, beta, a_):
    kx = (k[..., :, None] * x).sum(-2)
    return a_[..., None, None] * (x - beta[..., None, None] * k[..., :, None] * kx[..., None, :])


def fp_step(S, q, k, v, g, beta):
    qf = q * KD ** -0.5; S = Aop(S, k, beta, g.exp()) + (beta[..., None] * k)[..., :, None] * v[..., None, :]
    return S, torch.einsum('nhkv,nhk->nhv', S, qf)


def gnorm(o, z, nw, eps):
    return o * torch.rsqrt((o * o).mean(-1, keepdim=True) + eps) * nw * torch.nn.functional.silu(z)


plan = torch.load(a.plan, map_location='cpu', weights_only=False); keys = sorted(plan['plan']); WTN = torch.load(a.wtn, map_location='cpu', weights_only=False)
TR = [int(x) for x in a.traces.split(',')]; os.makedirs(a.out, exist_ok=True)
GR = {}
def grads(tk):
    if tk not in GR: GR[tk] = torch.load(f'{a.graddir}/grad_t{tk}.pt', map_location='cpu', weights_only=False)
    return GR[tk]
NP = NW * HD + (HD if a.rtn2 else 0)                                   # pseudo-heads: width-major blocks of 32 (+ one extra block: width 2 with nearest rounding)
bitsP = torch.tensor([w for w in WL for _ in range(HD)] + ([2] * HD if a.rtn2 else []), dtype=torch.int32, device=dev)
TWO = torch.zeros(NP, dtype=torch.bool, device=dev); TWO[:HD] = True                                  # dithered pseudo-heads (quad): the first block only


def run_layer(j, tk):
    t00 = time.time(); C = torch.load(f'{a.capdir}/t{tk}_L{j}.pt', map_location='cpu', weights_only=False)
    T = C['q'].shape[0] if not a.steps else min(C['q'].shape[0], NIN + a.steps)
    Q, Kk, Vv, Z, Gt, Bt = [C[n][:T].to(dev) for n in ('q', 'k', 'v', 'z', 'g', 'beta')]; S0 = C['S0'].to(dev)[None]
    def ex(x): return torch.cat([x.repeat_interleave(2, 1)] * (NW + (1 if a.rtn2 else 0)), 1)        # [T,16,128] -> [T,NP,128]  (head m reads k head (m % 32) // 2)
    def ex2(x): return torch.cat([x] * (NW + (1 if a.rtn2 else 0)), 1)
    Qe, Ke, Ve, Ge, Be = ex(Q)[:, None], ex(Kk)[:, None], ex2(Vv)[:, None], ex2(Gt)[:, None], ex2(Bt)[:, None]; del Q, Kk
    w = plan['plan'][keys[j]][1].float().to(dev); wP = w.repeat(NW + (1 if a.rtn2 else 0), 1).contiguous()
    nw = WTN[('norm', j)]['w'].to(dev); eps = WTN[('norm', j)]['eps']; WT = WTN[j].to(dev).view(HD, KD, 2560)
    St = S0.transpose(-1, -2).contiguous()                                                           # [1,32,K,V]
    Sp = St.repeat(1, NW + (1 if a.rtn2 else 0), 1, 1).contiguous()
    psi = DL.psi32(DL.keys(j, torch.arange(HD), KD, KD, dev))                                         # [32,K,V]: key head index = head within the layer (kernel: kbase = (layer*64 + h)*128)
    def dith(t, U, rf, cc):
        s = rf * cc[:, :, None, :]; return DL.enc_dec(U, s, DL.dither_quad(t, psi))
    # prompt-end encode (count 0): dithered for the quad 2-bit block
    d0, rf0, cc0, zz0 = RF.fit_parts(Sp, bitsP, wP); O = d0.clone(); O[:, :HD] = dith(0, Sp[:, :HD], rf0[:, :HD], cc0[:, :HD])
    M = 8; Pq = torch.zeros(1, M, NP, KD, device=dev); Vq = torch.zeros(1, M, NP, KD, device=dev); Sf = St.clone()
    GD = grads(tk); GK = torch.stack([GD[n][j] for n in ('g5', 'g6', 'g7', 'g8', 'g9')]).to(dev); NWX = NW + (1 if a.rtn2 else 0); rpos = RP.read_positions(T); assert GD['pos'][:len(rpos)].tolist() == rpos and GD['nin'] == NIN and GD['stride'] == STRIDE, 'read positions differ between grad179 and rep179'
    PJ = np.zeros((5, max((T - NIN) // BLK, 1), NR, NWX, HD), np.float32); tpos = -np.ones((max((T - NIN) // BLK, 1), NR), np.int64); gnr = np.zeros((max((T - NIN) // BLK, 1), NR), np.float32); nread = 0
    nwr = (T - NIN) // BLK; err = np.zeros((max(nwr, 1), NR, NW, HD), np.float32); errr = np.zeros((max(nwr, 1), NR, HD), np.float32); nrm = np.zeros((max(nwr, 1), NR, HD), np.float32)
    torch.cuda.synchronize(); t0 = time.time(); selft = {}
    for t in range(NIN, T):
        wcount = t - NIN + 1; te = wcount                                                             # encode count of this write (prompt-end encode = 0)
        q_, k_, v_, g_, b_ = Qe[t], Ke[t], Ve[t], Ge[t], Be[t]
        r = RF.step(O, Pq, Vq, q_, k_, v_, g_, b_, bitsP, wP)
        On = r['On']; Om = r['Om']
        On[:, :HD] = dith(te, Om[:, :HD], r['rf'][:, :HD], r['cc'][:, :HD])
        O = On; Pq = torch.stack([r['Rr'][i + 1][0] for i in range(M - 1)] + [r['pc'][0]], 1); Vq = torch.cat([Vq[:, 1:], r['vc'][0][:, None]], 1)
        Sf, of = fp_step(Sf, q_[:, :HD].float(), k_[:, :HD].float(), v_[:, :HD].float(), g_[:, :HD], b_[:, :HD])
        if a.selftest and wcount in (1, 64, 127):
            selft[wcount] = dict(O2=O[:, :HD].clone(), Om2=Om[:, :HD].clone(), s2=(r['rf'][:, :HD] * r['cc'][:, :HD, None, :]).clone())
        if a.smoke and wcount == 200: torch.cuda.synchronize(); print(f'[rep178] layer {j} trace {tk}: 200 writes {time.time() - t0:.2f}s ({(time.time() - t0) / 200 * 1e3:.1f} ms/write, {NP} pseudo-heads)', flush=True)
        lag = (wcount - 1) % BLK + 1; blk = (wcount - 1) // BLK
        if lag % STRIDE == 0 and blk < nwr:
            z_ = Z[t].float().view(HD, KD)
            y32 = torch.einsum('hv,hvo->ho', gnorm(of[0], z_, nw, eps), WT)
            gb = gnorm(r['o'][0].view(-1, HD, KD), z_[None], nw, eps)                                      # [NW(+1), 32, 128]
            y = torch.einsum('whv,hvo->who', gb, WT); e = ((y - y32[None]) ** 2).sum(-1)
            err[blk, lag // STRIDE - 1] = e[:NW].cpu().numpy()
            assert t == rpos[blk * NR + lag // STRIDE - 1] == int(GD['pos'][nread]), (t, nread)                       # read-position match (grad179 <-> rep179)
            dd = (y - y32[None])[:NWX]; Gk = GK[:, nread]; prk = torch.einsum('whd,kd->kwh', dd, Gk); nread += 1
            assert bool((prk ** 2 <= e[None, :NWX] * (Gk ** 2).sum(-1)[:, None, None] * 1.001 + 1e-12).all()), 'Cauchy-Schwarz violated'
            PJ[:, blk, lag // STRIDE - 1] = prk.cpu().numpy(); tpos[blk, lag // STRIDE - 1] = t; gnr[blk, lag // STRIDE - 1] = float((Gk[0] ** 2).sum().sqrt())
            if a.rtn2: errr[blk, lag // STRIDE - 1] = e[NW].cpu().numpy()
            nrm[blk, lag // STRIDE - 1] = (y32 ** 2).sum(-1).cpu().numpy()
    torch.cuda.synchronize(); chain_s = time.time() - t0
    assert nread == int(sum(1 for x in rpos)), (nread, len(rpos))
    res = dict(layer=j, trace=tk, T=T, steps=T - NIN, chain_s=chain_s, ms_per_write=chain_s / max(T - NIN, 1) * 1e3, nblk=nwr, pseudo_heads=NP, total_s=time.time() - t00)
    if a.val and j in (0, 12):
        V_ = torch.load(a.val, map_location='cpu'); n0 = min(2048, T); oc = V_[('o', j)][NIN:n0].to(dev)
        # replay the FP32 chain again only for the first n0 steps is not needed: Sf chain output of the first steps was not stored; recompute (cheap)
        Sx = St.clone(); of_l = []
        for t in range(NIN, n0):
            Sx, o_ = fp_step(Sx, Qe[t, :, :HD].float(), Ke[t, :, :HD].float(), Ve[t, :, :HD].float(), Ge[t, :, :HD], Be[t, :, :HD]); of_l.append(o_[0])
        ofc = torch.stack(of_l); res['val_o_rel'] = float((ofc - oc).norm() / oc.norm())
    if a.selftest:
        torch.save(selft, f'{a.out}/selftest_L{j}_t{tk}.pt')
    np.savez_compressed(f'{a.out}/t{tk}_L{j}.npz', err=err, rtn2=errr, nrm=nrm, widths=np.array(WL + ([2] if a.rtn2 else [])), labels=np.array(['2q', '3', '4', '6', '8'] + (['2n'] if a.rtn2 else [])), proj5=PJ[0], proj6=PJ[1], proj7=PJ[2], proj8=PJ[3], proj9=PJ[4], tpos=tpos, gnorm=gnr)
    json.dump(res, open(f'{a.out}/t{tk}_L{j}.json', 'w')); print('[rep178]', json.dumps(res), flush=True)


for k_ in TR:
    for j in [int(x) for x in a.layers.split(',')]:
        run_layer(j, k_)
