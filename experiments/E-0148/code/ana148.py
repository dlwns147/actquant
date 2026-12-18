"""E-0148 offline: from hook148 capture compute per write Z, GGA internals (torch replica of fq125._gga FAST path), terms L,H,F,N,K,V,C,J,s,R."""
import sys, json, numpy as np, torch
torch.set_grad_enabled(False)
f8 = torch.float8_e4m3fn

def half(x): return x.clamp(5.960464477539063e-08, 65504.0).half().float()
def codes(y, two, qmax):
    if two: return torch.where(y >= 0, 1.0, -1.0) * torch.where(y.abs() >= 2, 3.0, 1.0)
    return torch.round(y).clamp(-qmax, qmax)
def inv(x): return 1.0 / x
def gga(x, w, b):                                  # x [K,V] fp32; returns dict
    two = b == 2; qmax = 3.0 if two else float((1 << (b - 1)) - 1); K, V = x.shape
    if two:
        mg = x.abs().reshape(K, V // 32, 32).sum(2) * (1.0 / 32)
        rg = half(torch.sqrt(mg.clamp_min(1e-20) / w[:, None])); rr = rg[:, :, None].expand(K, V // 32, 32).reshape(K, V)
    else:
        mf = x.abs().sum(1) * (1.0 / V); rf = half(torch.sqrt(mf.clamp_min(1e-20) / w)); rr = rf[:, None].expand(K, V)
    y0 = x * inv(rr)
    c0 = half(y0.abs().amax(0) / qmax)
    z0 = codes(y0 * inv(c0)[None, :], two, qmax)
    vq = rr * z0; ww = (w * w)[:, None]
    num = ((ww * vq) * x).sum(0); den = (ww * (vq * vq)).sum(0)
    c = half(torch.where(den > 0, num / den.clamp_min(1e-30), c0))
    z = codes(y0 * inv(c)[None, :], two, qmax)
    return dict(rr=rr, c0=c0, z0=z0, c=c, z=z, out=(rr * c[None, :]) * z)
def dq(codes_u8, sc): return codes_u8.view(f8).float() * sc.float()[..., None]
def fp8vec(x):                                       # per row (axis 1)
    s = x.abs().amax(1) / 448.0; sf = torch.where(s > 0, s, torch.ones_like(s))
    c = (x / sf[:, None]).clamp(-448, 448).to(f8); return c, torch.where(s > 0, sf, torch.zeros_like(s))
def fp8col(x):
    s = x.abs().amax() / 448.0; sf = s if s > 0 else torch.tensor(1.0)
    c = (x / sf).clamp(-448, 448).to(f8); return c, (sf if s > 0 else torch.tensor(0.0))

def run(fn, tmax=None):
    d = torch.load(fn, weights_only=False); b = d['bits']; w = d['plan_w'].float(); st = d['step']
    T = len(st); S0 = d['S0'].T.contiguous(); O0 = d['O0'].T.contiguous()
    w2 = (w * w)[:, None]; W = lambda Y: float((w2.double() * Y.double() ** 2).sum())
    # chain check: find real chain start (warmup steps): steps whose k,v shapes ok; use last 4096
    n = len(st); assert n >= 4090, n
    out = dict(b=b, n=n, rows=[]); X = O0.clone(); Q = (torch.zeros(8, 128, dtype=torch.uint8), torch.zeros(8), torch.zeros(8, 128, dtype=torch.uint8), torch.zeros(8))
    V_prev = W(O0); out['V0'] = V_prev; Sref = S0.double().clone()
    out['O0_vs_gga_S0'] = float((gga(S0, w, b)['out'] - O0).abs().max())
    bit_ok = []; mx = []; eqf = []; cm = []; zm = []
    for t, s in enumerate(st):
        a = float(np.exp(np.float32(s['g']))); beta = s['beta']; kk = s['k']; q = s['q']; v = s['v']
        kn = kk * (1.0 / torch.sqrt((kk * kk).sum() + 1e-6)); bk = beta * kn
        P = dq(Q[0], Q[1]); Vb = dq(Q[2], Q[3])
        Ap = a * (P - bk[None, :] * (kn[None, :] * P).sum(1)[:, None]); Rc, Rs = fp8vec(Ap); Rv = Rc.float() * Rs[:, None]
        stt = X * a; kv = (stt * kn[:, None]).sum(0); delta = (v - kv) * beta; stt = stt + kn[:, None] * delta[None, :]
        ao = stt
        for j in range(8): ao = ao - Ap[j][:, None] * Vb[j][None, :]
        ao = ao - bk[:, None] * v[None, :]; Z = ao + Rv[0][:, None] * Vb[0][None, :]
        G = gga(Z, w, b)
        x1 = s['x1'].T.contiguous(); Qn = (s['QP'], s['QPS'], s['QV'], s['QVS'])
        U = (dq(Qn[0], Qn[1])[:, :, None] * dq(Qn[2], Qn[3])[:, None, :]).sum(0)          # sum_j P'_j V'_j^T
        Ot = x1 - U                                                                      # real stored GGA part
        # terms (float64)
        Zd = Z.double(); rr = G['rr'].double(); c = G['c'].double(); z = G['z'].double(); z0 = G['z0'].double(); p = rr * z0
        n_ = (w2.double() ** 1 * p * Zd).sum(0) * 1.0                                   # w_i^2 p Z
        D = (w2.double() * p * p).sum(0); cs = torch.where(D > 0, n_ / D.clamp_min(1e-300), torch.zeros_like(D))
        L = float((w2.double() * (Zd - cs[None, :] * p) ** 2).sum()); H = float((D * (c ** 2 - cs ** 2)).sum())
        F = float((w2.double() * rr ** 2 * c[None, :] ** 2 * (z ** 2 - z0 ** 2)).sum())
        Vt = W(Ot); N = Vt - float((w2.double() * rr ** 2 * c[None, :] ** 2 * z ** 2).sum()); Z2 = W(Z)
        Xt = x1; XW = W(Xt); Fro = float((Xt.double() ** 2).sum()); Jt = Fro - XW
        kS = kn.double(); Sref = Sref * a; Sref = Sref + kS[:, None] * ((v.double() - (Sref * kS[:, None]).sum(0)) * beta)[None, :]
        sref = float((Sref ** 2).sum()); K = Z2 - V_prev
        up = int(((z.abs() == 3) & (z0.abs() == 1)).sum()); dn = int(((z.abs() == 1) & (z0.abs() == 3)).sum()) if b == 2 else 0
        out['rows'].append(dict(t=t + 1, V=Vt, Z2=Z2, L=L, H=H, F=F, N=N, K=K, C=XW - Vt, J=Jt, XW=XW, s=sref, R=(Fro / sref) ** .5, up=up, dn=dn,
                               ident=(Vt - Z2) - (-L + H + F + N)))
        mx.append(float((G['out'] - Ot).norm() / Ot.norm())); zr = torch.round(Ot / (G['rr'] * G['c'][None, :])) if True else None; cm.append(float((zr.abs().clamp(max=3) * torch.sign(zr) == G['z']).float().mean()) if b == 2 else float((zr == G['z']).float().mean())); zm.append(float((G['z'] != G['z0']).float().mean())); eqf.append(float((G['out'] == Ot).float().mean()))
        # half bit patterns: real c from stored values
        creal = (Ot / (G['rr'] * G['z'])).nan_to_num()[(G['z'] != 0)]
        ri = (G['z'] != 0).float().argmax(0); ci = torch.arange(128); cr = Ot[ri, ci] / (G['rr'][ri, ci] * G['z'][ri, ci])
        bit_ok.append(float((cr.half().view(torch.int16) == G['c'].half().view(torch.int16)).float().mean()))
        X = x1; Q = Qn; V_prev = Vt
    out['code_match_mean'] = float(np.mean(cm)); out['code_match_min'] = float(np.min(cm)); out['gga_vs_real_relF_median'] = float(np.median(mx)); out['gga_vs_real_relF_max'] = float(np.max(mx))
    out['gga_vs_real_maxabs_mean'] = float(np.mean(mx)); out['gga_exact_elem_frac_mean'] = float(np.mean(eqf)); out['gga_exact_elem_frac_min'] = float(np.min(eqf))
    out['c_halfbits_match_mean'] = float(np.mean(bit_ok)); out['c_halfbits_match_min'] = float(np.min(bit_ok))
    return out
if __name__ == '__main__':
    o = run(sys.argv[1]); json.dump(o, open(sys.argv[2], 'w'))
    r = o['rows']; print({k: v for k, v in o.items() if k != 'rows'})
    for i in (0, 1, 2, 100, 2000, len(r)-1): x = r[i]; print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in x.items()})
    ide = np.array([abs(x['ident']) / x['Z2'] for x in r]); print('ident rel max', ide.max(), 'mean', ide.mean())
