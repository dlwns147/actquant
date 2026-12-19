"""E-0169 p1: the rank-1 lost-update carry (B1) and its random-sign control, in the frozen reference (ref163.py copied unchanged as ref169base.py; this file adds, never edits).
Width-2 heads only: queue = 7 writes + 1 carry slot (carry = FP8 u [K] and FP8 sigma*v [V], each with its own scale = same bytes as one write slot).
Per step and width-2 head (X = decoded state O, C = decoded carry, W = oldest queued write popped, A = the delta-rule decay):
    U = A(X + C) + W ;  X' = Q(U) (the unchanged encode) ;  R = U - X' ;  C' = rank-1 part of R: 2 warm-started power iterations, stored FP8.
Read-out of the layer at the step = A(X + C) + queued writes (propagated, re-encoded) + the new write: the carry is read once, because X' absorbs it
only after the encode and C' replaces C (it is not added to it).  Other heads: C = 0, 8 write slots, bit-identical to ref163.step.
mode 'carry': C' from the power iterations; mode 'ctrl': same sigma, independent seeded random-sign unit factors (+-1/sqrt(K), +-1/sqrt(V)); mode 'db7': no carry, 8 slots everywhere (= ref163.step)."""
import torch
import ref169base as RF

M_ALL = 8


def e8(x):
    """fp8_vec of the repository (RF.enc8): decoded, codes, scale."""
    return RF.enc8(x)


def power_rank1(R, sv_prev):
    """R [N,H,K,V] fp32, sv_prev [N,H,V] decoded previous sigma*v (warm start). 2 iterations. -> u [N,H,K] unit (0 if R = 0), sv [N,H,V] = R^T u, sigma [N,H]."""
    nv = sv_prev.norm(dim=-1, keepdim=True)
    rown = R.norm(dim=-1)                                                      # [N,H,K]
    kstar = rown.argmax(-1)                                                    # row of largest norm: cold start
    cold = torch.gather(R, 2, kstar[..., None, None].expand(-1, -1, 1, R.shape[-1]))[:, :, 0]
    cn = cold.norm(dim=-1, keepdim=True)
    v = torch.where(nv > 0, sv_prev / nv.clamp_min(1e-30), cold / cn.clamp_min(1e-30))
    u = sv = None
    for _ in range(2):
        u = torch.einsum('nhkv,nhv->nhk', R, v); nu = u.norm(dim=-1, keepdim=True)
        u = torch.where(nu > 0, u / nu.clamp_min(1e-30), torch.zeros_like(u))
        sv = torch.einsum('nhkv,nhk->nhv', R, u); sg = sv.norm(dim=-1, keepdim=True)
        v = torch.where(sg > 0, sv / sg.clamp_min(1e-30), torch.zeros_like(sv))
    return u, sv, sv.norm(dim=-1)


def step(O, Cu, Csv, Pq, Vq, q, k, v, g, beta, bits, w, mode='carry', gen=None):
    """O [N,H,K,V] decoded state, Cu [N,H,K] / Csv [N,H,V] decoded carry factors (0 for non-carry heads), Pq / Vq [N,8,H,K|V] decoded queue (oldest first; width-2 heads use slots 0..6 only).
    Returns dict: AO (= A(X+C)), Om (= U), On (= X'), R, Cu, Csv (new decoded carry), cuc/cus/csc/css (fp8 codes and scales), Pn, Vn (next decoded queue), pc, vc, o, Rr."""
    N, H, K, V = O.shape; M = Pq.shape[1]
    carry = mode != 'db7'
    qf, kf = RF.norm_qk(q, k, K, H); vf = v.float(); a = g.exp(); bk = beta[..., None] * kf
    m2 = (bits == 2)
    Ct = Cu[..., None] * Csv[..., None, :] if carry else 0.
    AO = RF._A(O + Ct, kf, beta, a) if carry else RF._A(O, kf, beta, a)
    Ap = [RF._A(Pq[:, j], kf, beta, a) for j in range(M)]
    Rr = [e8(x) for x in Ap]
    Vj = [Vq[:, j] for j in range(M)]
    Om = AO + Rr[0][0][..., None] * Vj[0][..., None, :]
    On, rf, cc, zz = RF.fit_parts(Om, bits, w)
    pc = e8(bk); vc = e8(vf)
    new = bk[..., None] * vf[..., None, :]
    piv = (bits == 16)[None, :, None, None]
    On = torch.where(piv, (AO + new).half().float(), On)
    o = torch.einsum('nhkv,nhk->nhv', AO, qf) + (bk * qf).sum(-1, keepdim=True) * vf
    for r, vj in zip(Rr, Vj): o = o + (r[0] * qf).sum(-1, keepdim=True) * vj
    out = dict(qf=qf, kf=kf, a=a, bk=bk, AO=AO, Om=Om, On=On, rf=rf, cc=cc, zz=zz, pc=pc, vc=vc, o=o, Rr=Rr, new=new)
    live = (bits < 16).float()[None, :, None]
    # next queue: width-2 carry heads: 7 slots (new write in slot 6, slot 7 = the carry slot, queue slot unused); all others 8 slots (new write in slot 7)
    Pn = torch.stack([Rr[j + 1][0] for j in range(M - 1)] + [pc[0] * live], 1); Vn = torch.stack([Vj[j + 1] for j in range(M - 1)] + [vc[0] * live], 1)
    if carry:
        s2 = m2[None, None, :, None]
        Pn = torch.where(s2, torch.cat([Pn[:, :M - 2], (pc[0] * live)[:, None], torch.zeros_like(Pn[:, :1])], 1), Pn)
        Vn = torch.where(s2, torch.cat([Vn[:, :M - 2], (vc[0] * live)[:, None], torch.zeros_like(Vn[:, :1])], 1), Vn)
        R = (Om - On) * m2[None, :, None, None].float()
        u, sv, sg = power_rank1(R, Csv)
        if mode == 'ctrl':
            ku, kv_ = gen_signs(N, H, K, V, O.device, gen)
            u = ku; sv = sg[..., None] * kv_
        ud, uc, us = e8(u); sd, sc, ss = e8(sv)
        mm = m2[None, :, None].float()
        out.update(R=R, Cu=ud * mm, Csv=sd * mm, cuc=uc, cus=us * m2[None, :], csc=sc, css=ss * m2[None, :], sigma=sg * m2[None, :], Ctile_old=Ct)
    out.update(Pn=Pn, Vn=Vn)
    return out


def gen_signs(N, H, K, V, dev, gen):
    su = (torch.randint(0, 2, (N, H, K), device=dev, generator=gen).float() * 2 - 1) / K ** 0.5
    sv = (torch.randint(0, 2, (N, H, V), device=dev, generator=gen).float() * 2 - 1) / V ** 0.5
    return su, sv
