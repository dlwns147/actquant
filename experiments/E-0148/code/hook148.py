"""E-0148: capture L22 h16 (GDN layer j=22, head 16) per decode write on top of fq125's fused decode (solo request, N == 1).
per step: stored logical state after the write (x1 [V,K] fp32), PW queue after the write (codes + scales), inputs q,k,v,g,beta of the head.
prefill: state before (S_0, fp32 reference) and after the GGA store (O_0)."""
import torch
import fq125

CAP = dict(j=22, h=16, S0=None, O0=None, step=[])


def install(plan):
    fq125.install(plan)
    ofd = fq125.fused_decode; opre = fq125.apply_prefill
    J, Hh = CAP['j'], CAP['h']

    def pre(ssm, idx, j, lens=None):
        if j == J and idx.numel() == 1 and CAP['S0'] is None:
            CAP['S0'] = ssm[int(idx[0])][Hh].clone().cpu()
        r = opre(ssm, idx, j, lens)
        if j == J and idx.numel() == 1 and CAP['O0'] is None:
            CAP['O0'] = ssm[int(idx[0])][Hh].clone().cpu()
        return r
    fq125.apply_prefill = pre

    def fd(ssm, idx, j, A_log, a, b, dt_bias, q, k, v):
        o = ofd(ssm, idx, j, A_log, a, b, dt_bias, q, k, v)
        if j == J and q.shape[0] == 1 and CAP['S0'] is not None:
            slot = int(idx[0]); H = ssm.shape[1]; HK = k.shape[1]; hk = Hh // (H // HK)
            g = (-A_log.float().exp() * torch.nn.functional.softplus(a[:1].float() + dt_bias.float()))[0, Hh]
            beta = b[:1].float().sigmoid()[0, Hh]
            QP, QPS, QV, QVS = fq125._queue(j, ssm)
            CAP['step'].append(dict(x1=ssm[slot][Hh].clone().cpu(), q=q[0, hk].float().cpu(), k=k[0, hk].float().cpu(), v=v[0, Hh].float().cpu(),
                                    g=float(g), beta=float(beta), QP=QP[slot, :, Hh].clone().cpu(), QPS=QPS[slot, :, Hh].clone().cpu(),
                                    QV=QV[slot, :, Hh].clone().cpu(), QVS=QVS[slot, :, Hh].clone().cpu()))
        return o
    fq125.fused_decode = fd
