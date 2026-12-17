"""E-0140 p1 hooks on the p76 vLLM harness (h140.py = copy of E-0128 strided128_p76.py). Env HK140_MODE:
  capture : reference path (plan F32, fp32 state, W4 + K3, chunk kernel). Per trace and head, replays the exact state codec (fq125 GGA + PW,
            queue kept, token by token) for widths 2,3,4,6,8 on the reference inputs and accumulates
              R[trace,head,w] = sum_t sum_{s<t} ||q_t^T Phi(t,s) xi_s||^2     (xi = new quantization residual at write s; via M = sum Phi xi xi^T Phi^T)
              D[head,w,i]     = sum_s ||xi_s row i||^2                        (for the published per-row Gramian weight)
            plus gate / key / query statistics for arXiv:2609.30950 Eq. 3, and rms of the read output per layer.
  retain  : trace chunks after the prompt are run token by token through the fused PW decode kernel of the loaded plan (PW queue retained at
            stride 16); read output fp32. F32 plan = exact fp32 state through the same path (teacher).
  fd      : reference path; cell tag FD<layer>x<mult> adds mult*kappa*rms(layer) * Rademacher noise to the read output of that layer.
"""
import atexit, os
import numpy as np
import torch

MODE = os.environ.get('HK140_MODE', 'off')
OUT = os.environ.get('HK140_OUT', '')
TMPL = '/SSD/actquant_rloop/E-0128/p52/urun/plan_U_st_0_0_3.pt'
WID = [2, 3, 4, 6, 8]
S = dict(G=None, buf={}, fd=None, R=None, D=None, M={}, st={}, o2={}, L={}, inj={}, ntok={}, q={}, mx={}, tag=None)
dev = 'cuda'


def install(G):
    if MODE == 'off': return
    S['G'] = G
    import fq125, p69_gdn32
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
    orig = QG.fla_chunk_gated_delta_rule
    S['fq'] = fq125
    if MODE in ('capture', 'retain'):
        import fq140; S['F'] = fq140
        fq125.apply_prefill = lambda *a, **k: None          # the hook owns the state codec
    T = torch.load(TMPL, map_location='cpu', weights_only=False)
    S['wt'] = {j: T['plan'][k][1].float() for j, k in enumerate(sorted(T['plan']))}

    def chunk(*a, **kw):
        assert not a
        r = orig(**kw)
        H = S['G']['H']
        if not H['live'] or fq125.S['cur'] is None or S['G']['PF']['mode'] != 0: return r
        o, fin = r[0], r[1]
        {'capture': capture, 'retain': retain, 'fd': fd}[MODE](fq125.S['cur'], kw, o, fin)
        return r
    QG.fla_chunk_gated_delta_rule = chunk
    atexit.register(save)
    print(f'[hk140] mode {MODE} installed', flush=True)


def cell(tag):
    if MODE == 'off': return
    S['fd'] = None; S['tag'] = tag
    if MODE == 'fd' and tag and tag.startswith('FD'):
        l, m = tag[2:].split('x'); S['fd'] = (int(l), int(m) / 100.0)


def rows(kw):
    """per chunk row: (trace index, tokens processed before this chunk, n). vLLM peels 1-token rows into the decode path."""
    G = S['G']; H = G['H']; cu = kw['cu_seqlens'].tolist(); n = len(cu) - 1
    lay = [(G['rid2idx'](rid), m) for rid, m in H['layout']]
    ql = [cu[i + 1] - cu[i] for i in range(n)]
    if len(lay) != n: lay = [x for x in lay if x[1] != 1]
    assert [m for _, m in lay] == ql, (ql, lay)
    return [(i, H['done'][i], m) for i, m in lay], cu


def split(kw):
    rr, cu = rows(kw)
    prm = [r for r, (i, s, m) in enumerate(rr) if s == 0]
    chk = [r for r, (i, s, m) in enumerate(rr) if s > 0]
    return rr, cu, prm, chk


def layer_tbl(j, bits):
    """plan table of one layer for a uniform width."""
    k = (j, bits)
    if k not in S['L']:
        w = S['wt'][j]; h = w.shape[0]
        S['L'][k] = dict(HC=h, HL=torch.arange(h, dtype=torch.int32, device=dev), BL=torch.full((h,), bits, dtype=torch.int32, device=dev),
                         BW=torch.full((h,), bits, dtype=torch.int32, device=dev), WT=w.contiguous().to(dev), H=h)
    return S['L'][k]


def buffers(key, fin):
    """persistent state + PW queue of our own, one slot per trace (slot 0 = null row)."""
    if key not in S['buf']:
        _, H, V, K = fin.shape; ns = S['G']['nT'] + 1; M = 8
        S['buf'][key] = (torch.zeros(ns, H, V, K, device=dev),
                         (torch.zeros(ns, M, H, K, dtype=torch.uint8, device=dev), torch.zeros(ns, M, H, device=dev),
                          torch.zeros(ns, M, H, V, dtype=torch.uint8, device=dev), torch.zeros(ns, M, H, device=dev)))
    return S['buf'][key]


def encode(L, ssm, q, idx):
    F = S['F']; _, H, V, K = ssm.shape
    if L['HC'] == 0: return
    QP, QPS, QV, QVS = q; d = ssm
    F._fq[(idx.shape[0] * L['HC'],)](ssm, ssm.stride(0), ssm.stride(1), idx, L['HL'], L['BL'], L['WT'], d, d, d, 0, 0, 0, 0, 0, 0, d, d, d, 0, 0,
                                     QP, QPS, QV, QVS, 1.0, HC=L['HC'], H=H, REP=1, K=K, V=V, M=8, MODE=0, FAST=True, num_warps=8, enable_fp_fusion=False)


def decode(L, ssm, qu, idx, q, k, v, g, beta):
    """q / k [N,HK,K], v [N,H,V], g / beta [N,H] (contiguous); returns fp32 read output [N,H,V]; ssm updated in place."""
    F = S['F']; _, H, V, K = ssm.shape; N = q.shape[0]; HK = k.shape[1]
    o = torch.zeros(N, H, V, device=dev)
    QP, QPS, QV, QVS = qu
    F._fdec[(N * H,)](ssm, ssm.stride(0), ssm.stride(1), idx, L['BW'], L['WT'], q, k, v, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                      v.stride(0), v.stride(1), g, beta, o, QP, QPS, QV, QVS, K ** -0.5,
                      H=H, REP=H // HK, K=K, V=V, M=8, FAST=True, num_warps=8, enable_fp_fusion=False)
    return o


def token_index(rr, cu, chk):
    """for t-th token of the chunk rows: (positions [R] in the flat token axis, active mask [R])."""
    n = torch.tensor([rr[r][2] for r in chk], device=dev); c0 = torch.tensor([cu[r] for r in chk], device=dev)
    for t in range(int(n.max())):
        act = t < n
        yield t, torch.where(act, c0 + t, c0), act


# ------------------------------------------------------------------------------------------------------------- capture
def capture(j, kw, o, fin):
    rr, cu, prm, chk = split(kw)
    q, k, v, g, beta = (kw[x][0] for x in ('q', 'k', 'v', 'g', 'beta'))
    _, H, V, K = fin.shape; HK = k.shape[1]; rep = H // HK; nT = S['G']['nT']; nw = len(WID)
    if S['R'] is None:
        S['R'] = torch.zeros(24, nT, H, nw, dtype=torch.float64, device=dev)
        S['D'] = torch.zeros(24, H, nw, K, dtype=torch.float64, device=dev)
        S['st'] = dict(e2g=torch.zeros(24, H, dtype=torch.float64, device=dev), rk=torch.zeros(24, H, K, dtype=torch.float64, device=dev),
                       rq=torch.zeros(24, H, K, dtype=torch.float64, device=dev), n=torch.zeros(24, dtype=torch.float64, device=dev))
        S['o2'] = torch.zeros(24, 2, dtype=torch.float64, device=dev)
    if j not in S['M']: S['M'][j] = torch.zeros(nT, H, nw, K, K, device=dev)
    M = S['M'][j]
    bufs = [buffers((j, w), fin) for w in WID]
    if prm:
        tr = torch.tensor([rr[r][0] for r in prm], device=dev); slot = (tr + 1).to(torch.int32)
        x = fin[torch.tensor(prm, device=dev)]
        for wi, w in enumerate(WID):
            ssm, qu = bufs[wi]
            ssm[slot.long()] = x
            encode(layer_tbl(j, w), ssm, qu, slot)
            xi = (ssm[slot.long()] - x).reshape(-1, V, K)
            C = torch.bmm(xi.transpose(1, 2), xi).view(len(prm), H, K, K)
            M[tr, :, wi] = C
            S['D'][j, :, wi] += C.diagonal(dim1=-2, dim2=-1).double().sum(0)
    if not chk: return
    R_ = len(chk); tr = torch.tensor([rr[r][0] for r in chk], device=dev); slot = (tr + 1).to(torch.int32)
    Mr = M[tr]                                                    # [R,H,nw,K,K]
    acc = torch.zeros(R_, H, nw, dtype=torch.float64, device=dev)
    dacc = torch.zeros(H, nw, K, dtype=torch.float64, device=dev)
    scale = K ** -0.5
    for t, pos, act in token_index(rr, cu, chk):
        qt = q[pos].contiguous(); kt = k[pos].contiguous(); vt = v[pos].contiguous(); gt = g[pos].float().contiguous(); bt = beta[pos].float().contiguous()
        idx = torch.where(act, slot, torch.zeros_like(slot))
        kn = kt.float(); kn = (kn / (kn.square().sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(rep, 1)      # [R,H,K]
        qn = qt.float(); qn = (qn / (qn.square().sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(rep, 1) * scale
        ag = gt.exp()
        am = act[:, None].double()
        S['st']['e2g'][j] += ((2 * gt).exp().double() * am).sum(0)
        S['st']['rk'][j] += ((bt * (2 - bt))[..., None] * kn.square()).double().mul(am[..., None]).sum(0)
        S['st']['rq'][j] += qn.square().double().mul(am[..., None]).sum(0)
        S['st']['n'][j] += act.sum()
        xis = []
        for wi, w in enumerate(WID):
            ssm, qu = bufs[wi]
            prev = ssm[slot.long()]
            st = prev * ag[:, :, None, None]
            kv = torch.einsum('rhvk,rhk->rhv', st, kn)
            st += ((vt.float() - kv) * bt[..., None])[..., None] * kn[:, :, None, :]
            decode(layer_tbl(j, w), ssm, qu, idx, qt, kt, vt, gt, bt)
            xis.append(torch.where(act[:, None, None, None], ssm[slot.long()] - st, torch.zeros_like(st)))
        # propagate the accumulated error outer product: M <- A M A^T, A = a (I - beta k k^T)
        kk = kn[:, :, None, :]                                    # [R,H,1,K]
        v1 = torch.einsum('rhwab,rhb->rhwa', Mr, kn)
        s = (v1 * kk).sum(-1)                                     # [R,H,w]
        b_ = bt[:, :, None, None, None]; kv1 = kk[..., :, None] * v1[..., None, :]
        Mn = Mr - b_ * (kv1 + kv1.transpose(-1, -2)) + (b_.squeeze(-1).squeeze(-1) ** 2 * s)[..., None, None] * (kk[..., :, None] * kk[..., None, :])
        Mn *= (ag * ag)[:, :, None, None, None]
        Mr = torch.where(act[:, None, None, None, None], Mn, Mr)
        qq = qn[:, :, None, :]
        e = (torch.einsum('rhwab,rhb->rhwa', Mr, qn) * qq).sum(-1)
        acc += torch.where(act[:, None, None], e, torch.zeros_like(e)).double()
        X = torch.stack(xis, 2).reshape(-1, V, K)
        C = torch.bmm(X.transpose(1, 2), X).view(R_, H, nw, K, K)
        Mr += C
        dacc += C.diagonal(dim1=-2, dim2=-1).double().sum(0)
    M[tr] = Mr
    S['R'][j].index_add_(0, tr, acc)
    S['D'][j] += dacc
    oo = torch.cat([o[0, cu[r]:cu[r + 1]] for r in chk]).float()
    S['o2'][j, 0] += oo.double().square().sum(); S['o2'][j, 1] += oo.numel()


# ------------------------------------------------------------------------------------------------------------- retain
def retain(j, kw, o, fin):
    fq = S['fq']
    rr, cu, prm, chk = split(kw)
    q, k, v, g, beta = (kw[x][0] for x in ('q', 'k', 'v', 'g', 'beta'))
    L = fq._layer(j, fin.device)
    ssm, qu = buffers((j, 'plan'), fin)
    if prm:
        slot = torch.tensor([rr[r][0] + 1 for r in prm], dtype=torch.int32, device=dev); rows_ = torch.tensor(prm, device=dev)
        ssm[slot.long()] = fin[rows_]
        encode(L, ssm, qu, slot)
        fin[rows_] = ssm[slot.long()]
    if not chk: return
    slot = torch.tensor([rr[r][0] + 1 for r in chk], dtype=torch.int32, device=dev)
    for t, pos, act in token_index(rr, cu, chk):
        idx = torch.where(act, slot, torch.zeros_like(slot))
        ot = decode(L, ssm, qu, idx, q[pos].contiguous(), k[pos].contiguous(), v[pos].contiguous(), g[pos].float().contiguous(), beta[pos].float().contiguous())
        o[0, pos[act]] = ot[act].to(o.dtype)
    fin[torch.tensor(chk, device=dev)] = ssm[slot.long()]
    mx = ssm[slot.long()].abs().amax(dim=(0, 2, 3))              # per head max |state| (divergence record)
    mx = torch.where(torch.isfinite(mx), mx, torch.full_like(mx, float('inf')))
    if (j, S['tag']) not in S['mx']: S['mx'][(j, S['tag'])] = mx
    else: S['mx'][(j, S['tag'])] = torch.maximum(S['mx'][(j, S['tag'])], mx)


# ------------------------------------------------------------------------------------------------------------- finite difference
def fd(j, kw, o, fin):
    if S['fd'] is None or S['fd'][0] != j: return
    _, mult = S['fd']
    if 'rms' not in S:
        z = np.load(os.environ['HK140_RMS']); S['rms'] = z['rms']; S['kappa'] = float(os.environ.get('HK140_KAPPA', '0.05'))
    rr, cu, prm, chk = split(kw)
    eta = mult * S['kappa'] * float(S['rms'][j])
    for r in chk:
        i, s, n = rr[r]
        gen = torch.Generator(device=dev).manual_seed(j * 10 ** 9 + i * 10 ** 6 + s)     # same direction for +eta / -eta / eta/2
        u = torch.randint(0, 2, o[0, cu[r]:cu[r + 1]].shape, generator=gen, device=dev).to(o.dtype) * 2 - 1
        o[0, cu[r]:cu[r + 1]] += eta * u


def save():
    if MODE == 'retain' and S['mx'] and OUT and not S.get('saved'):
        S['saved'] = True
        np.savez(OUT, **{f'{t}__L{j}': v.cpu().numpy() for (j, t), v in S['mx'].items()})
        return
    if MODE != 'capture' or S['R'] is None or S.get('saved'): return
    S['saved'] = True
    G = S['G']
    np.savez_compressed(OUT, R=S['R'].cpu().numpy(), D=S['D'].cpu().numpy(), e2g=S['st']['e2g'].cpu().numpy(), rk=S['st']['rk'].cpu().numpy(),
                        rq=S['st']['rq'].cpu().numpy(), n=S['st']['n'].cpu().numpy(), rms=(S['o2'][:, 0] / S['o2'][:, 1]).sqrt().cpu().numpy(),
                        widths=np.array(WID), ids=np.array([t['id'] for t in G['TS']]))
    print('[hk140] saved', OUT, flush=True)
