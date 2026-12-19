"""E-0160 p1 step 1: STEP+PW recurrent decode, T steps, engine fused decode (module dir argv[1]: orig code52 or code/rep) vs a per-token torch reference built from the repository
functions (statequant.step_quant.fit torch = T, repository Triton fit = P; PureWrite._A, fp8_vec; PW-S8 queue as methods_ext.gga.PureWrite.step). Synthetic q/k/v/gates
(bf16), initial state = a REAL prompt-end state of layer j (dumped by cap/fq125.py), rounded at the prompt end with an empty queue. N rows, free running; pairs E-P, E-T, P-T.
usage: steprec.py <fq125 dir> <states dir> <out json> <steps> <layers comma>"""
import sys, os, json, torch
sys.path.insert(0, sys.argv[1])
import fq125
from statequant.step_quant import fit as fit_T
from statequant.kernels._stepquant_triton import fit as fit_P
from statequant.methods_ext.gga import PureWrite, fp8_vec
dev = 'cuda'; A_ = PureWrite._A
fq125.load_plan('/SSD/actquant_rloop/E-0156/planfiles/plan_STEP579.pt')
steps = int(sys.argv[4]); layers = [int(x) for x in sys.argv[5].split(',')]
H, K, V, HK, M, N = 32, 128, 128, 16, 8, 2
LOG = sorted(set(t for t in [1, 2, 8, 64, 256, 1024, steps] if t <= steps))

def cmp(Se, Sr):
    d = (Se - Sr).abs().flatten(2).amax(-1); m = Sr.abs().flatten(2).amax(-1).clamp_min(1e-30)
    return float((d / m).max()), int((d > 0).sum())

def enc8(x):
    """statequant fp8_vec arithmetic, also returning the codes (e4m3 bits, uint8) and the scale (0 for a zero vector): the engine queue format."""
    amax = x.abs().amax(-1, keepdim=True); sc = amax / torch.full_like(amax, 448.); safe = torch.where(sc > 0, sc, torch.ones_like(sc))
    c8 = (x / safe).clamp(-448., 448.).to(torch.float8_e4m3fn)
    xh = torch.where(sc > 0, c8.float() * safe, torch.zeros_like(x))
    return xh, c8.view(torch.uint8), torch.where(sc > 0, sc, torch.zeros_like(sc))[..., 0]

class Ref:
    def __init__(s, O0, bits, w, kind, alt=False):
        s.bits, s.w, s.kind, s.alt = bits, w, kind, alt; s.piv = (bits == 16).to(dev)
        s.O = s.q(O0); s.P = []; s.V = []                       # entries (xhat, codes, scale)
    def q(s, x):
        return fit_T(x, s.bits, s.w) if s.kind == 'T' else fit_P(x.contiguous(), s.bits.int(), s.w.float().contiguous())
    def logical(s):
        S = s.O.clone()
        for p, v in zip(s.P, s.V): S = S + p[0][..., None] * v[0][..., None, :]
        return S
    def copy_from(s, o):
        s.O = o.O.clone(); s.P = list(o.P); s.V = list(o.V)
    def step(s, qh, kh, vh, ah, bh, A_log, dt_bias):
        g = -A_log.float().exp() * torch.nn.functional.softplus(ah.float() + dt_bias.float()); beta = bh.float().sigmoid(); a = g.exp()
        qf = qh.float(); kf = kh.float()
        qf = qf * (1.0 / torch.sqrt((qf * qf).sum(-1, keepdim=True) + 1e-6)) * K ** -0.5; kf = kf * (1.0 / torch.sqrt((kf * kf).sum(-1, keepdim=True) + 1e-6))
        qf, kf = qf.repeat_interleave(H // HK, 1), kf.repeat_interleave(H // HK, 1); vf = vh.float()
        AO = A_(s.O, kf, beta, a); bk = beta[..., None] * kf
        R = [enc8(A_(p[0], kf, beta, a)) for p in s.P]
        o = torch.einsum('nhkv,nhk->nhv', AO, qf) + (bk * qf).sum(-1, keepdim=True) * vf
        for r, v in zip(R, s.V): o = o + (r[0] * qf).sum(-1, keepdim=True) * v[0]
        Om = AO + (R[0][0][..., None] * s.V[0][0][..., None, :] if len(R) == M else 0.)
        new = bk[..., None] * vf[..., None, :]
        if s.alt:   # the engine's pre-codec arithmetic in torch: vLLM-style full step, then the queue terms removed by subtraction (fq125 _fdec order)
            st = s.logical() * a[..., None, None]; kv = torch.einsum('nhkv,nhk->nhv', st, kf); dl_ = (vf - kv) * beta[..., None]; st = st + kf[..., None] * dl_[..., None, :]
            for p, v in zip(s.P, s.V):
                Ap_ = a[..., None] * (p[0] - bk * (kf * p[0]).sum(-1, keepdim=True)); st = st - Ap_[..., None] * v[0][..., None, :]
            st = st - new
            if len(R) == M: st = st + R[0][0][..., None] * s.V[0][0][..., None, :]
            Om = st
        s.lastOm = Om
        On = s.q(Om); On = torch.where(s.piv[None, :, None, None], (AO + new).half().float(), On)
        mk = (~s.piv)[None, :]
        def z(e): return (torch.where(mk[..., None], e[0], torch.zeros_like(e[0])), torch.where(mk[..., None], e[1], torch.zeros_like(e[1])), torch.where(mk, e[2], torch.zeros_like(e[2])))
        Vr = s.V[1:] if len(R) == M else s.V
        if len(R) == M: R = R[1:]
        s.P = R + [z(enc8(bk))]; s.V = Vr + [z(enc8(vf))]; s.O = On
        return o

def inject(ssm, j, ref):
    """write the reference's logical state and PW queue into the engine (queue slots right-aligned, oldest first)."""
    QP, QPS, QV, QVS = fq125._queue(j, ssm)
    for t in (QP, QPS, QV, QVS): t.zero_()
    n = len(ref.P)
    for i, (p, v) in enumerate(zip(ref.P, ref.V)):
        sl = M - n + i
        QP[1:N + 1, sl] = p[1]; QPS[1:N + 1, sl] = p[2]; QV[1:N + 1, sl] = v[1]; QVS[1:N + 1, sl] = v[2]
    ssm[1:] = (ref.O if os.environ.get('ENG_O') else ref.logical()).transpose(-1, -2)

res = []
for j in layers:
    bits, w = fq125.S['plan'][j]; bits = bits.to(dev); w = w.to(dev)
    d = torch.load(f'{sys.argv[2]}/pre_L{j}_c2.pt'); pre = d['state'][:N].to(dev)        # real prompt-end state, 2 rows [N,H,V,K]
    ssm = torch.zeros(N + 1, H, V, K, device=dev); ssm[1:] = pre; idx = torch.arange(1, N + 1, device=dev, dtype=torch.int32)
    fq125.S['lay'].clear(); fq125.S['q'].clear(); fq125.apply_prefill(ssm, idx, j)
    x0 = pre.transpose(-1, -2).contiguous()
    RT, RP, RA = Ref(x0, bits, w, 'T'), Ref(x0, bits, w, 'P'), Ref(x0, bits, w, 'P', alt=True)
    pe = dict(prompt_end_E_vs_P=cmp(ssm[1:].transpose(-1, -2), RP.O), prompt_end_E_vs_T=cmp(ssm[1:].transpose(-1, -2), RT.O))
    g = torch.Generator(device=dev).manual_seed(1234 + j)
    A_log = torch.randn(H, device=dev, generator=g) * 0.5 - 1.0; dt_bias = torch.randn(H, device=dev, generator=g) * 0.5
    THR = 1e-4; acc = {k: dict(head_steps=0, flips=0, flips_1e3=0, flips_1e2=0, max_rel=0.0, max_rel_noflip=0.0) for k in ('E_vs_P', 'E_vs_T', 'T_vs_P', 'E_vs_A', 'A_vs_P')}; oacc = dict(max=0.0, mean=0.0)
    bu = bits.cpu()
    byw = {int(x): dict(head_steps=0, flips_E_vs_P=0, flips_T_vs_P=0) for x in set(bu.tolist())}
    for t in range(1, steps + 1):
        q = torch.randn(N, HK, K, device=dev, generator=g).bfloat16(); k = torch.randn(N, HK, K, device=dev, generator=g).bfloat16()
        v = (torch.randn(N, H, V, device=dev, generator=g) * 0.5).bfloat16()
        a = torch.randn(N, H, device=dev, generator=g).bfloat16(); b = torch.randn(N, H, device=dev, generator=g).bfloat16()
        inject(ssm, j, RP); RT.copy_from(RP); RA.copy_from(RP)
        oe = fq125.fused_decode(ssm, idx, j, A_log, a, b, dt_bias, q, k, v)[0]
        oT = RT.step(q, k, v, a, b, A_log, dt_bias); oP = RP.step(q, k, v, a, b, A_log, dt_bias); RA.step(q, k, v, a, b, A_log, dt_bias)       # all three start from the same logical state + queue
        if os.environ.get('DIAG') and hasattr(fq125, '_SC') and t <= 64:
            sc = fq125._SC[j][:N]
            for nm, Om_ in (('P', RP.lastOm), ('A', RA.lastOm)):
                dd = (sc - Om_).abs().flatten(2).amax(-1) / Om_.abs().flatten(2).amax(-1).clamp_min(1e-30)
                print('DIAG ao_engine_vs_Om', nm, 't', t, 'median', float(dd.median()), 'max', float(dd.max()), 'frac>1e-6', float((dd > 1e-6).float().mean()), flush=True) if t in (1, 9, 33, 64) else None
        Se = ssm[1:].transpose(-1, -2); SP = RP.logical(); ST = RT.logical(); SA = RA.logical()
        if os.environ.get('ENG_O'): SP, ST, SA = RP.O, RT.O, RA.O
        for nm, (X, Y) in dict(E_vs_P=(Se, SP), E_vs_T=(Se, ST), T_vs_P=(ST, SP), E_vs_A=(Se, SA), A_vs_P=(SA, SP)).items():
            dd = (X - Y).abs().flatten(2).amax(-1); r = dd / Y.abs().flatten(2).amax(-1).clamp_min(1e-30); fl = r > THR
            c = acc[nm]; c['head_steps'] += r.numel(); c['flips'] += int(fl.sum()); c['flips_1e3'] += int((r > 1e-3).sum()); c['flips_1e2'] += int((r > 1e-2).sum()); c['max_rel'] = max(c['max_rel'], float(r.max()))
            c['max_rel_noflip'] = max(c['max_rel_noflip'], float(r[~fl].max()) if bool((~fl).any()) else 0.0)
            if nm in ('E_vs_P', 'T_vs_P'):
                for wd, dct in byw.items():
                    sel = (bu == wd).to(dev); dct['head_steps'] += int(fl[:, sel].numel()) if nm == 'E_vs_P' else 0; dct['flips_' + nm] += int(fl[:, sel].sum())
        om = oP.abs().amax(-1).clamp_min(1e-30); oe_p = float(((oe.float() - oP).abs().amax(-1) / om).max()); oacc['max'] = max(oacc['max'], oe_p); oacc['mean'] += oe_p / steps
    res.append(dict(layer=j, steps=steps, N=N, flip_threshold_rel=THR, **pe, pairs=acc, by_width=byw, out_E_vs_P_max_rel=oacc['max'], out_E_vs_P_mean_of_max_rel=oacc['mean'])); print(json.dumps(res[-1]), flush=True)
json.dump(res, open(sys.argv[3], 'w'), indent=1)
