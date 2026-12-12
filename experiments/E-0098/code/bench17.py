"""E-0098 exec_15 debug: replay the dumped in-model call (engine98k E98K_AB) through v1 and v4 and a torch reference (state98f._dec +
torch GDN step) and localize where o differs (rows, heads, head widths, columns). usage: bench17.py <first.pt>"""
import json, sys
import torch
import gdn98k as GK
import state98f as SF

D = torch.load(sys.argv[1], map_location='cuda')
q, k, v, g, beta, l2 = D['q'], D['k'], D['v'], D['g'], D['beta'], D['l2']
m, _, Hk, K = k.shape; H, V = v.shape[2], v.shape[3]; M = 8
st0 = D['store_before']; meta, w, NB, NA = D['meta'], D['w'], D['NB'], D['NA']
print('shapes', q.shape, k.shape, v.shape, g.shape, g.dtype, beta.shape, beta.dtype, 'strides q', q.stride(), 'k', k.stride(), 'v', v.stride(), 'g', g.stride(), 'beta', beta.stride(), flush=True)
print('bits', D['bits'], 'NB', NB, 'NA', NA, {n: (tuple(t.shape), t.dtype, t.stride()) for n, t in st0.items()}, flush=True)
qc = q.reshape(m * Hk, K).contiguous(); kc = k.reshape(m * Hk, K).contiguous(); vc = v.reshape(m * H, V).contiguous()
gc = g.reshape(-1).contiguous(); bc = beta.reshape(-1).contiguous()
def run(ker):
    d = {n: t.clone() for n, t in st0.items()}; o = torch.empty(m * H, V, dtype=v.dtype, device='cuda')
    qa = (d['qp'], d['qps'], d['qv'], d['qvs'])
    if ker == 1:
        GK._step_s[(m * H,)](qc, kc, vc, gc, bc, o, meta, w, d['codes'], d['aux'], NB, NA, *qa, o, o, o, o, K ** -0.5,
                             H=H, HK=Hk, REP=H // Hk, K=K, V=V, M=M, L2=l2, CHECK=False, num_warps=16, enable_fp_fusion=False)
    else:
        X = torch.empty(m * H, K, V, device='cuda'); PS = torch.zeros(m * H, 4, K, device='cuda')
        QN = torch.zeros(m * H, M, K, dtype=torch.uint8, device='cuda'); QNS = torch.zeros(m * H, M, device='cuda')
        GK._p1[(m * H, 4)](qc, kc, vc, gc, bc, o, meta, d['codes'], d['aux'], NB, NA, *qa, X, PS, QN, QNS, o, o, o, K ** -0.5,
                           H=H, HK=Hk, REP=H // Hk, K=K, V=V, M=M, L2=l2, CHECK=False, CB=32, num_warps=4, enable_fp_fusion=False)
        GK._p2[(m * H, 4)](kc, vc, bc, meta, w, d['codes'], d['aux'], NB, NA, *qa, X, PS, QN, QNS,
                           H=H, HK=Hk, REP=H // Hk, K=K, V=V, M=M, L2=l2, CB=32, num_warps=4, enable_fp_fusion=False)
    torch.cuda.synchronize(); return o.float().view(m, H, V), d
o1, d1 = run(1); o4, d4 = run(4)
print('replay v1 == dumped o1:', bool(torch.equal(o1, D['o1'].float().view(m, H, V))), ' v4 == dumped o4:', bool(torch.equal(o4, D['o4'].float().view(m, H, V))), flush=True)
# torch reference: old decode kernel -> x (+ queue), GDN step in fp32 torch
x = torch.empty(m, H, K, V, device='cuda'); xo = torch.empty_like(x)
SF._dec[(m * H,)](st0['codes'], st0['aux'], meta, x, xo, st0['qp'], st0['qps'], st0['qv'], st0['qvs'], NB, NA, H=H, K=K, V=V, M=M, num_warps=8, enable_fp_fusion=False)
qf = q.float().repeat_interleave(H // Hk, 2)[:, 0]; kf = k.float().repeat_interleave(H // Hk, 2)[:, 0]
if l2: qf = qf * torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6); kf = kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)
qf = qf * K ** -0.5
a = g.float()[:, 0].exp(); b_ = beta.float()[:, 0]
S = x * a[..., None, None]; kv = torch.einsum('bhkv,bhk->bhv', S, kf); dl = (v.float()[:, 0] - kv) * b_[..., None]
S = S + kf[..., None] * dl[..., None, :]; oref = torch.einsum('bhkv,bhk->bhv', S, qf)
for name, o in (('v1', o1), ('v4', o4)):
    dd = (o - oref).abs()
    print(name, 'vs torch ref: max', float(dd.max()), 'rows', (dd.amax((1, 2)) > 1e-2).nonzero().flatten().tolist(), 'heads', (dd.amax((0, 2)) > 1e-2).nonzero().flatten().tolist(),
          'cols', (dd.amax((0, 1)) > 1e-2).nonzero().flatten().tolist()[:40], flush=True)
dd = (o1 - o4).abs(); hh = (dd.amax((0, 2)) > 1e-2).nonzero().flatten().tolist()
print('v1 vs v4 heads', hh, 'bits', [D['bits'][h] for h in hh], 'cols', (dd.amax((0, 1)) > 1e-2).nonzero().flatten().tolist()[:64])
print('rows', (dd.amax((1, 2)) > 1e-2).nonzero().flatten().tolist())
