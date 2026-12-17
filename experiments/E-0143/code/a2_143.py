"""stb1 A2 / obligation 3 check on real L21 h1 states: homogeneity of Q_w (deployed _gga), restored max / min, FP8 restore, and the full PW-S8 decode step
(state, queue scales and v all scaled by gamma; 16 steps = two queue cycles). usage: python a2_143.py inputs.npz out.json"""
import sys, json
import numpy as np
import torch
import replay143 as R
R.HEADS[:] = [1]
dev = 'cuda'; K, V, H = R.K, R.V, R.H
z = np.load(sys.argv[1]); w = torch.from_numpy(z['w']).to(dev).contiguous(); vs = torch.from_numpy(z['vs']).to(dev); S0 = torch.from_numpy(z['S0']).to(dev)
tiles = torch.stack([x[1].T for x in [S0, *vs]])                                    # real [K, V] states of head 1
GAM = [0.5, 2.0, 1024.0, 1 / 1024, 0.7, 1.1, 3.0, 1e-3, 1e3, 1e-5, 1e5, 1e-9, 1e9]
out = {}
for b in (2, 3, 4):
    q = R.Codec(b, w); res = {}
    for gm in GAM:
        rel, ext, gext = [], [], []
        for Z in tiles:
            Z = Z[None]
            a = R.qw(q, Z, w); c = R.qw(q, Z * gm, w)
            rel.append(float((c.double() - gm * a.double()).norm() / (gm * a.double()).norm()))
            ext.append(max(abs(float(c.max() / (gm * a.max())) - 1), abs(float(c.min() / (gm * a.min())) - 1)))
            G = lambda X: X[0, :32 if b == 2 else 1, :32]                            # first scale group (b=2: 32-value blocks; else row 0)
            gext.append(max(abs(float(G(c).max() / (gm * G(a).max())) - 1), abs(float(G(c).min() / (gm * G(a).min())) - 1)))
        res[f'{gm:g}'] = dict(rel_max=max(rel), rel_med=float(np.median(rel)), extrema_rel_max=max(ext), group_extrema_rel_max=max(gext))
    ep = []                                                                         # end-point preservation: restored |max| of the tile / input |max|
    for Z in tiles:
        a = R.qw(q, Z[None], w)[0]; ep.append((float(a.max() / Z.max()), float(a.min() / Z.min())))
    out[f'qw_w{b}'] = res; out[f'endpoint_w{b}'] = dict(max_ratio=[min(e[0] for e in ep), max(e[0] for e in ep)], min_ratio=[min(e[1] for e in ep), max(e[1] for e in ep)])
x = tiles[-1]
out['fp8'] = {f'{gm:g}': float((lambda a, c: (c[0] * c[1][..., None] - gm * a[0] * a[1][..., None]).norm() / (gm * a[0] * a[1][..., None]).norm())(R.fp8(x), R.fp8(x * gm))) for gm in GAM}
k = torch.from_numpy(z['k'][:64]).to(dev); v = torch.from_numpy(z['v'][:64]).to(dev); g = torch.from_numpy(z['g'][:64]).to(dev); be = torch.from_numpy(z['b'][:64]).to(dev)
for b in (2, 3, 4, 32):
    res = {}
    for gm in GAM:
        c0, c1 = R.Codec(b, w), R.Codec(b, w); c0.prompt_end(S0)
        for t in range(16): c0.step(k[t:t + 1].contiguous(), v[t:t + 1].contiguous(), g[t:t + 1].contiguous(), be[t:t + 1].contiguous())   # fills the queue
        c1.ssm[:] = c0.ssm * gm; c1.Q[0][:] = c0.Q[0]; c1.Q[2][:] = c0.Q[2]; c1.Q[1][:] = c0.Q[1] * gm; c1.Q[3][:] = c0.Q[3]     # queue p scale x gamma
        d = []
        for t in range(16, 32):
            c0.step(k[t:t + 1].contiguous(), v[t:t + 1].contiguous(), g[t:t + 1].contiguous(), be[t:t + 1].contiguous())
            c1.step(k[t:t + 1].contiguous(), (v[t:t + 1] * gm).contiguous(), g[t:t + 1].contiguous(), be[t:t + 1].contiguous())
            a = c0.logical().double() * gm; d.append(float((c1.logical().double() - a).norm() / a.norm()))
        res[f'{gm:g}'] = dict(first8_max=max(d[:8]), second8_max=max(d[8:]))
    out[f'step_w{b}'] = res
json.dump(out, open(sys.argv[2], 'w'), indent=1)
print(json.dumps(out))
