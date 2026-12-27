"""q9_law.py (GPU): the law of one write of a plan WITH an extra loss of old content as an INPUT ARRAY = E-0194 law149.py with one change: the array comes from env Q9_LOSS = 'NONE' or 'file.npz:key' ([24, 32], <= 0;
added loss a write per head, on in every write of every row), not from the rows' meta. Measure = E-0191 brn11_191.py's text on cmp191.py's codec (brn12_191.py), target T* = A(M0) + E of the matrix BEFORE the scaling,
so the fitted a, b, c contain the loss: an exact codec gives a = x, b = x, c = 0. Out OUT.gain.npz as brn12_191.py, plus loss array in OUT.loss.npy.
usage, env as brn12_191.py (E168_PLAN, E191_CMP, E191_EVERY), through q9_run.py"""
import os, sys, json, numpy as np
D0 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'E-0191', 'code')); sys.path.insert(0, D0)
import cmp191 as CM, torch
CM.KEEP_T = True; BN_ = CM.BN
src_ = os.environ['Q9_LOSS']
X = np.zeros((24, 32), np.float32) if src_ == 'NONE' else np.load(src_.rsplit(':', 1)[0])[src_.rsplit(':', 1)[1]].astype(np.float32)
assert X.shape == (24, 32) and (X <= 0).all() and (X > -1).all(); FA = {}; inst0 = BN_.install; cnt = [0]


def install():
    inst0(); s0 = BN_.ls126.step_ls; assert s0 is CM.step_cmp

    def step(GS, s, j, qc, kc, vc, gc, bc, o, L, d, *a):
        x = d['aux']
        if j not in FA:
            f = torch.zeros(x.shape[1], device=x.device)
            for h, (b, co, ao, nb, na) in enumerate(L.heads): nr = 128 * 128 // 32 if b == 2 else 128; f[ao + nr:ao + na] = float(X[j, h])
            FA[j] = f; cnt[0] += 1
        if src_ != 'NONE': x.copy_(x.float().mul_(1 + FA[j]))
        return s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, *a)
    BN_.ls126.step_ls = step


BN_.install = install
f = os.path.join(D0, 'brn11_191.py'); src = open(f).read()
for a, b in (("c['T'].copy_(SS.reshape(-1)[", "c['Y']=c.get('Y',None) if c.get('Y',None) is not None else torch.zeros_like(c['T']);c['Y'].copy_(CM.BUF['Y'].reshape(-1)[:N * H * 128 * 128].view(N, H, 128, 128)[0::3]);c['T'].copy_(CM.BUF['T'].reshape(-1)["),
             ("T = c['T']; m0 = M0[j];", "m0 = M0[j]; T = c['T'] + hou(m0 - c['Y']);")):
    assert src.count(a) == 1, ('brn11_191.py has changed', a); src = src.replace(a, b)
exec(compile(src, f, 'exec'), globals())
np.save(arg('--out') + '.loss.npy', X); CM.finish(arg('--out')); assert cnt[0] == 24
print(f'[q9law] extra loss {src_}, sum {X.sum():.2f}, on in every write', flush=True)
