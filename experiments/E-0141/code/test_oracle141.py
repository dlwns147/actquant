"""run_block (rotated, segmented) vs a naive unrotated implementation written from the K1 definition; random data, CPU float32."""
import re, torch
import tempfile, os, importlib.util
src = open(__file__.replace('test_oracle141', 'oracle141')).read()
with tempfile.TemporaryDirectory() as td:                                     # TorchScript needs a source file
    f = os.path.join(td, 'rb.py'); open(f, 'w').write('import torch\n' + src[src.index('@torch.jit.script'):src.index('def run(batch')])
    sp = importlib.util.spec_from_file_location('rb', f); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
ns = {'run_block': m.run_block}
torch.manual_seed(0); torch.set_grad_enabled(False)
D, H, n, RK = 128, 3, 60, [16, 20, 21, 22]
W = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64))[0]
q = torch.randn(n, H, D).double(); k = torch.randn(n, H, D).double(); k /= k.norm(dim=-1, keepdim=True)
q[..., :] /= q.norm(dim=-1, keepdim=True)
v = torch.randn(n, H, D).double(); a = 1 - torch.rand(n, H).double() * .1; b = torch.rand(n, H).double()
z = lambda *s: torch.zeros(*s)
acc = torch.zeros(1, H, 11, 3, dtype=torch.float64)
ns['run_block']((q @ W).float(), (k @ W).float(), v.float(), a.float(), b.float(), z(H, D, D), [z(H, r, D) for r in RK], z(H, 16, D),
                z(H, 4, D - 16), z(H, 4, D), z(H, 4, D), acc, torch.zeros(n, H, dtype=torch.long), torch.ones(n, H, dtype=torch.bool), 0, RK, z(0, H, D))
ref = torch.zeros(H, 11, 3, dtype=torch.float64)
for h in range(H):
    P = {r: W[:, :r] @ W[:, :r].T for r in RK}; I = torch.eye(D, dtype=torch.float64); Pp = I - P[16]
    S = z(D, D).double(); hist = []                                     # dense; hist = (k, d, step)
    Zs = [z(D, D).double() for _ in RK]; Zr = z(D, D).double(); ring = []  # ring entries [k_perp, d_rollout, d_teacher] (decayed)
    Zt = z(D, D).double()
    for t in range(n):
        kt, qt, vt, at, bt = k[t, h], q[t, h], v[t, h], a[t, h], b[t, h]
        S *= at; Zr *= at; Zt *= at
        for e in ring: e[1] *= at; e[2] *= at
        for Z in Zs: Z *= at
        kv = S.T @ kt; d = bt * (vt - kv)
        rt = Zt + sum((torch.outer(e[0], e[2]) for e in ring), z(D, D).double())      # teacher-forced ring, pre-write
        e_tf = kv - rt.T @ kt
        rr = Zr + sum((torch.outer(e[0], e[1]) for e in ring), z(D, D).double())
        kvh = rr.T @ kt; dr = bt * (vt - kvh)
        old = S.clone(); S += torch.outer(kt, d); o = S.T @ qt
        sres = [(S.T @ qt - (P[r] @ S).T @ qt, old.T @ kt - (P[r] @ old).T @ kt) for r in RK]
        Zr += torch.outer(P[16] @ kt, dr); Zt += torch.outer(P[16] @ kt, d)
        ring.append([Pp @ kt, dr.clone(), d.clone()]); ring = ring[-4:]
        rt = Zt + sum((torch.outer(e[0], e[2]) for e in ring), z(D, D).double())
        rr = Zr + sum((torch.outer(e[0], e[1]) for e in ring), z(D, D).double())
        rows = [(x, y, bt * y) for x, y in sres] + [(o - rt.T @ qt, e_tf, bt * e_tf)]
        for j, r in enumerate(RK):
            kh = Zs[j].T @ kt; dh = bt * (vt - kh); Zs[j] += torch.outer(P[r] @ kt, dh)
            rows.append((o - Zs[j].T @ qt, kv - kh, d - dh))
        rows += [(o - rr.T @ qt, kv - kvh, d - dr), (o, kv, d)]
        ref[h] += torch.stack([torch.stack([x.square().sum() for x in r]) for r in rows])
rel = ((acc[0] - ref).abs() / ref)
print('max rel diff per mode', [round(float(x), 7) for x in rel.amax(dim=(0, 2))])
assert rel.max() < 1e-4
# complete history (ring never evicts) is exact: static rank 128 is the dense recurrence
acc.zero_(); ns['run_block']((q @ W).float(), (k @ W).float(), v.float(), a.float(), b.float(), z(H, D, D), [z(H, r, D) for r in [16, 20, 21, 128]], z(H, 16, D),
    z(H, 4, D - 16), z(H, 4, D), z(H, 4, D), acc, torch.zeros(n, H, dtype=torch.long), torch.ones(n, H, dtype=torch.bool), 0, [16, 20, 21, 128], z(0, H, D))
x = (acc[0, :, 8] / acc[0, :, 10]).sqrt(); print('rank-128 rollout rel err', float(x.max())); assert x.max() < 1e-5
print('OK')
