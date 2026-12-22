"""CPU test of hook187s4.Hook4 (QB batched arm) against hook187's per-row 'Q' arm (init stored), on a mocked layer:
  kernel = exact GDN write on mode-0 rows of the f32 slab (any deterministic update serves: both hooks see the same kernel);
  codec  = hook.reenc / hook185.dec_O replaced by a phase-dependent rounding (row-wise, batch independent);
  fp8    = hook187.tl_fp8 replaced by torch's e4m3 cast (Triton kernels do not run on CPU; both paths use the same function).
Checks: T1 QB == per-row Q (bitwise) over 30 writes incl. commits at 9, 18, 27; T2 commit count / phases (commit phases TT0, TT0+1, ...);
T3 restore '2' / 'hi' / 'all' rows equal the EX row on the chosen heads after every write (all: whole state);
T4 forced commit at fc: commits at fc and fc + 9, phase 0 at the read after fc, natural phase before; T5 phase formula (n - 1) % 9 for natural rows.
usage: PYTHONPATH=<torch site-packages>:code python3 code/test_hook187s4.py"""
import sys, types
import torch
import hook185 as H5
import hook187 as HK7
import hook187s4 as HK4

K = V = 128; Hh, Hk, NL = 4, 2, 2; BITS = [2, 3, 2, 8]
HK7.tl_fp8 = lambda y: y.contiguous().float().to(torch.float8_e4m3fn)
CODE = {}


def fake_reenc(j, L, d, ro, Xp, te):
    for i in range(ro.numel()):
        r = int(ro[i]); t = int(te[i]); sc = 4.0 + (t % 5)
        CODE[(j, r)] = (torch.round(Xp[i] * sc) / sc, t)


def fake_dec_O(L, d, ia, te, j, quad=True):
    out = []
    for i in range(ia.numel()):
        x, t = CODE[(j, int(ia[i]))]; assert t == int(te[i]), ('decode phase != encode phase', t, int(te[i])); out.append(x.clone())
    return torch.stack(out)


H5.dec_O = fake_dec_O


def make(rows_cfg, MF):
    hk = HK4.Hook4(NL=NL, H=Hh, Hk=Hk, dev='cpu')
    hk.reenc = fake_reenc
    for r, c in rows_cfg.items(): hk.add_arm(r, c)
    for j in range(NL): hk._L[j] = types.SimpleNamespace(bits=BITS)
    D = [dict(f32=torch.zeros(MF, Hh, K, V), mode=torch.zeros(MF, dtype=torch.int32)) for _ in range(NL)]
    return hk, D


def run(rows_cfg, MF, nsteps, seed=0, TT0=7):
    hk, D = make(rows_cfg, MF); g = torch.Generator().manual_seed(seed)
    S0 = [torch.randn(Hh, K, V, generator=g) * 0.1 for _ in range(NL)]
    for j in range(NL): D[j]['f32'][:] = S0[j]          # every row starts from the same stopq state (stored prompt-end state)
    TT = torch.full((MF,), TT0, dtype=torch.int32); hist = []; phases = []
    for n in range(1, nsteps + 1):
        hk.live = set(range(MF)); hk.n = {r: n for r in range(MF)}
        phases.append({r: hk.phase(r) for r in hk.arms})
        hk.pre_step()
        for j in range(NL):
            qc = torch.randn(MF, Hk * K, generator=g).bfloat16(); kc = torch.randn(MF, Hk * K, generator=g).bfloat16()
            vc = torch.randn(MF, Hh * V, generator=g).bfloat16(); gc = (-torch.rand(MF, Hh, generator=g) * 0.1)
            bc = torch.rand(MF, Hh, generator=g).bfloat16(); o = torch.zeros(MF, Hh * V); SS = torch.zeros(MF, Hh, K, V)
            # same inputs for every row (forced text), so rows differ only by their state treatment
            qc[:] = qc[0]; kc[:] = kc[0]; vc[:] = vc[0]; gc[:] = gc[0]; bc[:] = bc[0]
            d = D[j]

            def kern(d=d, kc=kc, vc=vc, gc=gc, bc=bc):
                k = H5.l2n(kc.view(MF, Hk, K).float()).repeat_interleave(Hh // Hk, 1); v = vc.view(MF, Hh, V).float()
                a = gc.float().exp(); b = bc.float(); S = d['f32']
                kS = torch.einsum('nhk,nhkv->nhv', k, S)
                d['f32'] = a[..., None, None] * S + k[..., :, None] * ((v - a[..., None] * kS) * b[..., None])[..., None, :]
            hk.layer(j, qc, kc, vc, gc, bc, o, d, SS, True, MF, kern, TT.clone())
        hk.step_no += 1; hk.post_step(); TT += 1
        hist.append([D[j]['f32'].clone() for j in range(NL)])
    return hk, hist, phases


def main():
    ok = True
    # rows: 0 EX (no arm), 1 Q per-row stored, 2 QB, 3 QB restore 2, 4 QB restore hi, 5 QB restore all, 6 QB forced commit at 13
    cfg = {1: dict(kind='Q', p=9, t0=1, init='stored'), 2: dict(kind='QB', p=9, t0=1), 3: dict(kind='QB', p=9, t0=1, restore='2', exr=0),
           4: dict(kind='QB', p=9, t0=1, restore='hi', exr=0), 5: dict(kind='QB', p=9, t0=1, restore='all', exr=0), 6: dict(kind='QB', p=9, t0=1, fc=13)}
    hk, hist, ph = run(cfg, 7, 30)
    t1 = max(float((h[j][1] - h[j][2]).abs().max()) for h in hist for j in range(NL))
    print('T1 per-row Q vs batched QB max |diff| over 30 writes:', t1); ok &= t1 == 0.0
    nz = max(float((h[j][2] - h[j][0]).abs().max()) for h in hist for j in range(NL))
    print('   (QB differs from EX, as it must):', nz); ok &= nz > 0
    t2 = {r: hk.cc[r][0] for r in (2, 3, 4, 5, 6)}
    print('T2 commit phase counters after 30 writes (TT0 = 7):', t2, '| per-row Q:', hk.st[(1, 0)]['cc'])
    ok &= t2[2] == 7 + 3 and hk.st[(1, 0)]['cc'] == 7 + 3 and t2[6] == 7 + 3     # fc row: commits 9, 13, 22 (+9) -> 3 within 30
    m2 = torch.tensor([b == 2 for b in BITS])
    t3 = []
    for h in hist:
        for j in range(NL):
            t3.append(float((h[j][3][m2] - h[j][0][m2]).abs().max())); t3.append(float((h[j][4][~m2] - h[j][0][~m2]).abs().max()))
            t3.append(float((h[j][5] - h[j][0]).abs().max()))
    print('T3 restore rows vs EX on their heads, max |diff|:', max(t3)); ok &= max(t3) == 0.0
    o3 = max(float((h[j][3][~m2] - h[j][0][~m2]).abs().max()) for h in hist for j in range(NL))
    print('   restore-2 row off its heads differs from EX:', o3); ok &= o3 > 0
    p6 = [p[6] for p in ph]; p2 = [p[2] for p in ph]
    print('T4 forced-commit row phases n=1..30:', p6)
    exp6 = [(n - 1) % 9 if n <= 13 else (n - 14) % 9 for n in range(1, 31)]
    ok &= p6 == exp6
    print('T5 natural QB phases:', p2); ok &= p2 == [(n - 1) % 9 for n in range(1, 31)] and [p[1] for p in ph] == p2
    print('ALL PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)


if __name__ == '__main__': main()
