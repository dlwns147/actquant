"""E-0188 step-2 CPU tests (no GPU, no engine): packed sidecar hook, allocation plans, scorer.
S1 hook188s2 SCP (pack_init False) == stage-1 hook188 SC8c, bitwise, on a synthetic multi-layer replay (reads o, stored M); SCP with
   pack_init True differs (control: the init rounding is seen).
S2 unpack8(pack8(M)) == lib188.q8(M) bitwise (random, zero and tiny columns); codes int8, scales fp16.
S3 hook188s2 SCI == stage-1 hook188 SCc bitwise (ideal sidecar).
S4 packed sidecar runtime tensors = 399,360 B per row at NL 24, H 32, m 4 (alloc_report from the allocated tensors).
S5 plans: alloc188s2 DPF / DPR / HXG within budget; DPR width ledger + 399,360 == 6,997,856 (slack 0); DP optimum <= greedy at equal budget;
   DP(p69) full budget == E-0187's alloc187.plan; DPF differs from E-0128 H7 in <= 3 heads (E-0187 finding).
S6 scorer ana188s2 on synthetic outputs: planted effects recovered (CB, DD, EXg, INC) and each verdict branch reached.
usage: test188s2.py   (PYTHONPATH = code; CUDA hidden)"""
import os, sys, json, subprocess, tempfile, copy
import numpy as np, torch
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
os.environ['E188_EXACT'] = '1'
torch.set_num_threads(4)
import hook188 as H8, hook188s2 as HS, lib188 as L8
ok = []


def check(name, cond, info=''):
    ok.append((name, bool(cond))); print(('PASS ' if cond else 'FAIL ') + name, info, flush=True)


NL, H, Hk, K = 3, 32, 16, 128; t0 = 1024; dev = 'cpu'
g = torch.Generator().manual_seed(0)
G0 = torch.randn(NL, H, K, 32, generator=g)
C = dict(Opool=(G0 @ G0.transpose(-1, -2)).float(), nnls=torch.rand(NL, H, 3, generator=g), Lc=torch.linalg.qr(torch.randn(NL, H, K, 8, generator=g))[0],
         Lw=torch.linalg.qr(torch.randn(NL, H, K, 8, generator=g))[0], s_V=0.6, gamma=torch.randn(NL, H, generator=g) * 0.1, gamma_pool=0.05)
M0 = torch.randn(NL, H, K, 4, generator=torch.Generator().manual_seed(5), dtype=torch.float64) * 3


def replay(kind, steps=6, pack_init=False):
    """slot 1 = the sidecar row, m = 2 rows; returns the o outputs and the final stored M per layer"""
    m = 2
    if kind in ('SC8c', 'SCc'):
        hk = H8.Hook(NL, H, Hk, dev); hk.C = C; hk.add_arm(1, dict(kind=kind, layers=list(range(NL)), t0=t0, nw=256)); hk.finalize()
        for j in range(NL): hk.Lj[j]['Mon'][:] = True; hk.Lj[j]['M'][0] = M0[j]; hk._L[j] = None
        H8.dec_O = lambda L, d, ni, te, jj: torch.zeros(ni.numel(), H, K, K)
    else:
        hk = HS.Hook(NL, H, Hk, dev, m=4, consts=C, pack_init=pack_init); hk.add_arm(1, dict(kind=kind, layers=list(range(NL)), t0=t0, nw=256)); hk.finalize(m)
        for j in range(NL):
            hk.on[(1, j)] = True
            if kind == 'SCI': hk.Mi[j][1] = M0[j].clone()
            elif pack_init: hk._put(1, j, M0[j].clone())
            else: hk.M0[(1, j)] = M0[j].clone(); hk._put(1, j, M0[j].clone())
    outs = []
    for st in range(steps):
        n = t0 + st; hk.live = {0, 1}; hk.n = {0: n, 1: n}; hk.step_no = st
        for j in range(NL):
            gs = torch.Generator().manual_seed(10_000 * st + j)
            qc = torch.randn(m * Hk * K, generator=gs); kc = torch.randn(m * Hk * K, generator=gs); vc = torch.randn(m * H * K, generator=gs)
            gc = -torch.rand(m * H, generator=gs) * 0.1; bc = torch.rand(m * H, generator=gs)
            o = torch.randn(m * H * K, generator=gs); SS = torch.randn(m, H, K, K, generator=gs)
            hk.layer(j, qc, kc, vc, gc, bc, o, dict(mode=torch.ones(m, dtype=torch.long)), SS, True, m, lambda: None, torch.zeros(m, dtype=torch.int32))
            outs.append(o.clone())
    if kind in ('SC8c', 'SCc'): Ms = [hk.Lj[j]['M'][0].clone() for j in range(NL)]
    elif kind == 'SCI': Ms = [hk.Mi[j][1].clone() for j in range(NL)]
    else: Ms = [HS.unpack8(hk.Mc[j][1], hk.Ms[j][1]) for j in range(NL)]
    return outs, Ms


def mx(a, b): return max(float((x.double() - y.double()).abs().max()) for x, y in zip(a, b))


# S1 / S3
oa, Ma = replay('SC8c'); ob, Mb = replay('SCP', pack_init=False)
check('S1 SCP (pack_init False) == stage-1 SC8c: reads o', mx(oa, ob) == 0.0, f'max abs diff {mx(oa, ob):.1e}')
check('S1 SCP (pack_init False) == stage-1 SC8c: stored M', mx(Ma, Mb) == 0.0, f'max abs diff {mx(Ma, Mb):.1e}')
oc, _ = replay('SCP', pack_init=True)
check('S1 control: pack_init True changes the reads (the init rounding is visible)', mx(oa, oc) > 0, f'max abs diff {mx(oa, oc):.1e}')
oi, Mi = replay('SCI'); oj, Mj = replay('SCc')
check('S3 SCI == stage-1 SCc (ideal fp64 sidecar): reads and M', mx(oi, oj) == 0.0 and mx(Mi, Mj) == 0.0, f'{mx(oi, oj):.1e} / {mx(Mi, Mj):.1e}')
check('S1 the sidecar changes the reads (vs ideal)', mx(oa, oi) > 0, f'{mx(oa, oi):.1e}')

# S2
Mx = torch.randn(7, 32, 128, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(3)) * torch.logspace(-6, 3, 7, dtype=torch.float64)[:, None, None, None]
Mx[0, :, :, 1] = 0; Mx[1, 3, :, 2] = 1e-9
c_, s_ = HS.pack8(Mx)
check('S2 unpack8(pack8(M)) == lib188.q8(M) bitwise', torch.equal(HS.unpack8(c_, s_), L8.q8(Mx)), f'dtypes {c_.dtype} {s_.dtype} shapes {list(c_.shape)} {list(s_.shape)}')

# S4
C24 = dict(C, Lc=torch.linalg.qr(torch.randn(24, 32, K, 8, generator=g))[0])
h24 = HS.Hook(24, 32, 16, dev, m=4, consts=C24); h24.add_arm(0, dict(kind='SCP', layers=list(range(24)), t0=t0, nw=256)); h24.finalize(3)
ar = h24.alloc_report()
check('S4 packed sidecar runtime bytes per row == 768 x 520 == 399,360', ar['sidecar_bytes_per_row'] == 399360 == ar['expected'], json.dumps(ar['tensors']))

# S5
import alloc188s2 as AS, alloc187 as A
c, P = AS.plans(); cost = lambda b: float(c[np.arange(A.n), [A.MENU.index(int(x)) for x in b]].sum())
H7 = np.load(f'{here}/bits_H7.npy').astype(int)
check('S5 DPF within budget, == alloc187.plan(c69)', A.by(P['DPF']) <= A.BUDGET and (P['DPF'] == A.plan(c)).all(), f'bytes {A.by(P["DPF"])}')
check('S5 DPR width ledger + sidecar == budget (slack 0) and <=', A.by(P['DPR']) + AS.SC_TOTAL == A.BUDGET, f'{A.by(P["DPR"])} + {AS.SC_TOTAL}')
check('S5 DP <= greedy at the same reduced budget (cost DPR <= HXG)', cost(P['DPR']) <= cost(P['HXG']) + 1e-15 and A.by(P['HXG']) + AS.SC_TOTAL <= A.BUDGET,
      f'{cost(P["DPR"]) * 1e6:.2f} vs {cost(P["HXG"]) * 1e6:.2f} e-6')
check('S5 DPF ~ H7 (E-0187: 3 heads)', int((P['DPF'] != H7).sum()) <= 3, f'{int((P["DPF"] != H7).sum())} heads differ')
check('S5 DPR <= DPF elementwise (the withheld bytes come from narrowing only)', bool((P['DPR'] <= P['DPF']).all()), f'{int((P["DPR"] < P["DPF"]).sum())} heads narrower')

# S6 scorer on synthetic outputs
def fake(path, eff, seed, x_flip=False):
    rr = np.random.default_rng(seed); L = []
    for w in 'TS':
        for i in range(8):
            hid = f'{w}{i:03d}'; base = 0.03 + 0.01 * rr.random()
            for plan, arm, key in (('HX1017', 'R0', 'A1'), ('DPF', 'R0', 'A2'), ('DPR', 'R0', 'A3'), ('DPR', 'SCP', 'A4'), ('HX1017', 'SCP', 'HXsc'), ('DPR', 'SCI', 'A4i')):
                mu = base + eff[key] + 0.0005 * rr.standard_normal()
                st = [[0, 0, 0, 0, 0.0]] * 16 + [[0, 0, 0, 0, float(mu + 0.002 * rr.standard_normal())] for _ in range(256)]
                kx = None if plan == 'HX1017' else [[1024 + t, float((mu if not x_flip else base - eff[key]) + 0.0001 * t / 256)] for t in range(256)]
                L.append(dict(plan=plan, t_b=1024, stat_from=1008, st=st, klx=kx, meta=dict(arm=arm, window=w, hid=hid, W=256)))
    with open(path, 'w') as f:
        for x in L: f.write(json.dumps(x) + '\n')


cases = {'ADVANCE': dict(A1=0.006, A2=0.004, A3=0.008, A4=0.0, HXsc=-0.005, A4i=-0.001),
         'RETIRE': dict(A1=0.0, A2=0.0, A3=0.002, A4=0.002, HXsc=-0.005, A4i=0.002),
         'SELECTIVE': dict(A1=0.0, A2=-0.004, A3=0.006, A4=0.003, HXsc=-0.005, A4i=0.003),
         'EXCHANGE_NOT_INCUMBENT': dict(A1=-0.003, A2=0.004, A3=0.008, A4=0.0, HXsc=-0.005, A4i=0.0),
         'INCONCLUSIVE_reference_sensitive': dict(A1=0.006, A2=0.004, A3=0.008, A4=0.0, HXsc=-0.005, A4i=-0.001)}
td = tempfile.mkdtemp()
for v, eff in cases.items():
    fp = f'{td}/{v}.jsonl'; fake(fp, eff, 1, x_flip=(v == 'INCONCLUSIVE_reference_sensitive'))
    r = subprocess.run([sys.executable, f'{here}/ana188s2.py', f'{td}/{v}.json', fp], capture_output=True, text=True)
    o = json.load(open(f'{td}/{v}.json')) if r.returncode == 0 else {}
    got = o.get('decision', {}).get('verdict')
    extra = ''
    if v == 'ADVANCE' and got:
        cT = o['own']['T']['contrasts']; extra = f"CB {cT['CB']['m']:.4f} (8e-3) DD {cT['DD']['m']:.4f} (4e-3) EXg {cT['EXg']['m']:.4f} (4e-3) INC {cT['INC']['m']:.4f} (6e-3)"
        check('S6 planted contrasts recovered (T)', abs(cT['CB']['m'] - 0.008) < 1e-3 and abs(cT['DD']['m'] - 0.004) < 1e-3 and abs(cT['EXg']['m'] - 0.004) < 1e-3
              and abs(cT['INC']['m'] - 0.006) < 1e-3, extra)
    check(f'S6 verdict branch {v}', got == v, f'got {got} {r.stderr[-300:] if r.returncode else ""}')
print(f'{sum(x for _, x in ok)}/{len(ok)} passed'); sys.exit(0 if all(x for _, x in ok) else 1)
