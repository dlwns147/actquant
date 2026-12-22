"""CPU tests of replay190w / rec190w / gate190w / mkspecs190w on tiny synthetic data (container env187; TEST_DEV=cuda uses the engine's own codec fit). usage: test190w.py
W1 R at every width == replay190.run_chunk's RSR-W rread with the record's heads set to that width, both folds; check mode on those files (known PASS and FAIL)
W2 norm / gate == transformers' Qwen3_5RMSNormGated; O and the Gram quadratic forms == brute force through out_proj; diag(G) == O; one layer at a time == both at once; record without z refused
W3 live check: an engine output equal to the HX replay gives ratio 1 (PASS), a wrong one FAILs
W4 recorder hook: z, x and out_proj / norm weights land at the right (row, step, layer), with a stub model and recorder
W5 gate: exchanges are equal-byte and complete; predicted / measured change == brute force; planted O-better, R-better and agreeing cases read as such; plans within bytes; long-spec picker"""
import os, sys, tempfile, types, subprocess
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calw190 as CW, replay190 as R9, replay190w as RW, gate190w as GT, rec190w as RC, mkspecs190w as MK
import replay187 as RP, replay187d as RD
K = V = 128; NL, H, Hk, M = 2, 4, 2, 8; NOUT = 40; BITS = [[2, 3, 4, 8], [6, 2, 3, 4]]; DEV = torch.device(os.environ.get('TEST_DEV', 'cpu'))
torch.manual_seed(0); cod = RD.CodecD(DEV); fails = []; heads = [(j, h) for j in range(NL) for h in range(H)]


def check(c, m): print(('ok   ' if c else 'FAIL ') + m, flush=True); (None if c else fails.append(m))


def make_rec(T, rid='h0_R0', seed=0, bits=BITS, z=True):
    """replay187 record format (as test_replay190.make_rec) plus the gate input z"""
    g = torch.Generator().manual_seed(100 + seed); rn = lambda *s: torch.randn(*s, generator=g); Q = torch.linalg.qr(torch.randn(K, K, generator=torch.Generator().manual_seed(9)))[0] * (torch.arange(1, K + 1) ** -0.7)
    inp = dict(q=(rn(T, NL, Hk, K) @ Q.T).bfloat16(), k=(rn(T, NL, Hk, K) @ Q.T).bfloat16(), v=(rn(T, NL, H, V) * 0.5).bfloat16(), g=torch.log(0.95 + 0.049 * torch.rand(T, NL, H, generator=g)), b=(0.1 + 0.8 * torch.rand(T, NL, H, generator=g)).bfloat16())
    f8 = lambda x: ((x / (x.abs().amax(-1, keepdim=True) / 448)).to(torch.float8_e4m3fn).view(torch.uint8), x.abs().amax(-1) / 448); init, layers = {}, {}
    for j in range(NL):
        w = torch.rand(H, K, generator=g) + 0.5; bt = torch.tensor(BITS[j]); O = cod.q((rn(H, K, V) * 0.05).to(DEV), bt.to(DEV), w.to(DEV), torch.full((H,), 36, device=DEV), cod.psi([(j, h) for h in range(H)], DEV))[0].cpu()
        (cp, sp), (cv, sv) = f8(rn(M, H, K) * 0.05), f8(rn(M, H, V) * 0.5); init[j] = dict(O0=O, qp=cp, qps=sp, qv=cv, qvs=sv, TT0=37); layers[j] = dict(bits=torch.tensor(bits[j]).int(), w=w, l2=True)
    if z: inp['z'] = (rn(T, NL, H, V)).bfloat16()
    return dict(rid=rid, kind='R', t0=0, T=T, NL=NL, H=H, Hk=Hk, inputs=inp, init=init, layers=layers, snap={}, snap_heads=torch.zeros(0, 2, dtype=torch.long))


def bases_of(rs):
    st = {r['rid']: CW.hist_stats(r, heads, DEV, 4, 1) for r in rs}; F = CW.folds(st); return {n: dict(CW.fit(st, F[n]), fit_rids=np.array(F[n])) for n in 'AB'}


def weights():
    g = torch.Generator().manual_seed(5); return {j: (torch.randn(NOUT, H * V, generator=g).to(DEV) * 0.05, (torch.rand(V, generator=g) + 0.5).to(DEV), 1e-6) for j in range(NL)}


T = 8; R = make_rec(T); B = bases_of([R, make_rec(T, 'h1_R0', 1)]); W = weights(); dbg = {}
full = RW.run_chunk(R, [0, 1], cod, DEV, B, list(range(len(heads))), W, dbg=dbg)


def w1():
    worst = 0.0; old = {}
    for wi, w in enumerate(RW.WIDTHS):
        Rw = dict(R, layers={j: dict(R['layers'][j], bits=torch.full((H,), w, dtype=torch.int32)) for j in range(NL)})
        o, arms = R9.run_chunk(Rw, heads, cod, DEV, B, list(range(len(heads))), (32.0,), track=())
        for f, F in enumerate('AB'):
            k = next(n for n, a in enumerate(arms) if a[:3] == ('RSR-W', F, 32.0)); worst = max(worst, float(np.abs(full['Rc'][:, f, wi].sum(-1) / o['rread'][:, k] - 1).max()))
    check(worst <= 1e-5, f'W1 R == replay190 RSR-W rread at widths 2,3,4,6,8 and both folds: largest relative difference {worst:.1e} (limit 1e-5)')
    m = full['Rc'].sum(-1).mean((0, 1)); check(bool((np.diff(m) < 0).all()), f'W1 mean read error falls with width: {[float(f"{x:.3g}") for x in m]}')
    o, arms = R9.run_chunk(R, heads, cod, DEV, B, list(range(len(heads))), (32.0,), track=())
    old = dict(o, rid=R['rid'], heads=np.array(heads), w0=np.array([b for x in BITS for b in x]), arm_layout=np.array([a[0] for a in arms]), arm_fold=np.array([a[1] for a in arms]), arm_lam=np.array([a[2] for a in arms]))
    new = dict(full, rid=R['rid'], heads=np.array(heads), widths=np.array(RW.WIDTHS), w0=old['w0']); d, _ = RW.compare_old(new, old)
    bad = dict(new, Rc=new['Rc'] * 1.001); d2, _ = RW.compare_old(bad, old); check(d.max() <= 1e-5 < d2.max(), f'W1 check mode at HX widths: {d.max():.1e} (PASS), scaled by 1.001: {d2.max():.1e} (FAIL)')


def w2():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNormGated as Gated
    o, e, z = torch.stack(dbg['o']), torch.stack(dbg['e']), torch.stack(dbg['z']); nh = len(heads)
    Y = torch.zeros(T, nh, RW.NS, NOUT, dtype=torch.float64)
    for n, (j, h) in enumerate(heads):
        mod = Gated(V, eps=1e-6).to(DEV)
        with torch.no_grad(): mod.weight.copy_(W[j][1])
        gate = z[:, n].to(DEV)[:, None].expand(T, RW.NS, V).reshape(-1, V); ref = o[:, n].to(DEV)[:, None].expand(T, RW.NS, V)
        with torch.no_grad(): dy = (mod((ref + e[:, n].to(DEV)).reshape(-1, V), gate) - mod(ref.reshape(-1, V), gate)) @ W[j][0][:, h * V:(h + 1) * V].T
        Y[:, n] = dy.view(T, RW.NS, NOUT).double().cpu()
    Ob = Y.pow(2).sum((0, 3)).view(nh, 2, 5).numpy(); rel = np.abs(full['Oc'].sum(-1) / Ob - 1).max(); check(rel < 1e-4, f'W2 O == brute force through Qwen3_5RMSNormGated and out_proj: {rel:.1e}')
    rng = np.random.default_rng(1); worst = 0.0
    for trial in range(20):
        w = rng.integers(0, 5, nh); f = trial % 2
        for x in range(NL):
            v = np.arange(H) * 5 + w[x * H:(x + 1) * H]; q = full['G'][x, f].sum(-1)[np.ix_(v, v)].astype(float).sum()
            bf = sum(Y[:, x * H + h, f * 5 + w[x * H + h]] for h in range(H)).pow(2).sum().item(); worst = max(worst, abs(q / bf - 1))
    check(worst < 1e-4, f'W2 v^T G v == |combined layer output change|^2 for 20 width plans: {worst:.1e}')
    dg = np.stack([np.diagonal(full['G'][x, f].sum(-1)) for x in range(NL) for f in range(2)]).reshape(NL, 2, H, 5).transpose(0, 2, 1, 3).reshape(nh, 2, 5); rel = np.abs(dg / full['Oc'].sum(-1) - 1).max(); check(rel < 1e-5, f'W2 diag(G) == O: {rel:.1e}')
    one = RW.run_chunk(R, [1], cod, DEV, B, list(range(H, 2 * H)), W); d = max(float(np.abs(one[k].sum(-1) / full[k][s].sum(-1) - 1).max()) for k, s in (('Rc', slice(H, None)), ('Oc', slice(H, None)))); dG = float(np.abs(one['G'][0] - full['G'][1]).max() / np.abs(full['G'][1]).max())
    check(d < 1e-5 and dG < 1e-5, f'W2 layer 1 alone == layer 1 inside a two-layer chunk: R, O {d:.1e}, G {dG:.1e}')
    try: RW.run_chunk(make_rec(T, z=False), [0, 1], cod, DEV, B, list(range(len(heads))), W); check(False, 'W2 record without z accepted')
    except AssertionError as ex: check('rec190w' in str(ex), 'W2 a record without z is refused with W, and runs R-only: ' + str(sorted(RW.run_chunk(make_rec(3, z=False), [0], cod, DEV, B, list(range(H))))))


def w3():
    X = RP.prep(R['inputs'], heads, Hk, H, DEV, True); O, P, Vq, TT0 = RW.start(R, heads, DEV, torch.float32); bits = torch.tensor([b for x in BITS for b in x], device=DEV)
    wB = torch.stack([R['layers'][j]['w'][h] for j, h in heads]).to(DEV); psi = cod.psi(heads, DEV); xs = []
    for i in range(T):
        q, k, v, a, b = (X[z][i] for z in ('q', 'k', 'v', 'a', 'b')); bk = b[:, None] * k; roll, pre, Pn, Vn = RW.queue_step(k, v, a, b, P, Vq)
        om = a[:, None, None] * (O - bk[:, :, None] * RW.rd(k, O)[:, None, :]) + roll; xs.append(RW.rd(q, om + pre).view(NL, H, V).cpu()); O = cod.q(om, bits, wB, torch.full((len(heads),), TT0 + i, device=DEV), psi)[0]; P, Vq = Pn, Vn
    Re = dict(R, inputs=dict(R['inputs'], x=torch.stack(xs))); w0 = bits.cpu().numpy()
    a = RW.live_summary(RW.live_chunk(Re, [0, 1], cod, DEV, W), w0); r2 = a['by_width'][2]
    check(a['verdict'] == 'PASS' and r2['rel_diff'] < 1e-6, f'W3 live check on the replay\'s own output: PASS, 2-bit rel diff {r2["rel_diff"]:.1e}, read ratio {r2["read_ratio"]:.6f}, output ratio {r2["out_ratio"]:.6f}')
    bad = dict(R, inputs=dict(R['inputs'], x=torch.stack(xs) * 1.02)); b = RW.live_summary(RW.live_chunk(bad, [0, 1], cod, DEV, W), w0); check(b['verdict'] == 'FAIL', f'W3 output off by 2 %: FAIL (2-bit read ratio {b["by_width"][2]["read_ratio"]:.3f})')


def w4():
    class Qwen3_5GatedDeltaNet(torch.nn.Module):
        def __init__(s, j):
            super().__init__(); s.layer_idx = j; s.norm = torch.nn.Module(); s.norm.weight = torch.nn.Parameter(torch.arange(V) + 1.0 + j); s.norm.variance_epsilon = 1e-6; s.norm.forward = lambda x, z: x
            s.out_proj = torch.nn.Linear(H * V, 6, bias=False).bfloat16()

    class Rec:
        def __init__(s): s.rows = {1: dict(rid='r1', t0=10, T=3, buf=None)}; s.NL, s.H, s.dev = 2, H, torch.device('cpu'); s.saved = None
        def step(s, hook, j, qc, kc, vc, gc, bc, L, d, l2, m, te_all, inner):
            for r, R_ in s.rows.items():
                if R_['buf'] is None: R_['buf'] = {}
        def save(s, out, info): s.saved = {r: dict(R_['buf']) for r, R_ in s.rows.items()}

    R7 = types.SimpleNamespace(Recorder=type('Recorder', (Rec,), {}), REC=None); R7.Recorder.step, R7.Recorder.save = Rec.step, Rec.save; RC.patch_recorder(R7); R7.REC = R7.Recorder()
    model = torch.nn.ModuleList([Qwen3_5GatedDeltaNet(1), Qwen3_5GatedDeltaNet(0)]); store = {}; RC.register(model, R7, store, nl=2); want = {}
    hook = types.SimpleNamespace(live={0, 1}, n={1: 9})
    for n_ in range(9, 14):                                        # window = n 10, 11, 12
        hook.n[1] = n_
        for j, m in ((0, model[1]), (1, model[0])):
            R7.REC.step(hook, j, None, None, None, None, None, None, None, True, 2, None, None)
            x, z = torch.randn(2 * H, V).bfloat16(), torch.randn(2 * H, V).bfloat16(); m.norm(x, z); want[n_, j] = (x.view(2, H, V)[1], z.view(2, H, V)[1])
    R7.REC.save('o', {}); Bf = R7.REC.saved[1]
    ok = all(torch.equal(Bf['x'][i, j], want[10 + i, j][0]) and torch.equal(Bf['z'][i, j], want[10 + i, j][1]) for i in range(3) for j in range(2))
    ok_w = all(torch.allclose(store[j]['W'], model[1 - j].out_proj.weight.float(), atol=1e-2) and torch.equal(store[j]['nw'], model[1 - j].norm.weight.float()) for j in range(2))
    check(ok and ok_w and 'zseen' not in Bf and Bf['z'].shape == (3, 2, H, V), f'W4 recorder hook: z / x at (row, step, layer) {ok}, out_proj and norm weight per layer {ok_w}')


def fake_runs(kind, n_hist=8, nl=2, h=32, seed=0):
    """run files with planted structure: per head / width vectors in 16-d; 'O': R unrelated to the output; 'R': R proportional to the output energies, O scrambled; 'same': O = 3 R"""
    rng = np.random.default_rng(seed); nh = nl * h; amp = 2.0 ** -np.arange(5) ; scaleO = rng.lognormal(0, 1, nh); scaleX = rng.lognormal(0, 1, nh); base = rng.standard_normal((nh, 5, 64)) / 8; D = []
    for n in range(n_hist):
        p = (base + 0.05 * rng.standard_normal((nh, 5, 64)) / 8) * (scaleO[:, None, None] * amp[None, :, None]) ** 1
        G = np.stack([np.stack([(lambda q: q @ q.T)(p[x * h:(x + 1) * h].reshape(h * 5, -1)) for f in range(2)]) for x in range(nl)])[..., None]
        energy = (p ** 2).sum(-1); unrel = scaleX[:, None] * amp ** 2
        Oc, Rc = dict(O=(energy, unrel), R=(unrel, energy), same=(energy, energy / 3))[kind]
        D.append(dict(Rc=np.repeat(Rc[:, None, :, None], 2, 1), Oc=np.repeat(Oc[:, None, :, None], 2, 1), G=G, own='AB'[n % 2], rid=f'h{n}', heads=np.array([(j, k) for j in range(nl) for k in range(h)]), layers=np.arange(nl)))
    return D


def w5():
    AL = GT.AL; rng = np.random.default_rng(2); bi = rng.integers(0, 5, 32); E = GT.exchanges(bi); a, ta, b, tb = E.T
    d = AL.UNITS[ta] - AL.UNITS[bi[a]] + AL.UNITS[tb] - AL.UNITS[bi[b]]
    brute = sum(1 for x in range(32) for y in range(32) if x != y for t in range(5) for u in range(5) if AL.UNITS[t] > AL.UNITS[bi[x]] and AL.UNITS[t] - AL.UNITS[bi[x]] == AL.UNITS[bi[y]] - AL.UNITS[u])
    check(bool((d == 0).all()) and len(E) == brute and bool((AL.UNITS[ta] > AL.UNITS[bi[a]]).all()), f'W5 exchanges: {len(E)} equal-byte up / down pairs, all of them (brute force {brute})')
    p = rng.standard_normal((32 * 5, 7)); G = p @ p.T; c = rng.random((32, 5)); m, md = GT.measured_change(G, bi, E); pr = GT.pred_change(c, bi, E); worst = 0.0
    val = lambda w: float((p[np.arange(32) * 5 + w].sum(0) ** 2).sum())
    for n in rng.choice(len(E), 30):
        w = bi.copy(); w[a[n]] = ta[n]; w[b[n]] = tb[n]; worst = max(worst, abs(m[n] - (val(w) - val(bi))), abs(pr[n] - (c[np.arange(32), w].sum() - c[np.arange(32), bi].sum())), abs(md[n] - (np.diag(G)[np.arange(32) * 5 + w].sum() - np.diag(G)[np.arange(32) * 5 + bi].sum())))
    check(worst < 1e-8, f'W5 predicted and measured change == brute force: {worst:.1e}')
    base = np.array(([2, 3, 4, 6, 8] * 13)[:64])
    for kind, want in (('O', 'O'), ('R', 'R'), ('same', 'R')):
        res, plans = GT.analyse(fake_runs(kind), base, boot=200); t = res['test']
        check(res['choice'] == want and all(v <= GT.cap_of(base) * AL.UNIT + AL.FIX for v in res['bytes'].values()),
              f'W5 planted {kind}: choice {res["choice"]} ({res["reading"]}); disagree {t["disagree_share"]:.3f}' + (f', O right {t["O_right"]:.3f} CI {[round(x, 3) for x in t["O_right_ci"]]}' if t['disagree'] else ''))
    check(AL.by(GT.plan(rng.random((768, 5)))) <= AL.BUDGET == 6997856, 'W5 768-head plan within 6,997,856 B')
    check(AL.UNITS.tolist() == [21, 26, 34, 50, 66], f'W5 ledger units (256 B) by width {AL.UNITS.tolist()}')
    spec = dict(seed=187, rows=[dict(rid=f'h{i}_{a_}', group=f'h{i}', t_b=1024, hist=[0] * (3000 if i % 3 else 2000), meta=dict(arm=a_, W=256)) for i in range(12) for a_ in ('EX', 'R0')])
    s, lr = MK.long_spec(spec, dict(A={f'h{i}_R0' for i in range(6)}, B={f'h{i}_R0' for i in range(6, 12)}), 1535, 3)
    check(len(lr) == 6 and len(s['rows']) == 12 and all(r['n_end'] == 2560 and r['meta']['W'] == 1535 and len(r['hist']) >= 2560 for r in s['rows']), f'W5 long spec: {lr}')


for fn in (w1, w2, w3, w4, w5): fn()
print(f'{len(fails)} failures' if fails else 'ALL PASS'); sys.exit(1 if fails else 0)
