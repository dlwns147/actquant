"""Tests of replay187d / score187d0 (container env187; TEST_DEV=cpu default, cuda = the engine's own codec fit). Synthetic record of replay187's test format.
D1 HX == replay187 HX bit for bit (rerr, rerr_late, ferr, e2c); on_grid(om, own grid) == Q(om)            D2 one write: e_con + e_inc == e; scalar example of review v7
D3 reconstruction C + I + P == HX - exact (<= 1e-3; read identity), and an independent per-head loop gives the same parts
D4 identity codec: zero error in every layout, C = I = 0 (with the real fp8 queue: P == the whole error)
D5 LAZY: legal integer codes, fp16 factors constant per block, decode from the packed fields only; increments unbiased over hash seeds, also at the
   range ends; beta = 0, a = 1, empty queue: codes unchanged; decay-only: codes unchanged until g <= 1/2, then exactly one full re-encode
D6 scorer on synthetic files with known answer"""
import os, sys, tempfile
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay187 as RP, replay187d as RD, score187d0 as SC
K = V = 128; NL, H, Hk, T, M = 2, 4, 2, 20, 8; BITS = [[2, 3, 4, 8], [6, 2, 3, 4]]; DEV = torch.device(os.environ.get('TEST_DEV', 'cpu')); W = RP.WIDTHS
torch.manual_seed(0); cod = RD.CodecD(DEV); fails = []; heads = [(j, h) for j in range(NL) for h in range(H)]


def check(c, m): print(('ok   ' if c else 'FAIL ') + m, flush=True); (None if c else fails.append(m))


def make_rec(T=T, a=None, beta=None, queue=True):
    w = [torch.rand(H, K) + 0.5 for _ in range(NL)]; g = torch.log(0.85 + 0.149 * torch.rand(T, NL, H)) if a is None else torch.full((T, NL, H), float(np.log(a)))
    b = (0.1 + 0.8 * torch.rand(T, NL, H)) if beta is None else torch.full((T, NL, H), beta); init, layers = {}, {}
    inp = dict(q=torch.randn(T, NL, Hk, K).bfloat16(), k=torch.randn(T, NL, Hk, K).bfloat16(), v=(torch.randn(T, NL, H, V) * 0.5).bfloat16(), g=g, b=b.bfloat16())
    f8 = lambda x: ((x / (x.abs().amax(-1, keepdim=True) / 448)).to(torch.float8_e4m3fn).view(torch.uint8), x.abs().amax(-1) / 448)
    for j in range(NL):
        bt = torch.tensor(BITS[j]); psi = cod.psi([(j, h) for h in range(H)], DEV); O = cod.q((torch.randn(H, K, V) * 0.3).to(DEV), bt.to(DEV), w[j].to(DEV), torch.full((H,), 36, device=DEV), psi)[0].cpu()
        (cp, sp), (cv, sv) = f8(torch.randn(M, H, K) * 0.2), f8(torch.randn(M, H, V) * 0.5); z = 1.0 if queue else 0.0
        init[j] = dict(O0=O, qp=cp, qps=sp * z, qv=cv, qvs=sv * z, TT0=37); layers[j] = dict(bits=bt.int(), w=w[j], l2=True)
    return dict(rid='syn_R0', kind='R', t0=0, T=T, NL=NL, H=H, Hk=Hk, inputs=inp, init=init, layers=layers, snap={}, snap_heads=torch.zeros(0, 2, dtype=torch.long))


R = make_rec(); LY = RD.LAYOUTS; dbg = {}; o = RD.run_chunk(R, heads, cod, DEV, dbg=dbg); own = [W.index(BITS[j][h]) for j, h in heads]; ih = np.arange(len(heads))
r0 = RP.run_chunk(R, None, heads, RP.Codec(DEV), DEV, ['HX'])
df = {k: float(np.abs(o[k][:, 0] / r0[k][:, 0] - 1).max()) for k in ('rerr', 'rerr_late', 'ferr', 'e2c')}; check(max(df.values()) == 0 if DEV.type == 'cpu' else max(df.values()) < 1e-6, f'D1 HX == replay187 HX, max rel diff {df}')
n = len(W); bits = torch.tensor(W, device=DEV); w1 = R['layers'][0]['w'][:1].to(DEV).expand(n, K); psi1 = cod.psi([(0, 0)], DEV).expand(n, K, V); t1 = torch.full((n,), 37, device=DEV)
x = (torch.randn(n, K, V, device=DEV) * 0.3); dec, z, rf, c = cod.q(x, bits, w1, t1, psi1); d_ = float((cod.on_grid(x, rf, c, bits, t1, psi1) - dec).abs().max()); check(d_ == 0, f'D1 on_grid on the full write\'s own grid == Q (max diff {d_:.1e})')
# D2
aO = dec.double() * 0.97; dl = (torch.randn(n, K, V, device=DEV) * 0.03).double(); q_ = lambda y: cod.q(y, bits, w1, t1 + 1, psi1)[0]; om = aO + dl
for nm, qa in (('a', q_(aO)), ('b', cod.on_grid(aO, *cod.q(om, bits, w1, t1 + 1, psi1)[2:], bits, t1 + 1, psi1))):
    ec, ei = RD.split_write(aO, om, dl, qa, q_(om)); e = q_(om) - om; m_ = float((ec + ei - e).abs().max() / e.abs().max()); check(m_ < 1e-14, f'D2 grid {nm}: e_con + e_inc == e, max rel {m_:.1e}; energy con/e {float(ec.pow(2).sum() / e.pow(2).sum()):.2f} inc/e {float(ei.pow(2).sum() / e.pow(2).sum()):.2f}')
s0, s1 = torch.tensor(0.49, dtype=torch.float64), torch.tensor(0.02, dtype=torch.float64); ec, ei = RD.split_write(s0, s0 + s1, s1, torch.round(s0), torch.round(s0 + s1))
check(abs(float(ec) + 0.49) < 1e-12 and abs(float(ei) - 0.98) < 1e-12, f'D2 scalar example: e_con {float(ec):+.2f}, e_inc {float(ei):+.2f}')
# D3
for g in (0, 1):
    rel = np.sqrt(o['at_res2'][:, g].sum(0) / o['at_err2'].sum(0)); al = sum(o['at_' + p][:, g] for p in ('CC', 'II', 'PP', 'CI', 'CP', 'IP')); rr = float(np.abs(al / o['at_RR'][:, g] - 1).max())
    check(rel.max() <= 1e-3 and rr < 1e-6, f'D3 reconstruction grid {"ab"[g]}: relative residual by width {["%.1e" % x for x in rel]} (gate 1e-3), read identity {rr:.1e}')
def loop(n_, j, h, w):
    """literal single-head loop, own width: parts at the engine's read, grids a and b"""
    I_ = R['init'][j]; X = RP.prep(R['inputs'], [(j, h)], Hk, H, DEV, True); dq = lambda c, s: (c.view(torch.float8_e4m3fn).float() * s[..., None]).to(DEV); bt = torch.tensor([w], device=DEV)
    O = I_['O0'][h].to(DEV); P, Q = dq(I_['qp'][:, h], I_['qps'][:, h]), dq(I_['qv'][:, h], I_['qvs'][:, h]); wr = R['layers'][j]['w'][h][None].to(DEV); ps = cod.psi([(j, h)], DEV)
    E = {k: torch.zeros(K, V, dtype=torch.float64, device=DEV) for k in ('Ca', 'Ia', 'Cb', 'Ib', 'P')}; ac = dict.fromkeys(('CCa', 'IIa', 'CCb', 'IIb', 'PP'), 0.0)
    for i in range(T):
        q, k, v, a, b = (X[s][i, 0] for s in ('q', 'k', 'v', 'a', 'b')); A = (a.double() * (torch.eye(K, dtype=torch.float64, device=DEV) - b.double() * torch.outer(k.double(), k.double())))
        R8 = RP.fp8_rows(a * (P - (b * k)[None] * (P @ k)[:, None])); aO_ = a.double() * O.double(); om = A @ O.double() + torch.outer(R8[0].double(), Q[0].double())
        omf = a * (O - (b * k)[:, None] * (k @ O)[None]) + torch.outer(R8[0], Q[0]); t = torch.tensor([37 + i], device=DEV); On, _, rf, c = cod.q(omf[None], bt, wr, t, ps); On = On[0].double()
        for k_ in E: E[k_] = A @ E[k_]
        E['P'] = E['P'] + (R8.double() - P.double() @ A.T).T @ Q.double()
        for s, e_ in (('CCa', 'Ca'), ('IIa', 'Ia'), ('CCb', 'Cb'), ('IIb', 'Ib'), ('PP', 'P')): ac[s] += float((q.double() @ E[e_]).pow(2).sum())
        for s, qa in (('a', cod.q(aO_.float()[None], bt, wr, t, ps)[0][0].double()), ('b', cod.on_grid(aO_.float()[None], rf, c, bt, t, ps)[0].double())): E['C' + s] += qa - aO_; E['I' + s] += On - om - (qa - aO_)
        p8, v8 = RP.fp8_rows((b * k)[None])[0], RP.fp8_rows(v[None])[0]; E['P'] += torch.outer(p8.double(), v8.double()) - torch.outer((b.double() * k.double()), v.double())
        O = On.float(); P = torch.cat([R8[1:], p8[None]]); Q = torch.cat([Q[1:], v8[None]])
    return ac
dv = []
for n_, (j, h) in enumerate(heads):
    ac = loop(n_, j, h, BITS[j][h]); wi = own[n_]
    for s, g in (('a', 0), ('b', 1)): dv += [abs(o['at_CC'][n_, g, wi] / ac['CC' + s] - 1), abs(o['at_II'][n_, g, wi] / ac['II' + s] - 1), abs(o['at_PP'][n_, g, wi] / ac['PP'] - 1)]
check(np.mean(np.array(dv) < 1e-3) >= 0.9 and max(dv) < 2e-2, f'D3 independent loop: median rel {np.median(dv):.1e}, max {max(dv):.1e} over {len(dv)} (fp32 order can flip a level, replay187 T2)')
print('   own-width shares of RR (synthetic): ', {f'{BITS[j][h]}b': [round(float(o['at_' + p][n_, 0, own[n_]] / o['at_RR'][n_, 0, own[n_]]), 3) for p in ('CC', 'II', 'PP', 'CI')] for n_, (j, h) in enumerate(heads[:4])})
# D4
class IdC(RD.CodecD):
    def fitn(s, x, bits, w): return x.clone(), torch.ones_like(x), torch.ones(x.shape[0], 1, V, dtype=x.dtype, device=x.device), x.clone()
    def q(s, x, bits, w, t, psi): return s.fitn(x, bits, w)[3], x.clone(), torch.ones_like(x), torch.ones(x.shape[0], 1, V, dtype=x.dtype, device=x.device)
    def on_grid(s, x, *a): return x.clone()
keep = RD.levels, RD.lattice, RP.fp8_rows
RD.levels = lambda b: (torch.full((b.numel(), 1, 1), 1e6, device=b.device), torch.ones(b.numel(), 1, 1, device=b.device)); RD.lattice = lambda y, qm, u, rule, U=None: y - (0 if rule != 'quad' else 0); lv = RD.Lazy.lev; RD.Lazy.lev = lambda s: s.z
oq = RD.run_chunk(R, heads, IdC(DEV), DEV, cdt=torch.float64); RP.fp8_rows = lambda x, s16=False: x.clone(); oi = RD.run_chunk(R, heads, IdC(DEV), DEV, cdt=torch.float64)
RD.levels, RD.lattice, RP.fp8_rows = keep; RD.Lazy.lev = lv
mx = float(max(oi['ferr'].max(), oi['rread'].max())); check(mx < 1e-18, f'D4 identity codec + identity fp8: max summed squared error over all layouts {mx:.1e}')
mc = float(max(oq['at_CC'].max(), oq['at_II'].max())); rp = float(np.abs(oq['at_PP'] / oq['at_RR'] - 1).max()); check(mc < 1e-18 and rp < 1e-9, f'D4 identity codec, real fp8 queue: C, I = {mc:.1e}; P == the whole read error (rel {rp:.1e})')
# D5 storage
ok = True
for L, z_ in dbg['LZ'].items():
    for r in range(z_.z.shape[0]):
        w = int(z_.bits[r]); zz = z_.z[r]; leg = {-3., -1., 1., 3.} if w == 2 else set(map(float, range(-(2 ** (w - 1) - 1), 2 ** (w - 1)))); ok &= set(zz.unique().tolist()) <= leg
        g_ = 32 if w == 2 else 128; f_ = z_.rf[r].view(K, -1, g_); ok &= bool((f_ == f_[..., :1]).all()) and torch.equal(z_.rf[r].half().float(), z_.rf[r]) and torch.equal(z_.c[r].half().float(), z_.c[r])
        if L != 'HOLDQ': # integer codes -> bytes -> decode from the stored fields alone
            cd = ((zz + (3 if w == 2 else 2 ** (w - 1) - 1)) / (2 if w == 2 else 1)).to(torch.uint8); ok &= int(cd.max()) < 2 ** w; zz2 = cd.float() * (2 if w == 2 else 1) - (3 if w == 2 else 2 ** (w - 1) - 1)
            ok &= torch.equal((z_.g[r] * f_[..., 0].half().float().repeat_interleave(g_, -1) * z_.c[r].half().float()) * zz2, dbg['O'][L][r])
check(ok, 'D5 every lazy layout ends with legal w-bit codes, fp16 factors constant per block; LAZY / LAZYN decode bitwise from codes + factors + g')
S_ = {k: [round(float(x), 2) for x in o[k][:, LY.index('LAZY')].mean(0) * 1000 / T] for k in ('n_decay', 'n_fullsat', 'n_blk', 'n_satw', 're_el')}; print('   LAZY per 1,000 writes by width (synthetic):', S_)
# D5 unbiased (z^2 with the known Bernoulli variance f (1 - f), elements with NS f (1 - f) > 1): one write of the same increment over many seeds
NS = 400; x0 = (torch.randn(n, K, V, device=DEV) * 0.3); L0 = RD.Lazy('LAZY', cod, x0, bits, w1, psi1, 0, torch.float32); z0, f0, c0 = L0.z.clone(), L0.rf.clone(), L0.c.clone(); h0 = L0.u * f0 * c0; key = cod.D.keys(0, torch.tensor([0]), K, V, DEV)
dl = torch.randn(n, K, V, device=DEV) * 0.15 * h0; one = torch.full((n,), 0.99, device=DEV); acc = torch.zeros(n, K, V, dtype=torch.float64, device=DEV); acc2 = acc.clone(); D = cod.D
for s in range(NS):
    L0.z, L0.rf, L0.c, L0.g = z0.clone(), f0.clone(), c0.clone(), torch.ones(n, device=DEV); U = (D.H(key ^ int(D.H(torch.tensor(s ^ int(D.H(torch.tensor(5 + 0x1234567))))))) >> 8).float() * 2.0 ** -24
    xt, _, cnt = L0.write(one, dl, U.expand(n, K, V), 5); h = L0.u * L0.g[:, None, None] * L0.rf * L0.c      # the grid after block growth (same for every seed)
    e = ((L0.dec() - xt) / h).double(); acc += e; acc2 += e * e
mean = acc / NS; f_ = xt.double() / h.double() + (L0.qm / L0.u).double(); f_ = f_ - f_.floor(); pv = f_ * (1 - f_); se = (pv.clamp_min(1e-7) / NS).sqrt(); big = pv * NS > 1; end = (z0.abs() == L0.qm) & (z0 * dl > 0)
for r, w in enumerate(W):
    zs = mean[r] / se[r]; em, ee = float(mean[r].mean()), float(mean[r][end[r]].mean()); lim = 5 * float(se[r].pow(2).sum().sqrt()) / se[r].numel(); le = 5 * float(se[r][end[r]].pow(2).sum().sqrt()) / max(int(end[r].sum()), 1)
    check(abs(em) < lim and abs(ee) < le and float(zs[big[r]].pow(2).mean()) < 1.1, f'D5 unbiased w{w}: mean error {em:+.1e} levels (5 se {lim:.1e}); outward at range ends {ee:+.1e} (5 se {le:.1e}, n {int(end[r].sum())}); mean z^2 {float(zs[big[r]].pow(2).mean()):.2f}; saturated blocks {int(cnt["n_blk"][r])}')
# D5 no change
Rz = make_rec(a=1.0, beta=0.0, queue=False); db = {}; oz = RD.run_chunk(Rz, heads, cod, DEV, ['HX', 'LAZY', 'LAZYN'], dbg=db); mz = {k: float(oz[k][:, 1:].max()) for k in ('chg', 'e2c', 'n_blk', 'n_decay', 'n_fullsat', 'sch')}; check(max(mz.values()) == 0, f'D5 {mz} beta = 0, a = 1, empty queue: LAZY / LAZYN codes unchanged, no re-encode, no error')
Rd = make_rec(a=0.95, beta=0.0, queue=False); od = RD.run_chunk(Rd, heads, cod, DEV, ['HX', 'LAZY'], attr=False); nd = od['n_decay'][:, 1]; check(np.all(nd == 1) and float(od['n_blk'][:, 1].max()) == 0, f'D5 decay only (a = 0.95, 20 writes): exactly one full re-encode by the scalar (min {nd.min()}, max {nd.max()}), no saturation')
# D6
with tempfile.TemporaryDirectory() as td:
    bt = np.array([2, 3, 4, 6, 8] * 6 + [2, 3]); hd = np.array([(0, h) for h in range(32)]); fs = []; rg = np.random.default_rng(1)
    def wr(i, cb, res=1e-8):
        e = rg.uniform(1, 2, (32, 1, 5)); at = lambda ca, cb_: np.concatenate([e * ca, e * cb_], 1); f = f'{td}/h{i}.npz'; S = {k: np.ones((32, 5, 5)) for k in RD.STATS}; S['rerr'] = np.stack([e[:, 0] * x for x in (1, 1.1, .5, 2, 1)], 1)
        A = dict(CC=at(.6, cb), II=at(.3, .9 - cb), PP=at(.2, .2), CI=at(-.1, -.1), CP=at(0, 0), IP=at(0, 0), MM=at(.8, .8), RR=at(1, 1)); A = {k + s: v for k, v in A.items() for s in ('', '_late')}
        np.savez(f, **S, **{'at_' + k: v for k, v in A.items()}, at_res2=at(res ** 2, res ** 2), at_err2=e[:, 0], heads=hd, w0=bt, widths=np.array(W), layouts=np.array(LY), T=np.array(20)); return f
    a_ = SC.score([wr(i, .6) for i in range(6)], bt); b_ = SC.score([wr(i, .2) for i in range(6)], bt); c_ = SC.score([wr(i, .6, 1e-2) for i in range(6)], bt); tt = a_['attribution']['total']['a']
    check(a_['verdict']['split'] == 'USABLE' and b_['verdict']['split'] == 'NOT_USABLE' and c_['verdict']['split'] == 'INVALID', 'D6 scorer verdicts USABLE / dominance flips NOT_USABLE / residual INVALID')
    check(abs(tt['CC']['m'] - .6) < 1e-9 and abs(tt['cancellation']['m'] - (1 - .8 / .9)) < 1e-9 and all(abs(a_['layouts'][c]['LAZY']['rerr/HX']['m'] - .5) < 1e-9 for c in SC.CLS), 'D6 scorer ratios of sums')
print('ALL PASS' if not fails else f'{len(fails)} FAILED: {fails}'); sys.exit(1 if fails else 0)
