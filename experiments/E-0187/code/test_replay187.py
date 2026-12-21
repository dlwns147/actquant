"""CPU unit tests of replay187 (container env187, CUDA hidden; fp8 via the torch cast on CPU).
Synthetic record in rec187's format (NL 2, H 4, Hk 2, T 20, own widths mixed 2..8, random inputs with realistic a / beta, a real deployed
checkpoint O0 = codec(random state) and a random fp8 PW queue).
T1 algebra: with the codec and fp8 replaced by the identity, every layout's state equals the exact path (HX: O + PW terms carried by the queue
   algebra == the exact recursion; Q: pending == exact): max ferr / sum ||S_ex||^2 < 1e-10.
T2 independent reference: a per-head, per-width, per-step loop written from hook187's formulas (_ref_step 'D' for HX, the 'Q' branch for Qp,
   d170.fit_dither for the codec with the SCALAR dithlib170.dither_quad) gives the same rerr / e2c / nc / e2init per (head, layout, width):
   >= 99 % of entries within 1e-4 relative and all within 1e-2 (fp32 summation order can flip a codec level), commit counts exact.
T2 r12 (GPU fp32 failed 0.9885 / 1.1e-2): T2e cause: per codec event, flipped elements (decoded differs > 1e-4 x max), input divergence before
   the first flip, and a FORCED reference (the batched decoded outputs substituted at every codec event) that must agree <= 1e-4 everywhere;
   T2b fp32 flip-invariant criterion (entry within 1e-4, or flip-explained); T2a fp64 arithmetic must meet the original tolerance.
   TEST_OUT=file writes the numbers as json.
T3 commit schedule: nc(Qp) = floor(T / p), nc(HX) = T; e2init > 0 only for Q layouts; Qpx == Qp when every write commits (p = 1 has no x).
usage: test_replay187.py"""
import sys, os, types
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay187 as RP
torch.manual_seed(0); K = V = 128; NL, H, Hk, T = 2, 4, 2, 20; M = 8
BITS = [[2, 3, 4, 8], [6, 2, 3, 4]]
DEV = torch.device(os.environ.get('TEST_DEV', 'cpu'))
COD = RP.Codec(DEV)
import dithlib170 as D
BASE_FIT = COD.fit                     # the same fit function as the replay (the codec itself is the engine's); loop, dither and recurrence are independent


LOG = None; FORCE = None                # flip diagnostics: LOG[key] = (fit input fp32, decoded); FORCE[key] = decoded to return instead


def ref_qdq(x, w, wrow, t, j, h, key=None):
    dt = x.dtype; x = x.float()
    dec, z, rf, c, _ = BASE_FIT(x[None, None], torch.tensor([w], dtype=torch.int32), wrow[None], 32, None)
    if w != 2: out = dec[0, 0]
    else:
        s = rf * c; d = D.dither_quad(int(t), D.psi32(D.keys(j, torch.tensor([h]), K, V, x.device)))[0]
        out = D.enc_mode(1, x[None, None], s, d)[1][0, 0]
    if LOG is not None and key is not None: LOG[key] = (x.cpu(), out.float().cpu())
    if FORCE is not None and key in FORCE: out = FORCE[key].to(x.device)
    return out.to(dt)


def fp8r(x, s16=False): return RP.fp8_rows(x, s16)


def make_rec():
    W_ = [torch.rand(H, K) + 0.5 for _ in range(NL)]
    inputs = dict(q=torch.randn(T, NL, Hk, K).bfloat16(), k=torch.randn(T, NL, Hk, K).bfloat16(), v=(torch.randn(T, NL, H, V) * 0.5).bfloat16(),
                  g=torch.log(0.85 + 0.149 * torch.rand(T, NL, H)), b=(0.1 + 0.8 * torch.rand(T, NL, H)).bfloat16())
    init, layers = {}, {}; TT0 = 37
    for j in range(NL):
        O = torch.stack([ref_qdq((torch.randn(K, V) * 0.3).to(DEV), BITS[j][h], W_[j][h].to(DEV), TT0 - 1, j, h).cpu() for h in range(H)])
        P = torch.randn(M, H, K) * 0.2; Vq = torch.randn(M, H, V) * 0.5
        cp = (P / (P.abs().amax(-1, keepdim=True) / 448)).to(torch.float8_e4m3fn).view(torch.uint8); sp = P.abs().amax(-1) / 448
        cv = (Vq / (Vq.abs().amax(-1, keepdim=True) / 448)).to(torch.float8_e4m3fn).view(torch.uint8); sv = Vq.abs().amax(-1) / 448
        init[j] = dict(O0=O, qp=cp, qps=sp, qv=cv, qvs=sv, TT0=TT0)
        layers[j] = dict(bits=torch.tensor(BITS[j], dtype=torch.int32), w=W_[j], l2=True)
    return dict(rid='syn_R0', kind='R', t0=0, T=T, NL=NL, H=H, Hk=Hk, inputs=inputs, init=init, layers=layers, snap={}, snap_heads=torch.zeros(0, 2, dtype=torch.long))


def reference(R, heads, layouts, cdt=torch.float32):
    """literal per-head loop (hook187 formulas); cdt = state arithmetic dtype (codec input fp32, as replay187)"""
    X = RP.prep(R['inputs'], heads, Hk, H, DEV, True, cdt); out = {}
    for n, (j, h) in enumerate(heads):
        I = R['init'][j]; deq = lambda c, s: (c.view(torch.float8_e4m3fn).float() * s[..., None]).to(cdt)
        O0 = I['O0'][h].to(DEV).to(cdt); P0 = deq(I['qp'][:, h], I['qps'][:, h]).to(DEV); V0 = deq(I['qv'][:, h], I['qvs'][:, h]).to(DEV); TT0 = I['TT0']; w0 = BITS[j][h]
        eff0 = O0 + torch.einsum('mk,mv->kv', P0, V0); wrow = R['layers'][j]['w'][h].to(DEV)
        Sex = eff0.clone(); SE = []
        for i in range(T):
            q, k, v, a, b = (X[z][i, n] for z in ('q', 'k', 'v', 'a', 'b'))
            kS = k @ Sex; Sex = a * Sex + k[:, None] * ((v - a * kS) * b)[None]; SE.append(Sex.clone())
        for L in layouts:
            for wi, w in enumerate(RP.WIDTHS):
                rerr = e2c = nc = e2i = 0.0
                if L == 'HX':
                    O = O0.clone() if w == w0 else ref_qdq(O0, w, wrow, TT0 - 1, j, h, (n, L, wi, -1)); P = P0.clone(); Vq = V0.clone()
                    for i in range(T):
                        q, k, v, a, b = (X[z][i, n] for z in ('q', 'k', 'v', 'a', 'b')); bk = b * k
                        Ap = a * (P - bk[None] * (k[None] * P).sum(-1, keepdim=True)); Rv = fp8r(Ap)
                        om = a * (O - bk[:, None] * (k @ O)[None]) + Rv[0][:, None] * Vq[0][None]
                        O = ref_qdq(om, w, wrow, TT0 + i, j, h, (n, L, wi, i)); e2c += float((O - om).pow(2).sum()); nc += 1
                        P = torch.cat([Rv[1:], fp8r(bk[None])]); Vq = torch.cat([Vq[1:], fp8r(v[None])])
                        err = O + torch.einsum('mk,mv->kv', P, Vq) - SE[i]; rerr += float((q @ err).pow(2).sum())
                else:
                    p = int(L[1]); x_ = L.endswith('x'); S = ref_qdq(eff0, w, wrow, TT0, j, h, (n, L, wi, -1)); e2i = float((S - eff0).pow(2).sum()); cc = TT0 + 1
                    for i in range(T):
                        q, k, v, a, b = (X[z][i, n] for z in ('q', 'k', 'v', 'a', 'b'))
                        kS = k @ S; st = a * S + k[:, None] * ((v - a * kS) * b)[None]
                        if (i + 1) % p == 0:
                            S = ref_qdq(st, w, wrow, cc, j, h, (n, L, wi, i)); cc += 1; e2c += float((S - st).pow(2).sum()); nc += 1
                        else:
                            S = st if x_ else st + b * k[:, None] * (fp8r(v[None], True)[0] - v)[None]
                        rerr += float((q @ (S - SE[i])).pow(2).sum())
                out[(n, L, wi)] = dict(rerr=rerr, e2c=e2c, nc=nc, e2init=e2i)
    return out


fails = []
def check(c, m):
    print(('ok   ' if c else 'FAIL ') + m); (None if c else fails.append(m))

# T2: batched vs independent reference. r12 (GPU fp32 failed 0.9885 / 1.1e-2): find the cause before any threshold change.
def compare(o, ref, show=False):
    rel = {}
    for (n, L, wi), d in ref.items():
        for k_ in ('rerr', 'e2c', 'e2init'):
            g = float(o[k_][n, li[L], wi]); r = d[k_]; rel[(n, L, wi, k_)] = abs(g - r) / max(abs(r), 1e-12)
            if show and rel[(n, L, wi, k_)] > 1e-4: print(f'   diff {k_} head {n} {L} w{RP.WIDTHS[wi]} batched {g:.6g} ref {r:.6g} rel {rel[(n, L, wi, k_)]:.2e}')
        if int(o['nc'][n, li[L], wi]) != d['nc']: check(False, f'nc ({n},{L},{RP.WIDTHS[wi]})')
    v = np.array(list(rel.values())); return float(np.mean(v <= 1e-4)), float(v.max()), rel


def batched_events(cdt):
    """run the batched replay with the codec trace on: {(n, L, wi, i): (fit input, decoded)}"""
    tk = []; cod.trace = []; o = RP.run_chunk(R, None, heads, cod, dev, LAY, cdt=cdt, tk=tk); tr = cod.trace; cod.trace = None
    assert len(tk) == len(tr); NW = len(RP.WIDTHS); ev = {}
    for (L, i, rows), (x, dq) in zip(tk, tr):
        rr = list(rows) if rows is not None else list(range(x.shape[0]))
        for kk, r in enumerate(rr):
            n, wi = divmod(r, NW)
            for LL in ([l for l in LAY if l != 'HX'] if L == 'Q' else [L]): ev[(n, LL, wi, i)] = (x[kk], dq[kk])
    return o, ev


def flips(evb, evr):
    """per codec event: flipped elements = decoded differs by > 1e-4 x max|decoded| (a level change; fp32 noise is ~1e-7), the input divergence
    max|x_b - x_r| / max|x_r| BEFORE the codec, and the largest sub-threshold decoded difference (continuous part)"""
    out = {}
    for k_, (xr, dr) in evr.items():
        xb, db = evb[k_]; sc = float(dr.abs().max().clamp_min(1e-30)); dd = (db - dr).abs() / sc
        out[k_] = dict(nflip=int((dd > 1e-4).sum()), xin=float((xb - xr).abs().max() / xr.abs().max().clamp_min(1e-30)), cont=float(dd[dd <= 1e-4].max()) if bool((dd <= 1e-4).any()) else 0.0)
    return out


R = make_rec(); heads = [(j, h) for j in range(NL) for h in range(H)]; dev = DEV; LAY = RP.LAYOUTS
cod = COD; li = {L: n for n, L in enumerate(LAY)}
o, evb = batched_events(torch.float32)
# T3
nc = o['nc']
check(all(np.all(nc[:, li[L]] == (T if L == 'HX' else T // int(L[1]))) for L in LAY), 'commit counts: HX every write, Qp floor(T/p)')
check(np.all(o['e2init'][:, li['HX']] == 0) and np.all(o['e2init'][:, [li[L] for L in LAY if L != 'HX']] > 0), 'boundary encode charged on Q layouts only')
LOG = {}; ref = reference(R, heads, LAY); evr = LOG; LOG = None
check(set(evr) == set(evb), f'codec events align batched vs reference ({len(evb)} vs {len(evr)})')
fr32, mx32, rel32 = compare(o, ref, show=True)
print(f'   fp32 entrywise: {fr32:.4f} of {len(rel32)} within 1e-4, max rel {mx32:.2e}')
FL = flips(evb, evr)
nfe = sum(1 for d in FL.values() if d['nflip']); print(f'   fp32 codec events {len(FL)}, with a level flip {nfe}, flipped elements {sum(d["nflip"] for d in FL.values())}; '
      f'max input divergence at the FIRST flip of each (head, layout, width): see per entry; max continuous decoded diff over all events {max(d["cont"] for d in FL.values()):.1e}')
bad = {(n, L, wi) for (n, L, wi, k_), r in rel32.items() if r > 1e-4}
for (n, L, wi) in sorted(bad):
    evs = sorted((k_[3], d) for k_, d in FL.items() if k_[:3] == (n, L, wi) and d['nflip'])
    first = evs[0] if evs else None
    print(f'   entry head {n} {L} w{RP.WIDTHS[wi]}: flip events {len(evs)}, flipped elements {sum(d["nflip"] for _, d in evs)}'
          + (f', first flip at step {first[0]} with input divergence {first[1]["xin"]:.1e} (fp32 summation order scale ~1e-7)' if first else ', NO flip'))
# T2e explanation: force the reference to the batched decoded outputs at every codec event -> what remains is non-codec arithmetic only
FORCE = {k_: v_[1] for k_, v_ in evb.items()}; reff = reference(R, heads, LAY); FORCE = None
frf, mxf, _ = compare(o, reff)
unexpl = [e for e in bad if not any(d['nflip'] for k_, d in FL.items() if k_[:3] == e)]
pre = max([d['xin'] for k_, d in FL.items() if d['nflip'] and not any(FL[k2]['nflip'] for k2 in FL if k2[:3] == k_[:3] and k2[3] < k_[3])] or [0.0])
check(mxf <= 1e-4 and not unexpl and pre <= 1e-5,
      f'T2e deviation fully explained by codec level flips: with the batched codec outputs forced into the reference every entry agrees (max rel {mxf:.1e} <= 1e-4); '
      f'every entry > 1e-4 has >= 1 flip ({len(bad)} entries, unexplained {len(unexpl)}); input divergence at first flips <= {pre:.1e} (<= 1e-5: summation order, not a formula error)')
# T2b (fp32, flip-invariant; used only if fp64 costs >= 2x, step3.md r12): entries within 1e-4, OR (>= 1 flip event and within 1e-4 once forced)
_, _, relf = compare(o, reff)
okb = [r <= 1e-4 or ((k_[:3] not in unexpl) and relf[k_] <= 1e-4) for k_, r in rel32.items()]
check(all(okb), f'T2b fp32 flip-invariant criterion: {sum(okb)} of {len(okb)} entries agree or are flip-explained')
# T2a (fp64 state / pre-encode arithmetic, codec input fp32): the ORIGINAL frozen tolerance must hold
o64, evb64 = batched_events(torch.float64); LOG = {}; ref64 = reference(R, heads, LAY, torch.float64); evr64 = LOG; LOG = None
fr64, mx64, _ = compare(o64, ref64, show=True); FL64 = flips(evb64, evr64)
check(fr64 >= 0.99 and mx64 <= 1e-2, f'T2a fp64: {fr64:.4f} of {len(rel32)} entries within 1e-4 (>= 0.99), max rel {mx64:.1e} (<= 1e-2); '
      f'codec events with a flip {sum(1 for d in FL64.values() if d["nflip"])} of {len(FL64)} (fp32: {nfe})')
import json as _j
_j.dump(dict(dev=str(DEV), codec=cod.kind, fp32=dict(within=fr32, maxrel=mx32, flip_events=nfe, events=len(FL), bad_entries=len(bad), forced_maxrel=mxf, first_flip_input_div=pre),
             fp64=dict(within=fr64, maxrel=mx64, flip_events=sum(1 for d in FL64.values() if d['nflip']))), open(os.environ.get('TEST_OUT', '/dev/null'), 'w'), indent=1)
# own-width sanity: HX own width error > 0 and Q9 < Q1 on average for wide heads
own = [RP.WIDTHS.index(BITS[j][h]) for j, h in heads]
print('own-width rerr HX / Q9 / Q1:', [(BITS[j][h], round(float(o['rerr'][n, li['HX'], own[n]]), 4), round(float(o['rerr'][n, li['Q9'], own[n]]), 4),
                                         round(float(o['rerr'][n, li['Q1'], own[n]]), 4)) for n, (j, h) in enumerate(heads)])
# T1 identity codec + identity fp8
RP_fp8 = RP.fp8_rows; RP.fp8_rows = lambda x, s16=False: x.clone()
class IdC(RP.Codec):
    def qdq(s, x, bits, w, t, psi): return x.clone(), torch.zeros(x.shape[0], device=x.device)
oi = RP.run_chunk(R, None, heads, IdC(DEV), dev, LAY); RP.fp8_rows = RP_fp8
X = RP.prep(R['inputs'], heads, Hk, H, dev, True)
sx = 0.0
I0 = torch.stack([R['init'][j]['O0'][h] for j, h in heads])
deq = lambda c, s: c.view(torch.float8_e4m3fn).float() * s[..., None]
S = (I0 + torch.einsum('nmk,nmv->nkv', torch.stack([deq(R['init'][j]['qp'][:, h], R['init'][j]['qps'][:, h]) for j, h in heads]),
                      torch.stack([deq(R['init'][j]['qv'][:, h], R['init'][j]['qvs'][:, h]) for j, h in heads]))).to(DEV)
for i in range(T):
    S, _ = RP.gdn(S, X['k'][i], X['v'][i], X['a'][i], X['b'][i]); sx += float(S.pow(2).sum())
rel = float(oi['ferr'].max()) / sx * len(heads)
check(rel < 1e-10, f'identity codec + fp8: every layout == exact recursion (max ferr / mean ||S||^2 = {rel:.2e})')
print('ALL PASS' if not fails else f'{len(fails)} FAILED'); sys.exit(1 if fails else 0)
