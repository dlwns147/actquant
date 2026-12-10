"""E-0093 step 15 unit test of engine93pg._attn_pg (arena strides + phase gate) against engine93sp3._attn_sk3 on random data.
Runs on CPU under TRITON_INTERPRET=1 (no GPU needed) or on a GPU. Rows: 0 = phase 0 (KV4 views at T4), 1 = phase 1 (KV2 views at
T2), 2 = pad row (NROW = 2: reads arena row 1, output not compared). Reference: the sp3 kernel on contiguous buffers holding the
same codes / scales (KV4 buffers at T4 for row 0, KV2 buffers at T2 for row 1). Expected: PM / PL / PA of rows 0 and 1 bitwise equal.
  TRITON_INTERPRET=1 python unit93pg.py [out.json]"""
import json, os, sys
import torch
if os.environ.get('TRITON_INTERPRET') == '1':          # interpreter quirk: 1-element arrays as range() bounds (numpy 2 refuses int())
    import numpy as np, triton.runtime.interpreter as TI
    _orig = TI._patch_lang_tensor
    def _p(tensor, scope):
        _orig(tensor, scope); scope.set_attr(tensor, '__index__', lambda self: int(np.asarray(self.handle.data).reshape(-1)[0]))
    TI._patch_lang_tensor = _p
import engine93sp3 as SP3, engine93pg as PG
from engine93x import R, SINK, CH
from engine93s import BN, NW, NS
dev = 'cuda' if torch.cuda.is_available() and os.environ.get('TRITON_INTERPRET') != '1' else 'cpu'
g = torch.Generator().manual_seed(15); A = 3; NKV = 8; D = 128; T4, T2 = 512, 1024; kg = vg = 128; lens = [450, 900, 0]
bf = torch.bfloat16


def bufs(T, b):
    """sp3-layout contiguous buffers for A rows with random codes (full 32-bit words) and sane scales."""
    Kq = torch.randint(-2 ** 31, 2 ** 31 - 1, (A, NKV, D, T // 128 * SP3.wpk(b)), generator=g, dtype=torch.int32)
    Ks = (torch.rand(A, NKV, D, T // kg, generator=g) * 0.05 + 0.01).to(bf); Km = (torch.randn(A, NKV, D, T // kg, generator=g) * 0.1).to(bf)
    Vq = torch.randint(-2 ** 31, 2 ** 31 - 1, (A, NKV, T, SP3.wpv(D, b)), generator=g, dtype=torch.int32)
    Vs = (torch.rand(A, NKV, T, D // vg, generator=g) * 0.05 + 0.01).to(bf); Vm = (torch.randn(A, NKV, T, D // vg, generator=g) * 0.1).to(bf)
    return dict(Kq=Kq, Ks=Ks, Km=Km, Vq=Vq, Vs=Vs, Vm=Vm)


B4, B2 = bufs(T4, 4), bufs(T2, 2)
raw = dict(Ksk=torch.randn(A, NKV, R, D, generator=g).to(bf), Krg=torch.randn(A, NKV, R, D, generator=g).to(bf),
           Vsk=torch.randn(A, NKV, 16, D, generator=g).to(bf), Vrg=torch.randn(A, NKV, 2 * R, D, generator=g).to(bf))
q = torch.randn(A, 32, D, generator=g).to(bf); qr = torch.randn(A, 32, D, generator=g); ln = torch.tensor(lens, dtype=torch.int32)
NCH = -(-T2 // CH); fk = -(-SINK // kg) * kg
mv = lambda d: {k: v.to(dev) for k, v in d.items()}
B4, B2, raw = mv(B4), mv(B2), mv(raw); q, qr, ln = q.to(dev), qr.to(dev), ln.to(dev)


def ws():
    return dict(PM=torch.full((A * NKV, NCH, 4), 7., device=dev), PL=torch.full((A * NKV, NCH, 4), 7., device=dev),
                PA=torch.full((A * NKV, NCH, 4, 2, D), 7., device=dev))


def ref(Bf, T, b):
    w = ws()
    SP3._attn_sk3[(A * NKV, NCH)](q, qr, ln, Bf['Kq'], Bf['Ks'], Bf['Km'], Bf['Vq'], Bf['Vs'], Bf['Vm'], raw['Ksk'], raw['Krg'], raw['Vsk'], raw['Vrg'],
                                  w['PM'], w['PL'], w['PA'], NKV, T, NCH, fk, D ** -0.5, KB=b, KG=kg, VB=b, VG=vg, WPK=SP3.wpk(b), WPV=SP3.wpv(D, b),
                                  DK=D, DV=D, NGV=D // vg, N2V=D // 16, N1V=D // 32, CH=CH, BN=BN, G=4, D=D, RK=R, RV=2 * R, SV=SINK, RES=R, num_warps=NW, num_stages=NS)
    return w


# arena: NROW = 2 rows; row 0 holds the KV4 data of reference row 0, row 1 the KV2 data of reference row 1
o4, sh4, n4 = PG.layout(T4, 4, 4, kg, vg, D, D); o2, sh2, n2 = PG.layout(T2, 2, 2, kg, vg, D, D); Wr = max(n4, n2)
Ar = torch.zeros(2, Wr, dtype=torch.int32, device=dev); Ab = Ar.view(bf); V4, V2 = {}, {}
for Vd, off, sh in ((V4, o4, sh4), (V2, o2, sh2)):
    for k in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm'):
        a, b_, c_ = sh[k]
        Vd[k] = torch.as_strided(Ar, (2, a, b_, c_), (Wr, b_ * c_, c_, 1), off[k]) if k[1] == 'q' else torch.as_strided(Ab, (2, a, b_, c_), (2 * Wr, b_ * c_, c_, 1), 2 * off[k])
for k in V4: V4[k][0] = B4[k][0]
for k in V2: V2[k][1] = B2[k][1]
alias_ok = all(torch.equal(V4[k][0], B4[k][0]) for k in V4) and all(torch.equal(V2[k][1], B2[k][1]) for k in V2)
ph = torch.tensor([0, 1, 0], dtype=torch.int32, device=dev)
w = ws()
for phase, Vd, T, b in ((0, V4, T4, 4), (1, V2, T2, 2)):
    PG._attn_pg[(A * NKV, NCH)](q, qr, ln, ph, phase, 0, 2, Vd['Kq'], Vd['Ks'], Vd['Km'], Vd['Vq'], Vd['Vs'], Vd['Vm'],
                                Vd['Kq'].stride(0), Vd['Ks'].stride(0), Vd['Vq'].stride(0), Vd['Vs'].stride(0),
                                raw['Ksk'], raw['Krg'], raw['Vsk'], raw['Vrg'], w['PM'], w['PL'], w['PA'], NKV, T, NCH, fk, D ** -0.5,
                                KB=b, KG=kg, VB=b, VG=vg, WPK=SP3.wpk(b), WPV=SP3.wpv(D, b), DK=D, DV=D, NGV=D // vg, N2V=D // 16, N1V=D // 32,
                                CH=CH, BN=BN, G=4, D=D, RK=R, RV=2 * R, SV=SINK, RES=R, num_warps=NW, num_stages=NS)
r4, r2 = ref(B4, T4, 4), ref(B2, T2, 2)
res = dict(device=dev, alias_roundtrip=alias_ok, Wrow=Wr, words4=n4, words2=n2)
for row, rf in ((0, r4), (1, r2)):
    sl = slice(row * NKV, (row + 1) * NKV); nc = -(-(lens[row] + 1) // CH)          # chunks the row uses
    for k in ('PM', 'PL', 'PA'):
        x, y = w[k][sl, :nc], rf[k][sl, :nc]
        res[f'row{row}_{k}_bitwise'] = bool(torch.equal(x, y)); res[f'row{row}_{k}_maxabs'] = float((x - y).abs().max())
    res[f'row{row}_finite'] = bool(torch.isfinite(w['PA'][sl, :nc]).all())
# phase gate: the other phase's launch must not write the row (rows 0 / 1 chunks beyond their length keep the fill value 7)
res['gate_untouched_chunks_row0'] = bool((w['PM'][0:NKV, -(-(lens[0] + 1) // CH):] == 7).all())
res['pass'] = alias_ok and all(v for k, v in res.items() if k.endswith('_bitwise') or k.endswith('_finite'))
print(json.dumps(res, indent=1))
if len(sys.argv) > 1: json.dump(res, open(sys.argv[1], 'w'), indent=1)
