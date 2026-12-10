"""Known-answer checks (CPU): (1) Sess90's per-layer K / V rule equals e61.Sess61 (the E-0084 / E-0087 rule) bit for bit, uniform and
split K4/V2; the prog switch re-quantizes stored groups to 2 bits; (2) payload formula vs hand values; (3) paired difference / sign test."""
import ast, json, os, sys, types
import torch
sys.path.insert(0, os.path.dirname(__file__))
import e61
from e61 import Sess61, KV_G, KV_R, fq_asym, fq_masked
src = open(os.path.join(os.path.dirname(__file__), 'hybrid90.py')).read()
ns = dict(torch=torch, Sess61=Sess61, KV_G=KV_G, KV_R=KV_R, fq_asym=fq_asym, fq_masked=fq_masked)
for n in ast.parse(src).body:
    if isinstance(n, ast.ClassDef): exec(compile(ast.Module([n], []), 'hybrid90.py', 'exec'), ns)
Sess90, Proc90 = ns['Sess90'], ns['Proc90']
ATT = [3, 7]
def bare(cls, **kw):
    s = object.__new__(cls); s.att = ATT; s.kv_done = {}; s.stats = {'kv_quant_tokens': 0}; s.__dict__.update(kw); return s
def cache(seed, T=200):
    g = torch.Generator().manual_seed(seed); L = {i: types.SimpleNamespace(keys=torch.randn(2, 4, T, 256, generator=g).bfloat16(), values=torch.randn(2, 4, T, 256, generator=g).bfloat16()) for i in ATT}
    return types.SimpleNamespace(layers=L)
valid = torch.ones(2, 200, dtype=torch.bool); valid[0, :5] = False
for kb, vb in ((3, 3), (4, 2), (2, 4)):
    a, b, c = cache(0), cache(0), cache(0)
    bare(Sess90, kb={i: kb for i in ATT}, vb={i: vb for i in ATT}).quant_kv(a, valid)
    bare(Sess61, kv_bits=kb).quant_kv(b, valid); bare(Sess61, kv_bits=vb).quant_kv(c, valid)
    ok = all(torch.equal(a.layers[i].keys, b.layers[i].keys) and torch.equal(a.layers[i].values, c.layers[i].values) for i in ATT)
    d = float((a.layers[3].keys.float() - cache(0).layers[3].keys.float()).abs().mean())
    print(f'Sess90 K{kb}/V{vb} == Sess61 K{kb} / V{vb}: {ok} (mean |K err| {d:.4f}); quantized tokens {(200 - KV_R) // KV_G * KV_G}'); assert ok
# prog: switch after call s re-quantizes the stored groups to 2 bits = Sess61 KV2 applied to the KV4-quantized cache
a, b = cache(1), cache(1); s = bare(Sess90, kb={i: 4 for i in ATT}, vb={i: 4 for i in ATT}); s.after_forward = lambda c, v: s.quant_kv(c, v)
P = Proc90(s, a, valid[:, :200]); P.prog = dict(s=0, lo=2); P(None, None)
s2 = bare(Sess61, kv_bits=4); s2.quant_kv(b, valid); s3 = bare(Sess61, kv_bits=2); s3.quant_kv(b, valid)
ok = all(torch.equal(a.layers[i].keys, b.layers[i].keys) and torch.equal(a.layers[i].values, b.layers[i].values) for i in ATT) and P.switched == dict(call=0, T=200)
print('prog switch at call 0 == KV4 then KV2 re-quantization of stored values:', ok, P.switched); assert ok
# payload: E-0084 formula; 4 kv heads x 256 dims; at S = 1056 = 32 + 1024: KV b = 8 layers x 2 x 1024 x (1024 (b/8 + 1/8) + 32 x 2)
os.environ.setdefault('M4B', '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
import finalize90 as F
g = F.geom(); print('geometry', g)
for b in (4, 3, 2):
    u = {i: b for i in g['att']}; got = F.payload(dict(k=u, v=u), 32, g, L=1024); want = 8 * 2 * 1024 * (1024 * (b / 8 + 1 / 8) + 32 * 2)
    print(f'KV{b} payload at S=1056: {got:.0f} B, hand {want:.0f} B'); assert abs(got - want) < 1e-6
got = F.payload(dict(kv='bf16'), 32, g, L=1024); print('bf16', got, 8 * 2 * 1024 * 1056 * 2); assert got == 8 * 2 * 1024 * 1056 * 2
u4 = {i: 4 for i in g['att']}; u2 = {i: 2 for i in g['att']}
pr = F.payload(dict(prog=dict(s=512, lo=2)), 32, g, L=1024); want = max(F.payload(dict(k=u4, v=u4), 32, g, L=512), F.payload(dict(k=u2, v=u2), 32, g, L=1024)); print('prog s=512', pr, want); assert pr == want
# known-answer contrast: arm A [1,1,0,1,1], arm B [0,1,0,0,1] -> A - B = +2/5 = +.40, A-only 2, B-only 0, sign p = .5
d = F.paired(dict(enumerate([1, 1, 0, 1, 1])), dict(enumerate([0, 1, 0, 0, 1]))); print('contrast', d); assert abs(d['diff'] - .4) < 1e-12 and (d['a_only'], d['b_only']) == (2, 0) and abs(d['sign_p'] - .5) < 1e-12
print('ALL OK')
