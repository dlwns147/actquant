"""E-0126 p6 step 1: _attn_split_t microbench at long context (B rows, uniform K/V width w, random codes), sweep SPLIT / BT / NW / stages.
  python attn126.py bench [done=12000] [w=2]   (env E93_MF=512 E98_KVG=128)
Reference = baseline config (SPLIT 1024, BT 64, NW 8); prints ms/layer-call, achieved GB/s vs bytes read, max|diff| vs baseline."""
import os, sys, json, itertools
os.environ.setdefault('E93_MF', '512'); os.environ.setdefault('E98_KVG', '128')
import engine98y                       # noqa: F401
import engine98t as ET, engine98f as EF, packed98 as P
import torch, types
done_n = int(sys.argv[2]) if len(sys.argv) > 2 else 12000; w = int(sys.argv[3]) if len(sys.argv) > 3 else 2
MF, nkv, D, Tc, R_ = P.MF, 4, 256, 16384, 4
dev = 'cuda'; torch.manual_seed(0)
U = P.ArenaLayer
e = types.SimpleNamespace(probe={0: dict(kind='static', bk=w, bv=w)}, nkv=nkv, hd=D, dev=dev, capture=None)
Ly = U(e, 0, Tc)
for a in (Ly.ak, Ly.av):
    a.copy_(torch.randint(0, 256, a.shape, dtype=torch.uint8, device=dev))
# sane scales: overwrite mx / mn regions with bf16 values
def fix(role):
    for r in range(MF):
        c, mx, mn = Ly.view(r, role, w, Tc)
        mx.copy_(torch.rand(mx.shape, device=dev).to(torch.bfloat16) + 1); mn.copy_(-torch.rand(mn.shape, device=dev).to(torch.bfloat16))
fix('K'); fix('V')
q = torch.randn(MF, nkv * R_, D, device=dev)
dn = torch.full((MF,), done_n, dtype=torch.long, device=dev) - torch.randint(0, 256, (MF,), device=dev)
ln = dn - 1
meta = torch.tensor([[w, w, Tc]] * MF, dtype=torch.int32, device=dev)
per = D * w / 8
bytes_read = float(dn.sum()) * nkv * per * 2 * (1 + 2 / (128 * w / 8 * 1.0)) * 1.0   # codes + scales/zeros approx
_orig = ET._attn_split_t
class _L:
    def __init__(s, ns): s.ns = ns
    def __getitem__(s, g):
        def call(*a, **kw):
            if s.ns: kw['num_stages'] = s.ns
            return _orig[g](*a, **kw)
        return call
def run(split, bt, nw, ns=None):
    EF.SPLIT = split; ET.BT = bt; ET.NW = nw; ET._attn_split_t = _L(ns)
    nsp = (Tc + split - 1) // split
    f = lambda: ET.attend_arena_t(q, Ly, meta, dn, ln, 0.0625, nsp)
    o = f(); torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); t = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(10): f()
    t.record(); torch.cuda.synchronize(); return o, s.elapsed_time(t) / 10
ref, tb = run(1024, 64, 8)
print(f'baseline split1024 bt64 nw8: {tb:.3f} ms  ({bytes_read / tb / 1e6:.0f} GB/s of ~1500)', flush=True)
for split, bt, nw, ns in itertools.product((512, 1024, 2048), (64,), (8, 16), (1, 2, 3, 4)):
    try: o, t = run(split, bt, nw, ns)
    except Exception as ex: print(split, bt, nw, ns, 'ERR', str(ex)[:80]); continue
    print(f'split{split} bt{bt} nw{nw} ns{ns}: {t:.3f} ms  {bytes_read / t / 1e6:.0f} GB/s  maxdiff {float((o - ref).abs().max()):.2e}', flush=True)
