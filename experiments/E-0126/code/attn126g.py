"""E-0126 p7 step 2 microbench: python attn126g.py [done=12000] [w=2] (env E93_MF=512 E98_KVG=128); same data as attn126.py. Baseline = tf32 _attn_split_t (split 1024, BT 64, nw 8)."""
import os, sys, itertools
os.environ.setdefault('E93_MF', '512'); os.environ.setdefault('E98_KVG', '128')
sys.argv = [sys.argv[0], 'bench'] + sys.argv[1:]
import engine98y                       # noqa: F401
import engine98t as ET, engine98f as EF, packed98 as P
import torch, types
import attn126f as AF, attn126q as AQ
done_n = int(sys.argv[2]) if len(sys.argv) > 2 else 12000; w = int(sys.argv[3]) if len(sys.argv) > 3 else 2
MF, nkv, D, Tc, R_ = P.MF, 4, 256, 16384, 4
dev = 'cuda'; torch.manual_seed(0)
e = types.SimpleNamespace(probe={0: dict(kind='static', bk=w, bv=w)}, nkv=nkv, hd=D, dev=dev, capture=None)
Ly = P.ArenaLayer(e, 0, Tc)
for a in (Ly.ak, Ly.av): a.copy_(torch.randint(0, 256, a.shape, dtype=torch.uint8, device=dev))
for role in ('K', 'V'):
    for r in range(MF):
        c, mx, mn = Ly.view(r, role, w, Tc)
        mx.copy_(torch.rand(mx.shape, device=dev).to(torch.bfloat16) + 1); mn.copy_(-torch.rand(mn.shape, device=dev).to(torch.bfloat16))
q = torch.randn(MF, nkv * R_, D, device=dev)
dn = torch.full((MF,), done_n, dtype=torch.long, device=dev) - torch.randint(0, 256, (MF,), device=dev)
ln = dn - 1
meta = torch.tensor([[w, w, Tc]] * MF, dtype=torch.int32, device=dev)
orig = ET._attn_split_t; bt0, nw0 = ET.BT, ET.NW


def run(kind, split, bt, nw):
    EF.SPLIT = split; ET.BT = bt; ET.NW = nw
    ET._attn_split_t = orig if kind == 'tf32' else AQ.Launch({'q': AQ.tl.float16, 'qb': AQ.tl.bfloat16}[kind]) if kind in ('q', 'qb') else AF.Launch({'f32': AF.tl.float32, 'f16': AF.tl.float16, 'bf16': AF.tl.bfloat16}[kind.rstrip('u')], kind.endswith('u'))
    nsp = (Tc + split - 1) // split
    f = lambda: ET.attend_arena_t(q, Ly, meta, dn, ln, 0.0625, nsp)
    o = f(); torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); t = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(10): f()
    t.record(); torch.cuda.synchronize(); return o, s.elapsed_time(t) / 10
ref, tb = run('tf32', 1024, 64, 8)
print(f'w{w} baseline tf32 split1024 bt64 nw8: {tb:.3f} ms', flush=True)
for kind, split, bt, nw in itertools.product(('q', 'qb'), (1024, 2048), (32, 64, 128), (4, 8)):
    try: o, t = run(kind, split, bt, nw)
    except Exception as ex: print(kind, split, bt, nw, 'ERR', str(ex)[:70], flush=True); continue
    print(f'{kind} bitwise {bool(torch.equal(o, ref))} split{split} bt{bt} nw{nw}: {t:.3f} ms  x{tb / t:.2f}  maxdiff {float((o - ref).abs().max()):.2e} rel {float((o - ref).norm() / ref.norm()):.2e}', flush=True)
