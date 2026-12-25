"""Cards without fp8 e4m3 hardware (RTX A6000): copies of the state kernels with the same fp8 done in integer arithmetic, made in /tmp/a6 (sources of actquant are not touched), imported before anything else asks for them.
Exact: every one of the 256 codes and the round-to-even encoding are checked against torch at each start (test())."""
import os, re, sys, importlib, importlib.util, torch
HEAD = '''

@triton.jit
def _sd8(c):
    x = c.to(tl.int32) & 255; e = (x >> 3) & 15; m = x & 7
    n = (((e + 120) << 23) | (m << 20)).to(tl.float32, bitcast=True); v = tl.where(e == 0, m.to(tl.float32) * 0.001953125, n)
    return tl.where((x >> 7) != 0, -v, v)


@triton.jit
def _se8(y):
    b = y.to(tl.float32).to(tl.int32, bitcast=True); a = b & 0x7FFFFFFF; s = (b >> 24) & 128
    r = (a + 0x7FFFF + ((a >> 20) & 1)) >> 20; q = tl.abs(y).to(tl.float32) * 512.0; f = tl.floor(q); d = q - f; i = f.to(tl.int32); u = i + tl.where((d > 0.5) | ((d == 0.5) & ((i & 1) == 1)), 1, 0)
    return (tl.where(a >= 0x3C800000, r - 960, u) | s).to(tl.uint8)

'''


def back(s, j):
    """start of the postfix expression that ends at j"""
    i = j
    while i > 0:
        c = s[i - 1]
        if c in ')]':
            d = 0
            while True:
                i -= 1; d += s[i] in ')]'; d -= s[i] in '(['
                if d == 0: break
        elif c.isalnum() or c in '_.': i -= 1
        else: break
    return i


def patch(s):
    p1, p2 = '.to(tl.float8e4nv, bitcast=True).to(tl.float32)', '.to(tl.float8e4nv)'; n = 0
    for p, f in ((p1, '_sd8'), (p2, '_se8')):
        while p in s: j = s.index(p); i = back(s, j); s = s[:i] + f'{f}({s[i:j]})' + s[j + len(p):]; n += 1
    s = s.replace('.to(tl.float8e4nv, bitcast=True)', '')
    s, k = re.subn(r'\b(Rc|pc|vc)\.to\(tl\.float32\)', r'_sd8(\1)', s); s, m = re.subn(r'\b(Rc|pc|vc)\.to\(tl\.uint8, bitcast=True\)', r'\1', s)
    i = s.index('@triton.jit'); return s[:i].rstrip() + HEAD + '\n' + s[i:], (n, k, m)


def install():
    os.makedirs('/tmp/a6', exist_ok=True); sys.path.insert(0, '/tmp/a6')
    for n in ('gdn98k', 'gdn98x', 'gdn126s'):
        sp = importlib.util.spec_from_file_location(n, next(f'{d}/{n}.py' for d in sys.path[1:] if os.path.exists(f'{d}/{n}.py'))); t, c = patch(open(sp.origin).read()); left = [l.strip()[:160] for l in t.splitlines() if 'e4nv' in l and '"""' not in l and not l.strip().startswith('#')]
        open(f'/tmp/a6/{n}.py', 'w').write(t); print('[a6]', sp.origin, 'replaced decode+encode, code reads, stores', c, 'left', left, flush=True)
    for n in ('gdn98k', 'gdn98x', 'gdn126s'): importlib.import_module(n); assert sys.modules[n].__file__.startswith('/tmp/a6')
    test()


def test():
    open('/tmp/a6/a6t.py', 'w').write('import triton, triton.language as tl\n' + HEAD + '''
@triton.jit
def kt(C, O, Y, E, N: tl.constexpr):
    i = tl.program_id(0) * N + tl.arange(0, N); tl.store(O + i, _sd8(tl.load(C + i % 256))); tl.store(E + i, _se8(tl.load(Y + i)))
'''); import a6t
    n = 1 << 20; c = torch.arange(256, dtype=torch.uint8, device='cuda'); g = torch.Generator('cuda').manual_seed(0); y = torch.randn(n, device='cuda', generator=g) * torch.exp2(torch.rand(n, device='cuda', generator=g) * 24 - 14); y = y.clamp(-448, 448)
    v = c.view(torch.float8_e4m3fn).float(); fin = v[torch.isfinite(v)].sort().values; mid = (fin[1:] + fin[:-1]) / 2; y[:len(mid)] = mid; y[300:300 + len(fin)] = fin      # exact ties and exact values
    o = torch.empty(n, device='cuda'); e = torch.empty(n, dtype=torch.uint8, device='cuda'); a6t.kt[(n // 1024,)](c, o, y, e, N=1024); ok = torch.isfinite(v); w = y.to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(o[:256][ok], v[ok]) and torch.equal(e, w), ('fp8', int((o[:256][ok] != v[ok]).sum()), int((e != w).sum()), y[e != w][:5].tolist()); print('[a6] fp8 in software equals torch on all codes and', n, 'encodings', flush=True)
