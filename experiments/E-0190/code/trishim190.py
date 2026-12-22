"""E-0190: run Triton kernel SOURCE on the CPU, one program at a time, with torch tensors in place of Triton tiles (tests only; no GPU, no compiler).
load() imports gdn98k, gdn98x, gdn126s and gdn190r afresh with stand-in `triton` modules, so `mod.step(...)` of either file runs unmodified. Same integer and fp32 operations as the
kernel; NOT the same reduction order (tl.sum = torch.sum) and fp8 casts are torch's. uint32 values are kept in int64, wrapped after every operation."""
import sys, types, importlib.util
import torch

M32 = 0xFFFFFFFF
DT = dict(uint8=torch.uint8, int32=torch.int32, int64=torch.int64, float16=torch.float16, bfloat16=torch.bfloat16, float32=torch.float32, float8e4nv=torch.float8_e4m3fn, uint32='u32'); NM = {v: k for k, v in DT.items()}; NM[torch.bool] = 'bool'
FL = ('float16', 'bfloat16', 'float32')


class T:
    __slots__ = ('t', 'd')
    def __init__(s, t, d=None): s.d = d or NM[t.dtype]; s.t = t & M32 if s.d == 'uint32' else t
    def __index__(s): return int(s.t)
    def __bool__(s): return bool(s.t)
    def __getitem__(s, i): return T(s.t[i], s.d)
    def to(s, d, bitcast=False):
        n = NM[d]
        if n == s.d: return s
        if bitcast:
            if s.d == 'uint32' and n == 'int32': return T(torch.where(s.t >= 2 ** 31, s.t - 2 ** 32, s.t).int())
            return T(s.t.view(DT[n]))
        if n == 'uint32': assert s.d in ('int32', 'int64', 'uint8'); return T(s.t.long(), 'uint32')
        return T(s.t.to(DT[n]))
    def _bin(s, o, f, cmp=False, rev=False):
        a, b, d = s.t, o, s.d
        if isinstance(o, T):
            b = o.t
            if s.d != o.d:
                fl = [x for x in (s.d, o.d) if x in FL]; assert 'bool' not in (s.d, o.d)
                d = 'float32' if fl else 'int64' if 'int64' in (s.d, o.d) else 'uint32' if 'uint32' in (s.d, o.d) else 'int32'
                assert len(fl) < 2 or set(fl) == {'float32'}, ('implicit float mix', s.d, o.d)
                c = torch.int64 if d == 'uint32' else DT[d]; a, b = a.to(c), b.to(c)
        elif isinstance(o, float) and s.d not in FL: a, d = a.float(), 'float32'
        r = f(b, a) if rev else f(a, b)
        return T(r) if cmp else T(r, d if d != 'bool' else None)


def _ops():
    import operator as O
    for n, f in dict(add=O.add, sub=O.sub, mul=O.mul, truediv=O.truediv, lshift=O.lshift, rshift=O.rshift, xor=O.xor).items():
        setattr(T, f'__{n}__', lambda s, o, f=f: s._bin(o, f)); setattr(T, f'__r{n}__', lambda s, o, f=f: s._bin(o, f, rev=True))
    setattr(T, '__and__', lambda s, o: s._bin(o, O.and_)); setattr(T, '__or__', lambda s, o: s._bin(o, O.or_))
    setattr(T, '__floordiv__', lambda s, o: s._bin(o, lambda a, b: torch.div(a, b, rounding_mode='trunc'))); setattr(T, '__mod__', lambda s, o: s._bin(o, O.mod)); setattr(T, '__neg__', lambda s: T(-s.t, s.d))
    for n in ('lt', 'le', 'gt', 'ge', 'eq', 'ne'): setattr(T, f'__{n}__', lambda s, o, f=getattr(O, n): s._bin(o, f, cmp=True))


_ops()


class Ptr:
    def __init__(s, buf, off=0): s.b, s.o = buf, off
    def __add__(s, o): return Ptr(s.b, s.o + o)
    def idx(s): o = s.o; return (o.t if isinstance(o, T) else torch.tensor(o)).long()


def _u(x): return x.t if isinstance(x, T) else x
def load(p, mask=None, other=None):
    i = p.idx()
    if mask is None: assert int(i.min()) >= 0 and int(i.max()) < p.b.numel(), 'load out of bounds'; return T(p.b[i])
    m = _u(mask); i, m = torch.broadcast_tensors(i, m); return T(torch.where(m, p.b[torch.where(m, i, torch.zeros_like(i))], torch.tensor(other, dtype=p.b.dtype)))
def store(p, v, mask=None):
    assert NM[p.b.dtype] == v.d, ('store type', p.b.dtype, v.d); i = p.idx(); m = torch.ones((), dtype=torch.bool) if mask is None else _u(mask); i, x, m = torch.broadcast_tensors(i, v.t, m)
    j = i[m]; assert j.numel() == 0 or (int(j.min()) >= 0 and int(j.max()) < p.b.numel()), 'store out of bounds'; p.b[j] = x[m]
def where(c, a, b):
    d = next((x.d for x in (a, b) if isinstance(x, T)), None)
    if d is None: k = torch.float32 if isinstance(a, float) else torch.int32; return T(torch.where(c.t, torch.tensor(a, dtype=k), torch.tensor(b, dtype=k)))
    f = lambda x: x.t if isinstance(x, T) else torch.tensor(x, dtype=a.t.dtype if isinstance(a, T) else b.t.dtype); return T(torch.where(c.t, f(a), f(b)), d)
def _mm(f): return lambda a, b: T(f(_u(a), torch.as_tensor(_u(b), dtype=a.t.dtype)), a.d)
def fma(a, b, c): return T((a.t.double() * b.t.double() + c.t.double()).float())
def f1(f): return lambda x: T(f(x.t), x.d)
def red(f): return lambda x, axis=None: T(f(x.t, axis), x.d)
def split(x): return T(x.t[..., 0], x.d), T(x.t[..., 1], x.d)


PID = [0]


class Fn:
    """@triton.jit stand-in: called inside a kernel it is the plain function; fn[grid](...) runs every program in turn"""
    def __init__(s, f): s.f = f
    def __call__(s, *a, **k): return s.f(*a, **k)
    def __getitem__(s, g):
        def run(*a, **k):
            for n in ('num_warps', 'enable_fp_fusion'): k.pop(n, None)
            w = lambda x: Ptr(x.reshape(-1) if x.is_contiguous() else 1 / 0) if torch.is_tensor(x) else x; a = [w(x) for x in a]; k = {n: w(x) for n, x in k.items()}
            for i in range(g[0]): PID[0] = i; s.f(*a, **k)
        return run


def fake():
    tl = types.ModuleType('triton.language'); tl.__dict__.update({k: v for k, v in DT.items()}); mt = types.SimpleNamespace(sqrt_rn=f1(torch.sqrt))
    tl.__dict__.update(constexpr=object, load=load, store=store, where=where, minimum=_mm(torch.minimum), maximum=_mm(torch.maximum), abs=f1(torch.abs), floor=f1(torch.floor), exp=f1(torch.exp), sqrt=f1(torch.sqrt), fma=fma, math=mt,
                       sum=red(lambda t, a: t.sum(a, dtype=t.dtype)), max=red(lambda t, a: t.amax(a)), zeros=lambda s, d: T(torch.zeros(s, dtype=d)), arange=lambda a, b: T(torch.arange(a, b, dtype=torch.int32)), reshape=lambda x, s: T(x.t.reshape(s), x.d),
                       join=lambda a, b: T(torch.stack([a.t, b.t], -1), a.d), split=split, static_range=range, debug_barrier=lambda: None, program_id=lambda a: T(torch.tensor(PID[0], dtype=torch.int32)),
                       div_rn=lambda a, b: (a if isinstance(a, T) else T(torch.tensor(a, dtype=torch.float32)))._bin(b, torch.div))
    ex = types.ModuleType('triton.language.extra'); ex.libdevice = types.SimpleNamespace(rint=f1(torch.round)); tr = types.ModuleType('triton'); tr.jit = Fn; tr.language = tl; tl.extra = ex
    return {'triton': tr, 'triton.language': tl, 'triton.language.extra': ex}


def load_mods(names=('gdn98k', 'gdn98x', 'gdn126s', 'gdn190r')):
    """the kernel modules, executed against the stand-ins; sys.modules is restored afterwards"""
    fk = fake(); keep = {n: sys.modules.get(n) for n in (*fk, *names)}; paths = {n: importlib.util.find_spec(n).origin for n in names}; out = {}
    try:
        sys.modules.update(fk)
        for n in names: sp = importlib.util.spec_from_file_location(n, paths[n]); m = importlib.util.module_from_spec(sp); sys.modules[n] = m; sp.loader.exec_module(m); out[n] = m
    finally:
        for n, m in keep.items():
            if m is None: sys.modules.pop(n, None)
            else: sys.modules[n] = m
    return types.SimpleNamespace(**out)
