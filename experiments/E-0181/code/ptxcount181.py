"""E-0181: static PTX instruction count of the class-2 _sts kernel (layer 0 of DB7) per module and dither mode; per element = count / 64 (64 elements per thread per 128 x 32 block, 2 warps)"""
import os, sys, json, torch, importlib.util, re, collections
os.environ['E93_MF'] = '16'
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
import gdn126 as G0, state98f as SF
dev = 'cuda'; plan = torch.load('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', map_location='cpu')['plan']; K = V = 128; M = SF.M_PW; N = 16
auto = json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))[os.environ['E126_AUTO'].rsplit(':', 1)[1]]
j = 0; bits = torch.as_tensor(plan[j][0]).int(); L = G0.Lay(bits, plan[j][1].float(), dev); Hh = bits.numel(); Hk = 16
out = {}
for nm, p, dm in (('rtn', sys.argv[1], 0), ('quad', sys.argv[1], 1), ('r2h', sys.argv[2], 1)):
    m = load('g_' + nm, p); per = m.per_from(auto); cap = {}
    class Prox:
        def __init__(s, k): s.k = k
        def __getitem__(s, grid):
            f = s.k[grid]
            def call(*a, **kw):
                r = f(*a, **kw)
                if kw['BC'] == 2: cap['k'] = r
                return r
            return call
    m._sts = Prox(m._sts)
    d = dict(codes=torch.randint(0, 256, (N, L.NB), dtype=torch.uint8, device=dev), aux=(torch.rand(N, L.NA, device=dev) * 0.05 + 0.01).half(), qp=torch.randint(0, 120, (N, M, Hh, K), dtype=torch.uint8, device=dev), qps=torch.rand(N, M, Hh, device=dev) * 0.01, qv=torch.randint(0, 120, (N, M, Hh, V), dtype=torch.uint8, device=dev), qvs=torch.rand(N, M, Hh, device=dev) * 0.01)
    TT = torch.full((24, N), 300, dtype=torch.int32, device=dev); SB = torch.arange(N, dtype=torch.int32, device=dev)
    kw = dict(dm=1, tt=TT[j], sb=SB, ly=j) if dm else {}
    m.step(torch.randn(N * Hk, K, device=dev).bfloat16(), torch.randn(N * Hk, K, device=dev).bfloat16(), torch.randn(N * Hh, V, device=dev).bfloat16(), -torch.rand(N * Hh, device=dev) * 0.1, torch.rand(N * Hh, device=dev), torch.empty(N * Hh, V, dtype=torch.bfloat16, device=dev), L, d, torch.zeros(N, Hh, K, V, device=dev), L.xcls, 1, N, Hh, Hk, K, V, M, NW=4, per=per, **kw)
    r = cap['k']; ptx = r.asm['ptx']; c = collections.Counter()
    for l in ptx.split('\n'):
        l = l.strip()
        if not l or l.startswith(('.', '//', '$L', '{', '}', '@')) and not l.startswith('@%p'): continue
        op = l.split()[0]
        if op.startswith('@'): op = l.split()[1]
        if op.endswith(':') or op in ('ret;', 'bra'): continue
        c[re.sub(r'\.(rn|u32|s32|f32|b32|b64|lo|f32x2|s16x2|u16|s16|f16|b16)', '', op)] += 1
    out[nm] = dict(total=sum(c.values()), regs=r.n_regs, spills=r.n_spills, top=c.most_common(14))
    print(nm, out[nm]['total'], 'regs', r.n_regs, 'spills', r.n_spills, flush=True)
json.dump(out, open('/SSD/actquant_rloop/E-0181/out/ptxcount181.json', 'w'), indent=1)
for nm in out: print(nm, out[nm]['total'], 'per element vs rtn: %.1f' % ((out[nm]['total'] - out['rtn']['total']) / 64.0))
