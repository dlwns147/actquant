"""dump ttgir / ptx stats of the class-2 DM=1 _sts specialisation for OLD and NEW modules (layout comparison)"""
import os, sys, json, torch, importlib.util, re
os.environ['E93_MF'] = '16'
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
import gdn126 as G0, state98f as SF
mods = dict(a=os.environ['EQ_A'], b=os.environ['EQ_B'])
dev = 'cuda'; plan = torch.load('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', map_location='cpu')['plan']; K = V = 128; M = SF.M_PW; N = 16
auto = json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))[os.environ['E126_AUTO'].rsplit(':', 1)[1]]
j = 0; bits = torch.as_tensor(plan[j][0]).int(); L = G0.Lay(bits, plan[j][1].float(), dev); Hh = bits.numel(); Hk = 16
for nm, p in mods.items():
    m = load('g_' + nm, p); per = m.per_from(auto)
    cap = {}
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
    m.step(torch.randn(N * Hk, K, device=dev).bfloat16(), torch.randn(N * Hk, K, device=dev).bfloat16(), torch.randn(N * Hh, V, device=dev).bfloat16(), -torch.rand(N * Hh, device=dev) * 0.1, torch.rand(N * Hh, device=dev), torch.empty(N * Hh, V, dtype=torch.bfloat16, device=dev), L, d, torch.zeros(N, Hh, K, V, device=dev), L.xcls, 1, N, Hh, Hk, K, V, M, NW=4, per=per, chk=int(os.environ.get("DCHK","0")), dm=1, tt=TT[j], sb=SB, ly=j)
    r = cap['k']; t = r.asm['ttgir']; open(f'/SSD/actquant_rloop/E-0181/out/ttgir_{nm}.txt', 'w').write(t); open(f'/SSD/actquant_rloop/E-0181/out/llir_{nm}.txt', 'w').write(r.asm['llir']); open(f'/SSD/actquant_rloop/E-0181/out/ptx_{nm}.txt', 'w').write(r.asm['ptx']); open(f'/SSD/actquant_rloop/E-0181/out/cubin_{nm}.cubin', 'wb').write(r.asm['cubin'])
    print(nm, 'regs', r.n_regs, 'spills', r.n_spills, 'convert_layout', t.count('convert_layout'), 'reduce', t.count('tt.reduce'), 'blocked layouts', len(set(re.findall(r'#blocked\d*', t))), 'ptx lines', r.asm['ptx'].count('\n'), flush=True)
