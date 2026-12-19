"""E-0171 kernel-level bit equality + timing: OLD (eng_orig gdn126s) vs NEW (eng gdn126s) on the same synthetic states, DM 0 and 1, S steps, every output compared as bytes.
usage: eqk171.py out.json [N=256] [S=6] [LAYERS=all|0,5,11] [ONLY=2|-1] [R=15]"""
import os, sys, json, torch, importlib.util, hashlib
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 256; S = int(sys.argv[3]) if len(sys.argv) > 3 else 6
LY = sys.argv[4] if len(sys.argv) > 4 else 'all'; ONLY = int(sys.argv[5]) if len(sys.argv) > 5 else -1; R = int(sys.argv[6]) if len(sys.argv) > 6 else 15; CHK = os.environ.get('EQ_CHK') == '1'
os.environ['E93_MF'] = str(N)
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
import gdn126 as G0, state98f as SF
OLD = load('gs_old', os.environ.get('EQ_OLD', '/SSD/actquant_rloop/E-0171/eng_orig/e126/gdn126s.py')); NEW = load('gs_new', os.environ.get('EQ_NEW', '/SSD/actquant_rloop/E-0171/eng/e126/gdn126s.py'))
dev = 'cuda'; plan = torch.load('/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt', map_location='cpu')['plan']; K = V = 128; M = SF.M_PW
auto = json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))[os.environ['E126_AUTO'].rsplit(':', 1)[1]]; PER = OLD.per_from(auto); PERN = NEW.per_from(auto)
for _c, _v in json.loads(os.environ.get('EQ_PERN', '{}')).items(): PERN[int(_c)] = dict(PERN[int(_c)], **_v)
print('PERN', PERN, flush=True)
js = range(24) if LY == 'all' else [int(x) for x in LY.split(',')]
g = torch.Generator(device=dev).manual_seed(7)
def mk(j):
    bits = torch.as_tensor(plan[j][0]).int(); L = G0.Lay(bits, plan[j][1].float(), dev); Hh = bits.numel(); Hk = 16
    d = dict(codes=torch.randint(0, 256, (N, L.NB), dtype=torch.uint8, device=dev, generator=g), aux=(torch.rand(N, L.NA, device=dev, generator=g) * 0.05 + 0.01).half(),
             qp=torch.randint(0, 120, (N, M, Hh, K), dtype=torch.uint8, device=dev, generator=g), qps=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01,
             qv=torch.randint(0, 120, (N, M, Hh, V), dtype=torch.uint8, device=dev, generator=g), qvs=torch.rand(N, M, Hh, device=dev, generator=g) * 0.01)
    return j, L, d, Hh, Hk
def inputs(Hh, Hk):
    return dict(qc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), kc=torch.randn(N * Hk, K, device=dev, generator=g).bfloat16(), vc=torch.randn(N * Hh, V, device=dev, generator=g).bfloat16(),
                gc=-torch.rand(N * Hh, device=dev, generator=g) * 0.1, bc=torch.rand(N * Hh, device=dev, generator=g), o=torch.empty(N * Hh, V, dtype=torch.bfloat16, device=dev), SS=torch.zeros(N, Hh, K, V, device=dev))
lays = [mk(j) for j in js]
def cls(L): return [(c, hl) for c, hl in L.xcls if ONLY < 0 or c == ONLY]
def sig(t): return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:12]
res = dict(N=N, S=S, layers=list(js), only=ONLY, eq={}, ms={})
for DM in (0, 1):
    bad = 0; tot = 0
    for j, L, d0, Hh, Hk in lays:
        dO = {k: v.clone() for k, v in d0.items()}; dN = {k: v.clone() for k, v in d0.items()}
        TT = torch.full((24, N), 100, dtype=torch.int32, device=dev); SB = torch.arange(N, dtype=torch.int32, device=dev)
        for s in range(S):
            inp = inputs(Hh, Hk); iO = {k: v.clone() for k, v in inp.items()}; iN = {k: v.clone() for k, v in inp.items()}
            kw = dict(dm=DM, tt=TT[j].clone(), sb=SB, ly=j) if DM else {}
            OLD.step(iO['qc'], iO['kc'], iO['vc'], iO['gc'], iO['bc'], iO['o'], L, dO, iO['SS'], cls(L), 1, N, Hh, Hk, K, V, M, NW=4, per=PER, chk=CHK, **kw)
            kw = dict(dm=DM, tt=TT[j].clone(), sb=SB, ly=j) if DM else {}
            NEW.step(iN['qc'], iN['kc'], iN['vc'], iN['gc'], iN['bc'], iN['o'], L, dN, iN['SS'], cls(L), 1, N, Hh, Hk, K, V, M, NW=4, per=PERN, chk=CHK, **kw)
            TT[j] += 1
            for nm in ('codes', 'aux', 'qp', 'qps', 'qv', 'qvs'):
                tot += 1; df = int((dO[nm].view(torch.uint8) != dN[nm].view(torch.uint8)).sum()); bad += int(df > 0)
                if df: print('  DIFF dm', DM, 'layer', j, 'step', s, nm, df, flush=True)
            if CHK:
                df = int((iO['SS'].view(torch.uint8) != iN['SS'].view(torch.uint8)).sum()); tot += 1; bad += int(df > 0)
                if df:
                    print('  DIFF dm', DM, 'layer', j, 'step', s, 'X(O prime)', df, flush=True)
                    a = iO['SS']; b = iN['SS']; m = (a.view(torch.int32) != b.view(torch.int32)); rr_, hh_, kk_, jj_ = m.nonzero(as_tuple=True)
                    print('   elements', m.sum().item(), 'rows', rr_.unique().numel(), 'heads', hh_.unique().tolist()[:40], 'k-hist', torch.bincount(kk_, minlength=128).nonzero().numel(), 'j-blocks', torch.bincount(jj_ // 32, minlength=4).tolist(),
                          'maxabs', (a - b).abs().max().item(), 'maxrel', ((a - b).abs() / a.abs().clamp_min(1e-30)).max().item(), flush=True)
                    i0 = 0; print('   first', [(int(rr_[i]), int(hh_[i]), int(kk_[i]), int(jj_[i]), float(a[rr_[i], hh_[i], kk_[i], jj_[i]]), float(b[rr_[i], hh_[i], kk_[i], jj_[i]])) for i in range(5)], flush=True)
            tot += 1; df = int((iO['o'].view(torch.uint8) != iN['o'].view(torch.uint8)).sum()); bad += int(df > 0)
            if df: print('  DIFF dm', DM, 'layer', j, 'step', s, 'o', df, flush=True)
    res['eq'][str(DM)] = dict(compared=tot, differ=bad); print('DM', DM, 'compared', tot, 'differ', bad, flush=True)
# timing
inps = [inputs(Hh, Hk) for j, L, d, Hh, Hk in lays]; TT = torch.full((24, N), 300, dtype=torch.int32, device=dev); SB = torch.arange(N, dtype=torch.int32, device=dev)
def timeit(mod, per, DM):
    ts = []
    for rep in range(R + 3):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record()
        for (j, L, d, Hh, Hk), i in zip(lays, inps):
            kw = dict(dm=DM, tt=TT[j], sb=SB, ly=j) if DM else {}
            mod.step(i['qc'], i['kc'], i['vc'], i['gc'], i['bc'], i['o'], L, d, i['SS'], cls(L), 1, N, Hh, Hk, K, V, M, NW=4, per=per, **kw)
        e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    ts = sorted(ts[3:]); return ts[len(ts) // 2]
for rep in range(2):
    for DM in (0, 1):
        for nm, mod, per in (('old', OLD, PER), ('new', NEW, PERN)):
            res['ms'].setdefault(f'{nm}_dm{DM}', []).append(timeit(mod, per, DM))
print(json.dumps(res['ms']), flush=True)
json.dump(res, open(out, 'w'), indent=1)
