"""E-0093 step 14: bench93sp3 + cell sw:<cfg> (engine93sw, packed W GEMM, fake bf16 weights dropped); the profiler counts the k93w4 kernels
(_wmm / _red) as gemm; each result carries weight_bytes. Previous doc:
E-0093 step 12: bench93sp2 + cell sp3:<cfg> (engine93sp3). E-0093 step 11: bench93sp + cell sp2:<cfg> (engine93sp2); step 10's lane lost its --Bs argument to a comment (fixed here). E-0093 step 10: speed of engine93sp on the frozen picks vs engine93s on uniform W4 + KV2 (bench93s loop; one cell per process
because each arm has its own W arch).  python bench93sp.py --cell sp:knap5.155 --Bs 24,64 --ctx 16384 --out <json>"""
"""E-0093 step 9: bench93x with cells e93s:<cfg> (engine93s, CUDA graphs), e93s0:<cfg> (engine93s kernel, no graphs) and --prof (torch
profiler of 4 decode steps per cell: GPU time by kernel class). Original doc of bench93x:
E-0093 step 6 cost: decode tokens/s and peak memory, engine93x packed (cfgs w4kv4 / w4kv2 / mixB) at B in {24, 64, 128} and
engine85 fake (w4kv2) at B = 24. Buffers are allocated for a 16K generation cap (Tmax = 256 + 16384); the decode speed is read at
contexts C in {1024, 8192, 16384}: row 0 is prefilled at batch 1 with C random tokens and copied to the other rows (lengths
C - 7r), then 8 warm-up and NDEC timed decode steps (cuda synchronize). Peak = torch max_memory_allocated incl. weights.
  python bench93x.py --cells e93x:w4kv4,e93x:w4kv2,e93x:mixB,e85:w4kv2 --Bs 24,64,128 --ctx 1024,8192,16384 --out <json>"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import engine85 as E85, engine93x as X, engine93s as S, engine93sp as SP, engine93sp2 as SP2, engine93sp3 as SP3, engine93sw as SW
from accept93x_cfgs import CFGS
ap = argparse.ArgumentParser(); ap.add_argument('--cell', required=True)   # sp2:knap5.155 | sp2:grid5.155 | e93s:w4kv2 (one model per process)
ap.add_argument('--Bs', default='24,64,128')
ap.add_argument('--ctx', default='1024,8192,16384'); ap.add_argument('--ndec', type=int, default=32); ap.add_argument('--prof', type=int, default=0); ap.add_argument('--out', required=True); a = ap.parse_args()
en, cf = a.cell.split(':')
if en == 'sw':
    ev, cfg, model, _ = SW.build(cf, keep_fake=False)
else:
    ev, cfg = E85.build_ev(); model = ev.sample(E85.arch_of(cf, cfg['linear'])); ev.awq_tm.master = None; ev.awq_tm = None
import gc; gc.collect(); torch.cuda.empty_cache(); WB = SW.weight_bytes(model); WB['allocated_after_build'] = torch.cuda.memory_allocated(); print('[bench] weights', WB, flush=True)
g = torch.Generator().manual_seed(93); res = []; TM = 256 + 16384
if True:
    eng = SW.Engine(model) if en == 'sw' else SP3.Engine(model) if en == 'sp3' else SP2.Engine(model) if en == 'sp2' else SP.Engine(model) if en == 'sp' else S.Engine(model, graphs=True)
    for B in map(int, a.Bs.split(',')):
        for C in map(int, a.ctx.split(',')):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            try:
                eng.alloc(B, TM); tp = time.time()
                eng.prefill(torch.randint(1000, 150000, (C,), generator=g).tolist(), 0)
                for r in range(1, B): eng.move(0, r, C)
                torch.cuda.synchronize(); tp = time.time() - tp; lens = [C - 7 * r - a.ndec - 8 for r in range(B)]
                toks = torch.randint(1000, 150000, (a.ndec + 8, B), generator=g).tolist()
                for i in range(8): eng.step(toks[i], lens); lens = [x + 1 for x in lens]
                torch.cuda.synchronize(); t0 = time.time()
                for i in range(a.ndec): eng.step(toks[8 + i], lens); lens = [x + 1 for x in lens]
                torch.cuda.synchronize(); dt = time.time() - t0
                prof = None
                if a.prof:
                    from torch.profiler import profile, ProfilerActivity
                    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
                        for i in range(4): eng.step(toks[i], lens)
                        torch.cuda.synchronize()
                    cls = {}
                    for e in pr.key_averages():
                        t = getattr(e, 'device_time_total', 0) or getattr(e, 'cuda_time_total', 0)
                        if not t or e.key.startswith('aten::') or e.key.startswith('cuda') or e.key.startswith('ProfilerStep'): continue
                        k = e.key.lower(); c = ('attn' if ('_attn' in k or 'combine' in k) else 'gemm' if k.startswith('_wmm') or k.startswith('_red') or any(x in k for x in ('gemm', 'cutlass', 'sm90', 'sm100', 'sm120', 'xmma', 'cublas')) else 'other')
                        cls[c] = cls.get(c, 0) + t / 4 / 1e3
                        cls.setdefault('top', []).append((e.key[:60], round(t / 4 / 1e3, 3))) if False else None
                    prof = dict(gpu_ms_per_step={k: round(v, 2) for k, v in cls.items()}, wall_ms_per_step=dt / a.ndec * 1e3)
                r = dict(engine=en, cfg=cf, B=B, ctx=C, Tmax=TM, sec_per_step=dt / a.ndec, tok_per_s=B * a.ndec / dt, prefill_copy_s=tp, prof=prof,
                         peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, kv_bytes=eng.kv_packed_bytes() if en in ('sp2', 'sp3', 'sw') else None, weight_bytes=WB)
            except torch.OutOfMemoryError:
                r = dict(engine=en, cfg=cf, B=B, ctx=C, Tmax=TM, error='OOM')
            eng.free(); res.append(r); print('[bench]', json.dumps(r), flush=True)
            json.dump(res, open(a.out, 'w'), indent=1)
