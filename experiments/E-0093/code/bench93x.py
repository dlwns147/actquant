"""E-0093 step 6 cost: decode tokens/s and peak memory, engine93x packed (cfgs w4kv4 / w4kv2 / mixB) at B in {24, 64, 128} and
engine85 fake (w4kv2) at B = 24. Buffers are allocated for a 16K generation cap (Tmax = 256 + 16384); the decode speed is read at
contexts C in {1024, 8192, 16384}: row 0 is prefilled at batch 1 with C random tokens and copied to the other rows (lengths
C - 7r), then 8 warm-up and NDEC timed decode steps (cuda synchronize). Peak = torch max_memory_allocated incl. weights.
  python bench93x.py --cells e93x:w4kv4,e93x:w4kv2,e93x:mixB,e85:w4kv2 --Bs 24,64,128 --ctx 1024,8192,16384 --out <json>"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import engine85 as E85, engine93x as X
from accept93x_cfgs import CFGS
ap = argparse.ArgumentParser(); ap.add_argument('--cells', default='e93x:w4kv4,e93x:w4kv2,e93x:mixB,e85:w4kv2'); ap.add_argument('--Bs', default='24,64,128')
ap.add_argument('--ctx', default='1024,8192,16384'); ap.add_argument('--ndec', type=int, default=32); ap.add_argument('--out', required=True); a = ap.parse_args()
ev, cfg = E85.build_ev(); model = ev.sample(E85.arch_of('w4kv4', cfg['linear'])); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
g = torch.Generator().manual_seed(93); res = []; TM = 256 + 16384
for cell in a.cells.split(','):
    en, cf = cell.split(':'); X.set_kv_bits(model, *CFGS[cf])
    eng = E85.Engine(model) if en == 'e85' else X.Engine(model, mode='packed')
    for B in map(int, a.Bs.split(',')):
        if en == 'e85' and B != 24: continue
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
                r = dict(engine=en, cfg=cf, B=B, ctx=C, Tmax=TM, sec_per_step=dt / a.ndec, tok_per_s=B * a.ndec / dt, prefill_copy_s=tp,
                         peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
            except torch.OutOfMemoryError:
                r = dict(engine=en, cfg=cf, B=B, ctx=C, Tmax=TM, error='OOM')
            eng.free(); res.append(r); print('[bench]', json.dumps(r), flush=True)
            json.dump(res, open(a.out, 'w'), indent=1)
