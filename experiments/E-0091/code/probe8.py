"""E-0091 fix round 8 probe: bytes per row of engine93s buffers at the two cells' Tmax, and the workspace of the OOM'd cell (peak - weights - alloc)."""
import sys, os, json, torch
sys.path.insert(0, os.getcwd())
import engine93 as G, engine93s as S, engine93x as X
ev, cfg = G.build_ev(); arch = G.arch_of(sys.argv[1], cfg['linear']); model = ev.sample(arch); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
eng = S.Engine(model); w = torch.cuda.memory_allocated()
for T in (27200, 15500):
    m0 = torch.cuda.memory_allocated(); eng.alloc(32, T); per = (torch.cuda.memory_allocated() - m0) / 32; eng.free()
    print(f'PROBE {sys.argv[1]} Tmax {T} weights {w / 2**30:.2f} GiB per_row {per / 2**20:.1f} MiB slice32 {32 * per / 2**30:.2f} GiB', flush=True)
