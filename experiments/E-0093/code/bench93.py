"""E-0093 step 5 throughput: decode tokens/s of the current engine (engine85) vs the batch-invariant engine93 (fake / packed / fp)
at batch B and context C (each row prefilled at batch 1 with C - j*7 random tokens, j = row, so lengths differ), then NDEC decode
steps (fixed random tokens), timed after 8 warm-up steps with cuda synchronize. Peak memory per engine.
  python bench93.py --arm w4kv2|fp16 --engines e85,e93:fake,e93:packed --grid 24x16384,24x1024,1x16384,1x1024 --out <json>"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import engine85 as E85, engine93 as E93
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--engines', required=True); ap.add_argument('--grid', default='24x16384,24x1024,1x16384,1x1024')
ap.add_argument('--ndec', type=int, default=64); ap.add_argument('--out', required=True); a = ap.parse_args()
ev, cfg = E85.build_ev(); arch = E85.arch_of(a.arm, cfg['linear']); model = ev.sample(arch); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
g = torch.Generator().manual_seed(93); V = 150000; res = []
for spec in a.engines.split(','):
    if spec == 'e85':
        eng = E85.Engine(model, fp=a.arm == 'fp16'); name = 'e85_' + ('fp' if a.arm == 'fp16' else 'fake')
    else:
        mode = 'fp' if a.arm == 'fp16' else spec.split(':')[1]; eng = E93.Engine(model, mode=mode); name = 'e93_' + mode
    for cell in a.grid.split(','):
        B, C = map(int, cell.split('x'))
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated()
        try:
            eng.alloc(B, C + a.ndec + 32)
            lens = []; tp = time.time()
            for r in range(B):
                n = C - 7 * r; ids = torch.randint(1000, V, (n,), generator=g).tolist(); eng.prefill(ids, r); lens.append(n)
            torch.cuda.synchronize(); tp = time.time() - tp
            toks = torch.randint(1000, V, (a.ndec + 8, B), generator=g).tolist()
            for i in range(8): eng.step(toks[i], lens); lens = [x + 1 for x in lens]
            torch.cuda.synchronize(); t0 = time.time()
            for i in range(a.ndec): eng.step(toks[8 + i], lens); lens = [x + 1 for x in lens]
            torch.cuda.synchronize(); dt = time.time() - t0
            r = dict(arm=a.arm, engine=name, B=B, ctx=C, ndec=a.ndec, sec_per_step=dt / a.ndec, tok_per_s=B * a.ndec / dt, prefill_s=tp,
                     peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, kv_gib=(torch.cuda.memory_allocated() - m0) / 2 ** 30)
        except torch.OutOfMemoryError as e:
            r = dict(arm=a.arm, engine=name, B=B, ctx=C, error='OOM')
        eng.free(); res.append(r); print('[bench]', json.dumps(r), flush=True)
        json.dump(res, open(a.out, 'w'), indent=1)
