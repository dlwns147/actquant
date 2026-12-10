"""E-0094 exec_3 step 3 (tiers): non-weight CUDA peak on engine93sp3 (the evaluation engine), as p1 item 4 (gpu94.py stage A) did on
engine93x: prefill P = 832 on row 0, copy to the B rows, 8 decode steps at lens near the full reservation 17,216; B in {1, 24}; the
tier-defining configs of the prereg (cheapest = W2 K2 V2, W4 + KV2, W4 + KV4; g128, no pruning, as p1).
non_weight = max_memory_allocated - memory_allocated before eng.alloc (weights + the AWQ master copy excluded; the deployed W bytes
are the formula's, prereg revision "hybrid formula"). Also eng.kv_packed_bytes() (measured buffer bytes).
  python tier94.py --out <json>   (cwd search_tf5, env E-0093 code/env.sh + E-0094 code on PYTHONPATH)"""
import argparse, json, os, sys
sys.path.insert(0, os.getcwd())
import torch
import engine85 as E85, engine93sp as SP, engine93sp3 as SP3
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
RES, P, L = 17216, 832, 36
ev, cfg = E85.build_ev(); LIN = cfg['linear']
def uni(w, k, v): return dict(q=dict(w={l: [w] * L for l in LIN}, k=[[k, 128]] * L, v=[[v, 128]] * L), p=dict(k=[0] * L, v=[0] * L))
CF = dict(cheapest=uni(2, 2, 2), w4kv2=uni(4, 2, 2), w4kv4=uni(4, 4, 4)); g = torch.Generator().manual_seed(94); res = []
for name, arch in CF.items():
    model = ev.sample(arch); kv = SP.set_arch_kv(model, None); eng = SP3.Engine(model)
    for B in (1, 24):
        torch.cuda.empty_cache(); torch.cuda.synchronize(); base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
        eng.alloc(B, RES); eng.prefill(torch.randint(1000, 150000, (P,), generator=g).tolist(), 0)
        for r in range(1, B): eng.move(0, r, P)
        lens = [RES - 24 - r for r in range(B)]
        for i in range(8): eng.step(torch.randint(1000, 150000, (B,), generator=g).tolist(), lens); lens = [x + 1 for x in lens]
        torch.cuda.synchronize()
        r = dict(cfg=name, B=B, base=base, peak_alloc=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                 non_weight=torch.cuda.max_memory_allocated() - base, kv_packed=eng.kv_packed_bytes(), kv=kv)
        eng.free(); res.append(r); print('[tier94]', json.dumps({k: v for k, v in r.items() if k != 'kv'}), flush=True)
        json.dump(res, open(a.out, 'w'), indent=1)
    del eng
