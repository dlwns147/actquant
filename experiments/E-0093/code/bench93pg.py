"""E-0093 step 15 (c) peak memory vs formula and (d) decode speed of engine93pg at B 24, 16K (cfg w4kv4: W4 packed GEMM, KV4 -> KV2).
Defaults: p = 832 (E-0094 reservation: RES 17,216 = p + L), L = 16,384, s = 12,416 = the latest multiple of 128 with
KV4(p + s) <= cap - W, cap = 1.01 x T24a and T24a = midpoint of the W4+KV2 / W4+KV4 formula peaks at B 24 (so KV4(p + s) <=
RES (kv2 + kv4) / 2 + 0.01 T24a / B per row; see report).
One process, in order (bench mode: prompt length checks off; rows are fast-forwarded by their lens, positions never written are
zero codes / scales, which the speed of the kernels does not depend on):
 1. alloc(B); prefill row 0 with p random tokens; copy to all rows; 8 + 32 timed steps at context p (phase KV4).
 2. jump to context p + s - 48: 8 + 32 timed steps (KV4, the largest KV4 context), profiled 4 steps.
 3. the step that reaches p + s generated: every row switches (requant over p + s positions; seconds per row timed).
 4. jump to context L - 48 + p (KV2): 8 + 32 timed steps, profiled.
 5. mixed: rows 0-11 KV2 at 16K, rows 12-23 KV4 at p + s - 48 (fresh alloc), 8 + 32 timed steps.
 Peak = torch.cuda.max_memory_allocated over 1-4 (one alloc); weights = memory_allocated after the build.
  python bench93pg.py --out <json> [--B 24 --p 832 --L 16384 --s 12416]"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import engine93sw as SW, engine93pg as PG, kvlayout as KL
ap = argparse.ArgumentParser(); ap.add_argument('--B', type=int, default=24); ap.add_argument('--p', type=int, default=832)
ap.add_argument('--L', type=int, default=16384); ap.add_argument('--s', type=int, default=12416); ap.add_argument('--ndec', type=int, default=32)
ap.add_argument('--out', required=True); a = ap.parse_args()
ev, cfg, model, _ = SW.build('w4kv4', keep_fake=False)
import gc; gc.collect(); torch.cuda.empty_cache(); WB = SW.weight_bytes(model); W0 = torch.cuda.memory_allocated(); WB['allocated_after_build'] = W0
g = torch.Generator().manual_seed(93); B = a.B; res = dict(B=B, p=a.p, L=a.L, s=a.s, weights=WB); out = lambda: json.dump(res, open(a.out, 'w'), indent=1)


def prof4(eng, toks, lens):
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
    return {k: round(v, 2) for k, v in cls.items()}


def timed(eng, lens, tag, prof=False):
    toks = torch.randint(1000, 150000, (a.ndec + 8, len(lens)), generator=g).tolist()
    for i in range(8): eng.step(toks[i], lens); lens = [x + 1 for x in lens]
    torch.cuda.synchronize(); t0 = time.time()
    for i in range(a.ndec): eng.step(toks[8 + i], lens); lens = [x + 1 for x in lens]
    torch.cuda.synchronize(); dt = time.time() - t0
    r = dict(tag=tag, ctx_end=max(lens), phases=sorted(set(eng.phh[:len(lens)])), sec_per_step=dt / a.ndec, tok_per_s=len(lens) * a.ndec / dt)
    if prof: r['gpu_ms_per_step'] = prof4(eng, toks, lens)
    print('[bench]', json.dumps(r), flush=True); return r, lens


torch.cuda.reset_peak_memory_stats()
eng = PG.Engine(model, a.s, a.p, a.L); eng.bench = True; eng.alloc(B)
M_alloc = torch.cuda.memory_allocated(); KB = eng.kv_packed_bytes(); FO = eng.formula_kv_per_row()
res.update(kv_bytes=KB, formula_kv_per_row=FO, allocated_after_alloc=M_alloc)
ids = torch.randint(1000, 150000, (a.p,), generator=g).tolist(); eng.prefill(ids, 0)
for r in range(1, B): eng.move(0, r, a.p)
runs = []
x, _ = timed(eng, [a.p] * B, 'kv4_ctx_p'); runs.append(x)
c4 = a.p + a.s - 48
x, lens = timed(eng, [c4] * B, 'kv4_ctx_p+s-48', prof=True); runs.append(x)
assert all(v == 0 for v in eng.phh[:B])
lens = [a.p + a.s - 1] * B                                            # this step stores generated token s of every row -> switch
torch.cuda.synchronize(); t0 = time.time(); eng.step([1000] * B, lens); torch.cuda.synchronize(); tsw = time.time() - t0
res['switch'] = dict(rows=len(eng.switch_log), nlen=eng.switch_log[0][1] if eng.switch_log else None, step_with_switch_s=tsw, per_row_s=tsw / max(1, len(eng.switch_log)))
print('[bench] switch', json.dumps(res['switch']), flush=True)
x, _ = timed(eng, [a.p + a.L - 48 - 1] * B, 'kv2_ctx_p+L-48', prof=True); runs.append(x)
PK = torch.cuda.max_memory_allocated(); res['peak_alloc'] = PK; res['peak_reserved'] = torch.cuda.max_memory_reserved()
kvf = B * FO['max']; fixed_alloc = M_alloc - W0 - KB['arena_bytes']
res['memory'] = dict(weights=W0, arena=KB['arena_bytes'], formula_kv=kvf, arena_over_formula=KB['arena_bytes'] / kvf,
                     fixed_alloc_non_arena=fixed_alloc, raw_sink_ring=KB['raw_per_row'] * KB['raw_rows'],
                     peak_over_W_plus_formula=PK / (W0 + kvf), peak_over_W_plus_formula_plus_fixed=PK / (W0 + kvf + fixed_alloc),
                     transient_above_alloc=PK - M_alloc,
                     static_kv4_pL=B * FO['kv4_per_token'] * (a.p + a.L), static_kv2_pL=B * FO['kv2_per_token'] * (a.p + a.L))
print('[bench] memory', json.dumps(res['memory']), flush=True)
eng.free(); out()
# 5. mixed phases
eng.alloc(B); eng.prefill(ids, 0)
for r in range(1, B): eng.move(0, r, a.p)
for r in range(B // 2): eng.requant(r, a.p)                          # rows 0 .. B/2-1 in KV2
lens = [a.p + a.L - 48 - 1 - 40] * (B // 2) + [a.p + a.s - 48 - 40] * (B - B // 2)
x, _ = timed(eng, lens, 'mixed_half_kv2_16K_half_kv4', prof=True); runs.append(x)
eng.free(); res['runs'] = runs; out(); print('[bench] done', flush=True)
