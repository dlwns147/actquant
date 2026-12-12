"""E-0098 exec_16 attention (v2: + VEC word-vector unpack) microbenchmark + numerics: engine98j split/ring/merge (ieee) vs engine98t (tf32, hoisted K scales) on a
synthetic packed-g128 arena (random 2/4-bit codes, scales in [-1, 1] range, bf16 ring), per (MF, context, SPLIT, NW, BT).
usage: E98_KVG=128 python test16.py <out.json>"""
import os, sys, json, itertools
import torch
import engine98t as ET, engine98j as EJ, engine98f as EF, engine98i as EI
G = EJ.KVG; NKV, HH, D = 4, 16, 256; dev = 'cuda'


class Ly: pass


def make(MF, T, ctx, w):
    L = Ly(); L.nkv = NKV
    n1 = NKV * D * T * w // 8; n2 = NKV * D * (T // G) * 2
    torch.manual_seed(0)
    for nm in ('ak', 'av'):
        a = torch.empty(MF, n1 + 2 * n2, dtype=torch.uint8, device=dev)
        a[:, :n1] = torch.randint(0, 256, (MF, n1), dtype=torch.uint8, device=dev)
        sc = a[:, n1:].view(torch.bfloat16)                       # mx (n2/2) then mn (n2/2)
        sc[:, :n2 // 2] = (torch.rand(MF, n2 // 2, device=dev) * 0.5 + 0.5).to(torch.bfloat16)
        sc[:, n2 // 2:] = -(torch.rand(MF, n2 // 2, device=dev) * 0.5 + 0.5).to(torch.bfloat16)
        setattr(L, nm, a)
    L.wk = torch.randn(MF, NKV, 2 * G, D, device=dev).to(torch.bfloat16); L.wv = torch.randn(MF, NKV, 2 * G, D, device=dev).to(torch.bfloat16)
    meta = torch.tensor([w, w, T], dtype=torch.int32, device=dev).repeat(MF, 1)
    lens = torch.full((MF,), ctx, dtype=torch.long, device=dev); done = torch.full((MF,), max(0, ((ctx - G) // G) * G), dtype=torch.long, device=dev)
    q = torch.randn(MF, HH, D, device=dev)
    return L, meta, done, lens, q


def tm(f, n=5):
    f(); torch.cuda.synchronize(); s = torch.cuda.Event(True); e = torch.cuda.Event(True); s.record()
    for _ in range(n): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n


out = []
for MF, ctx, w in [(512, 1024, 2), (512, 4096, 2), (512, 8192, 2), (512, 8192, 4), (256, 8192, 3), (128, 16384, 2)]:
    T = ((ctx + 2 * G + 1023) // 1024) * 1024
    L, meta, done, lens, q = make(MF, T, ctx, w)
    EF.SPLIT = 1024; nsp = (T + 1023) // 1024
    ref = EJ.attend_arena_j(q, L, meta, done, lens, 0.0625, nsp)
    rj = tm(lambda: EJ.attend_arena_j(q, L, meta, done, lens, 0.0625, nsp))
    row = dict(MF=MF, ctx=ctx, w=w, T=T, j_ms=rj, var={})
    for spl, nw, bt, vec in itertools.product((1024, 256), (4, 8), (32, 64), (0, 1)):
        EF.SPLIT = spl; ET.NW = nw; ET.BT = bt; ET.VEC = bool(vec); nsp = (T + spl - 1) // spl
        try:
            o = ET.attend_arena_t(q, L, meta, done, lens, 0.0625, nsp)
            ms = tm(lambda: ET.attend_arena_t(q, L, meta, done, lens, 0.0625, nsp))
            row['var'][f'S{spl}_W{nw}_B{bt}_V{vec}'] = dict(ms=round(ms, 3), max_abs=float((o - ref).abs().max()), rel=float((o - ref).norm() / ref.norm()))
        except Exception as ex:   # noqa: BLE001
            row['var'][f'S{spl}_W{nw}_B{bt}_V{vec}'] = dict(err=repr(ex)[:200])
    EF.SPLIT = 1024
    best = min((v['ms'], k) for k, v in row['var'].items() if 'ms' in v)
    print(MF, ctx, w, 'j', round(rj, 3), 'best', best, row['var'][best[1]], 'S1024_W8_B32_V0', row['var']['S1024_W8_B32_V0'], flush=True)
    out.append(row); del L, q; torch.cuda.empty_cache()
json.dump(out, open(sys.argv[1], 'w'), indent=1)
