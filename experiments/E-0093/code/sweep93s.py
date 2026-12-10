"""E-0093 step 9: tile / warp sweep of engine93s._attn_s (one layer, 32 rows, ctx 16K, K2 V2 and K4 V4): ms, regs, spills."""
import json, sys, torch
sys.argv = [sys.argv[0], '--out', '/dev/null', '--ctx', '']
exec(open(__file__.replace('sweep93s.py', 'kunit93s.py')).read().split('res = dict(')[0])
out = []
for kb, vb in ((3, 3), (4, 2), (2, 4), (8, 3), (3, 8), (2, 2), (8, 2), (2, 8)):
    P = make(kb, vb); q = torch.randn(MF, 32, 128, device=dev).to(torch.bfloat16); qr = torch.randn(MF, 32, 128, device=dev)
    lnC = torch.full((MF,), 16384, device=dev, dtype=torch.int32); nch = TM // X.CH
    for bn in (32, 64, 128):
        for nw in (4, 8):
            for ns in (1,):
                try:
                    f = lambda: S.attn_decode_s(q, qr, lnC, P, 0, nch, num_warps=nw, num_stages=ns, bn=bn)
                    f(); k = S.LAST; torch.cuda.synchronize()
                    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
                    for _ in range(10): f()
                    e1.record(); torch.cuda.synchronize(); t = e0.elapsed_time(e1) / 10
                    r = dict(kb=kb, vb=vb, bn=bn, nw=nw, ns=ns, ms=t, regs=k.n_regs, spills=k.n_spills)
                except Exception as e:
                    r = dict(kb=kb, vb=vb, bn=bn, nw=nw, ns=ns, error=str(e)[:100])
                print(r, flush=True); out.append(r)
json.dump(out, open(sys.argv[0].replace('code/sweep93s.py', 'results/s9/sweep93s_pairs.json'), 'w'), indent=1)
