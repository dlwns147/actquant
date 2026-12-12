"""E-0098 exec_15 debug: v1 (_step_s, whole tile) vs v4 (_p1 + _p2, column blocks) on the same synthetic inputs, per head-width mix
and queue length; reports max |o| difference and stored-byte differences (codes, aux, queue). usage: bench16.py <out.json> [R=8]"""
import json, sys
import torch
import gdn98k as GK
import state98f as SF

out = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 8
dev = 'cuda'; H, HK, K, V, M = 32, 16, 128, 128, 8
res = []
import os
os.makedirs(os.path.dirname(out), exist_ok=True)
for name, bl in (('all6', [6] * 32), ('all8', [8] * 32), ('all4', [4] * 32), ('all2', [2] * 32), ('plan_l0', [6, 2, 8, 8, 2, 8, 4, 6, 8, 8, 16, 16, 2, 2, 6, 8, 8, 16, 16, 16, 2, 2, 8, 8, 2, 2, 8, 8, 6, 8, 2, 2])):
    for MM in (0, 8):
        torch.manual_seed(0)
        L = SF.Layout(torch.tensor(bl), torch.rand(H, K) + 0.5, dev)
        codes = torch.randint(0, 256, (R, L.NB), dtype=torch.uint8, device=dev)
        aux = (torch.rand(R, L.NA, device=dev) * 0.5 + 0.05).half()
        qp = torch.randint(0, 100, (R, M, H, K), dtype=torch.uint8, device=dev); qps = torch.rand(R, M, H, device=dev) * 1e-3
        qv = torch.randint(0, 100, (R, M, H, V), dtype=torch.uint8, device=dev); qvs = torch.rand(R, M, H, device=dev) * 1e-3
        q = torch.randn(R * HK, K, device=dev).bfloat16(); k = torch.randn(R * HK, K, device=dev).bfloat16(); v = torch.randn(R * H, V, device=dev).bfloat16()
        g = -torch.rand(R * H, device=dev); beta = torch.rand(R * H, device=dev).bfloat16()
        outs = []
        for ker in (1, 4):
            c_, a_ = codes.clone(), aux.clone(); qq = [t.clone() for t in (qp, qps, qv, qvs)] if MM else [c_] * 4
            o_ = torch.zeros(R * H, V, device=dev, dtype=torch.bfloat16); X = torch.zeros(R * H, K, V, device=dev)
            if ker == 1:
                for nw in (16, 8, 4):
                    try:
                        GK._step_s[(R * H,)](q, k, v, g, beta, o_, L.meta, L.w, c_, a_, L.NB, L.NA, *qq, o_, o_, o_, o_, K ** -0.5,
                                             H=H, HK=HK, REP=H // HK, K=K, V=V, M=MM, L2=True, CHECK=False, num_warps=nw, enable_fp_fusion=False); break
                    except Exception as ex:   # noqa: BLE001  (sm_120 shared-memory limit at some num_warps)
                        print('v1 nw', nw, repr(ex)[:120], flush=True)
            else:
                PS = torch.zeros(R * H, 4, K, device=dev); QN = torch.zeros(R * H, M, K, dtype=torch.uint8, device=dev); QNS = torch.zeros(R * H, M, device=dev)
                GK._p1[(R * H, 4)](q, k, v, g, beta, o_, L.meta, c_, a_, L.NB, L.NA, *qq, X, PS, QN, QNS, o_, o_, o_, K ** -0.5,
                                   H=H, HK=HK, REP=H // HK, K=K, V=V, M=MM, L2=True, CHECK=False, CB=32, num_warps=4, enable_fp_fusion=False)
                GK._p2[(R * H, 4)](k, v, beta, L.meta, L.w, c_, a_, L.NB, L.NA, *qq, X, PS, QN, QNS,
                                   H=H, HK=HK, REP=H // HK, K=K, V=V, M=MM, L2=True, CB=32, num_warps=4, enable_fp_fusion=False)
            torch.cuda.synchronize()
            outs.append([o_.float(), c_, a_.float()] + (qq if MM else []))
        a, b = outs
        r = dict(heads=name, M=MM, o_max_abs=float((a[0] - b[0]).abs().max()), o_ref_max=float(a[0].abs().max()),
                 codes_differ=int((a[1] != b[1]).sum()), aux_differ=int((a[2] != b[2]).sum()), aux_max_abs=float((a[2] - b[2]).abs().max()),
                 queue_differ=[int((x != y).sum()) for x, y in zip(a[3:], b[3:])])
        o_d = (a[0] - b[0]).abs().view(R, H, V)
        r['o_rows_heads_cols'] = [int(x) for x in (o_d.amax((1, 2)) > 1e-3).nonzero().flatten()[:4]], [int(x) for x in (o_d.amax((0, 2)) > 1e-3).nonzero().flatten()[:8]], [int(x) for x in (o_d.amax((0, 1)) > 1e-3).nonzero().flatten()[:40]]
        res.append(r); print(json.dumps(r), flush=True)
json.dump(res, open(out, 'w'), indent=1)
