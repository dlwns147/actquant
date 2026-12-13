"""E-0111 exec_1: progressive kernel vs the ACCEPTED fixed-width kernel (vllm98 _kvq, E-0098 exec_17 oracle-certified) on identical inputs:
prefill of 3 rows at a width each stage can hold (8 / 4 / 2 via thresholds 0) must be bitwise equal; and both vs fq_reference (diagnostic)."""
import os, torch
os.environ.setdefault('E111_PK', '{}')
import vllm111 as V
dev = 'cuda'; G = 128; D = 256; NKV = 4; BS = 16; P = [700, 1500, 2600]; NR = 3; nb = 3000 // BS
g = torch.Generator().manual_seed(1)
bt = torch.randperm(NR * nb, generator=g).view(NR, nb).to(torch.int32).to(dev)
kv0 = (torch.randn(2, NR * nb, BS, NKV, D, generator=g) * 2 + torch.randn(1, 1, 1, 1, D, generator=g) * 3).to(torch.bfloat16).to(dev)
qsl = torch.tensor([0, 700, 2200, 4800], dtype=torch.int32, device=dev); sl = torch.tensor(P, dtype=torch.int32, device=dev)
nr = torch.tensor([NR], dtype=torch.int32, device=dev); ok = True
for b in (8, 4, 2):
    A = kv0.clone(); Bc = kv0.clone(); cnt = torch.zeros(3, dtype=torch.int64, device=dev)
    K, Vv = A[0], A[1]
    V._kvq[(NR, NKV)](K, Vv, bt, qsl, sl, nr, bt.stride(0), BS, K.stride(0), K.stride(1), K.stride(2), Vv.stride(0), Vv.stride(1), Vv.stride(2), cnt,
                      MODE=1, BITS=b, G=G, D=D, num_warps=8, enable_fp_fusion=False)
    K, Vv = Bc[0], Bc[1]; st = {8: (0, 10**9, 10**9), 4: (0, 0, 10**9), 2: (0, 0, 0)}[b]
    V._kvq_prog[(NR, NKV)](K, Vv, bt, qsl, sl, nr, bt.stride(0), BS, K.stride(0), K.stride(1), K.stride(2), Vv.stride(0), Vv.stride(1), Vv.stride(2), cnt,
                           st[0], st[1], st[2], 8, 4, 2, MODE=1, G=G, D=D, num_warps=8, enable_fp_fusion=False)
    d = int((A.view(torch.int16) != Bc.view(torch.int16)).sum()); dr = int((A.view(torch.int16) != kv0.view(torch.int16)).sum())
    # reference on row 2 group 0, head 0
    t = torch.arange(0, G, device=dev); blk = bt[2, t // BS].long(); off = (t % BS).long()
    kr = V.fq_reference(kv0[0][blk, off][:, 0, :], b, True); vr = V.fq_reference(kv0[1][blk, off][:, 0, :], b, False)
    ek = int((kr.view(torch.int16) != A[0][blk, off][:, 0, :].view(torch.int16)).sum()); ev = int((vr.view(torch.int16) != A[1][blk, off][:, 0, :].view(torch.int16)).sum())
    print(f'[test111k2] bits {b}: prog vs accepted kernel differing elements {d} (elements changed by coding {dr}); accepted kernel vs fq_reference on one group: K {ek} V {ev} of {G * D}')
    ok = ok and d == 0 and dr > 0
print('[test111k2]', 'PASS' if ok else 'FAIL')
