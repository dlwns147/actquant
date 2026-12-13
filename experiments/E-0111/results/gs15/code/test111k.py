"""E-0111 exec_1 codec oracle for the progressive-KV kernel (vllm111._kvq_prog), no model: a synthetic paged cache (FlashAttention layout
[2, nb, bs, h, d]) with 3 rows (prompt 300 / 1,000 / 2,600 tokens; random block tables) is driven through prefill (MODE 1) and decode steps
(MODE 0) to 6,000 tokens with thresholds T = [1,024, 2,048, 4,096] (bits 8 / 4 / 2). The reference (the accepted fixed-width group kernel vllm98._fq_group at constexpr width; test111k2 shows the
progressive kernel equals the accepted kernel bitwise at 8 / 4 / 2 b) applies the same schedule to its own copy: at prefill all groups
g < (e - 1) // 128 - 1 at stage(e)'s width; at a decode step crossing a threshold all groups g < s // 128 - 1 at the new width; else the due
group s / 128 - 2. Pass = the two caches bitwise equal after every phase, and the counters (groups coded / transitions) as expected."""
import os, sys, torch
os.environ.setdefault('E111_PK', '{}')
import vllm111 as V
dev = 'cuda'; G = 128; D = 256; NKV = 4; BS = 16
T = [1024, 2048, 4096]; B = [8, 4, 2]
def stage(L): return sum(L > t for t in T)
def bits(st): return [16] + B if False else [16, 8, 4, 2][st]
P = [300, 1000, 2600]; NR = len(P); END = 6000
nblk_row = (END + max(P)) // BS + 2      # rows step together: row r ends at END - min(P) + P[r]
g = torch.Generator().manual_seed(0)
perm = torch.randperm(NR * nblk_row, generator=g)
bt = perm.view(NR, nblk_row).to(torch.int32).to(dev)
kv = (torch.randn(2, NR * nblk_row, BS, NKV, D, generator=g) * 2 + torch.randn(1, 1, 1, 1, D, generator=g) * 3).to(torch.bfloat16).to(dev)
ref = kv.clone()
K, Vv = kv[0], kv[1]
def rows_view(c, r, t0, t1):           # -> [h, t, d] view tokens [t0, t1) of row r in cache c (copy)
    t = torch.arange(t0, t1, device=dev); blk = bt[r, t // BS].long(); off = (t % BS).long()
    return blk, off
import triton
from vllm111 import _fq_group
@triton.jit
def _ref1(Kc, Vc, BT, r, g, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, BITS: triton.language.constexpr, G: triton.language.constexpr, D: triton.language.constexpr):
    h = triton.language.program_id(0)
    rr = triton.language.program_id(1) * 0 + r          # r may arrive as a specialized constexpr int
    _fq_group(Kc, Vc, BT, rr, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, BITS, G, D)
RK, RV = ref[0], ref[1]
def ref_code(r, gidx, b):
    """reference arithmetic = the ACCEPTED fixed-width group kernel (vllm98._fq_group, E-0098 exec_17 oracle) at constexpr width b on the
    reference cache; only the schedule (which groups, when, at which width) is the test's own."""
    _ref1[(NKV,)](RK, RV, bt, r, gidx, bt.stride(0), BS, RK.stride(0), RK.stride(1), RK.stride(2), RV.stride(0), RV.stride(1), RV.stride(2),
                  BITS=b, G=G, D=D, num_warps=8, enable_fp_fusion=False)
cnt = torch.zeros(3, dtype=torch.int64, device=dev); nr = torch.tensor([NR], dtype=torch.int32, device=dev)
def launch(mode, qsl, sl):
    V._kvq_prog[(NR, NKV)](K, Vv, bt, qsl, sl, nr, bt.stride(0), BS, K.stride(0), K.stride(1), K.stride(2), Vv.stride(0), Vv.stride(1), Vv.stride(2),
                           cnt, T[0], T[1], T[2], B[0], B[1], B[2], MODE=mode, G=G, D=D, num_warps=8, enable_fp_fusion=False)
# prefill
qsl = torch.tensor([0] + list(torch.tensor(P).cumsum(0)), dtype=torch.int32, device=dev); sl = torch.tensor(P, dtype=torch.int32, device=dev)
launch(1, qsl, sl)
exp = [0, 0, 0]
for r, e in enumerate(P):
    st = stage(e)
    if st > 0:
        for gi in range((e - 1) // G - 1): ref_code(r, gi, bits(st)); exp[1] += 1
bad = []
def check(tag):
    d = int((kv.view(torch.int16) != ref.view(torch.int16)).sum())
    if d: bad.append((tag, d))
check('prefill')
pos = list(P)
qd = torch.arange(NR + 1, dtype=torch.int32, device=dev)
for step in range(END - min(P)):
    act = [p_ < END for p_ in pos]
    if not any(act): break
    sl = torch.tensor([p_ + 1 for p_ in pos], dtype=torch.int32, device=dev)
    launch(0, qd, sl)
    for r, s in enumerate(pos):
        e = s + 1; sn, so = stage(e), stage(s)
        if sn == 0: continue
        if sn != so and s >= 2 * G:
            for gi in range(s // G - 1): ref_code(r, gi, bits(sn))
            exp[2] += 1
        elif s % G == 0 and s >= 2 * G: ref_code(r, s // G - 2, bits(sn)); exp[0] += 1
    pos = [p_ + 1 for p_ in pos]
    if any(stage(p_) != stage(p_ - 1) for p_ in pos) or step % 500 == 0: check(f'step{step}')
check('end')
got = [int(c) for c in cnt.tolist()]
print('[test111k] counters got', got, 'expected', exp, 'bitwise mismatches', bad)
print('[test111k]', 'PASS' if not bad and got == exp else 'FAIL')
sys.exit(0 if not bad and got == exp else 1)
