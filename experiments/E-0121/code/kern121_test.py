"""E-0121 p1 known-answer (CPU, TRITON_INTERPRET=1): the new mixed-KV kernels against the existing ones on a fake paged cache (Triton layout
[nb, h, bs, 2d]).
  (i)  _kvq_mix with every unit at b == vllm111._kvq BITS = b (prefill MODE 1 on a 700-token prompt, then decode MODE 0 steps 700..1100), bitwise;
  (ii) _regroup_mix with every unit at b == vllm113._regroup at qmax 2^b - 1, bitwise;
  (iii) a mixed map: every (head, K/V) group equals vllm111.fq_reference at its own width (K per channel over 128 tokens, V per token per 128
       channels), and every other unit's bytes are untouched by a unit's coding.
usage: TRITON_INTERPRET=1 python kern121_test.py"""
import os, random
os.environ.setdefault('TRITON_INTERPRET', '1')
import torch
import vllm111 as V
import vllm113 as E113
import vllm121 as M
import triton, triton.language as tl
if os.environ.get('TRITON_INTERPRET') == '1':
    # the interpreter has no libdevice div_rn / rint: give BOTH the old and the new kernels the same stand-ins (tl.div_rn; round-half-even from
    # floor), so this CPU test checks indexing / group rule / width selection; the arithmetic lines themselves are textually identical.
    @triton.jit
    def _rint(x):
        r = tl.floor(x + 0.5)
        return tl.where((r - x == 0.5) & (tl.floor(r * 0.5) * 2.0 != r), r - 1.0, r)
    @triton.jit
    def _div(a, b):
        return a / b
    class _L: pass
    L_ = _L(); L_.div_rn = _div; L_.rint = _rint
    V.libdevice = L_; M.libdevice = L_
    _fq_ref = V.fq_reference
    def _ref(x, bits, dim_tokens):                 # torch.round is also half-even: same rounding as _rint
        return _fq_ref(x, bits, dim_tokens)
    V.fq_reference = _ref
torch.manual_seed(0); random.seed(0)
NB, H, BS, D, G = 24, 4, 64, 256, 128
def cache(): return (torch.randn(NB, H, BS, 2 * D) * 3).to(torch.bfloat16)
bt = torch.randperm(NB).to(torch.int32)[None]                          # one row, scattered blocks
def views(c): return V.kv_views(None, c, H, D)
def run_std(c, bits, mode, e, ql):
    K, Vv = views(c); qsl = torch.tensor([0, ql], dtype=torch.int32); sl = torch.tensor([e], dtype=torch.int32); nr = torch.tensor([1], dtype=torch.int32); cnt = torch.zeros(3, dtype=torch.int64)
    V._kvq[(1, H)](K, Vv, bt, qsl, sl, nr, bt.stride(0), K.shape[1], K.stride(0), K.stride(1), K.stride(2), Vv.stride(0), Vv.stride(1), Vv.stride(2), cnt, MODE=mode, BITS=bits, G=G, D=D)
def run_mix(c, qm, mode, e, ql):
    K, Vv = views(c); qsl = torch.tensor([0, ql], dtype=torch.int32); sl = torch.tensor([e], dtype=torch.int32); nr = torch.tensor([1], dtype=torch.int32); cnt = torch.zeros(3, dtype=torch.int64)
    M._kvq_mix[(1, H)](K, Vv, bt, qsl, sl, nr, bt.stride(0), K.shape[1], K.stride(0), K.stride(1), K.stride(2), Vv.stride(0), Vv.stride(1), Vv.stride(2), cnt, qm, MODE=mode, G=G, D=D)
res = {}
for b in (4, 3, 2):
    c1 = cache(); c2 = c1.clone(); qm = torch.full((H, 2), 2.0 ** b - 1)
    run_std(c1, b, 1, 700, 700); run_mix(c2, qm, 1, 700, 700)
    ok = torch.equal(c1, c2)
    for s in range(700, 1100):                                            # decode: position s, seq len s + 1
        run_std(c1, b, 0, s + 1, 1); run_mix(c2, qm, 0, s + 1, 1)
    ok2 = torch.equal(c1, c2)
    K, Vv = views(c1); K2, V2 = views(c2)
    E113._regroup[(H,)](K, Vv, bt, 0, 2, 7, bt.stride(0), K.shape[1], K.stride(0), K.stride(1), K.stride(2), Vv.stride(0), Vv.stride(1), Vv.stride(2), 2.0 ** b - 1, G=G, D=D)
    M._regroup_mix[(H,)](K2, V2, bt, 0, 2, 7, bt.stride(0), K2.shape[1], K2.stride(0), K2.stride(1), K2.stride(2), V2.stride(0), V2.stride(1), V2.stride(2), qm, G=G, D=D)
    res[f'K{b}'] = dict(prefill_equal=ok, decode_equal=ok2, regroup_equal=torch.equal(c1, c2))
# (iii) mixed map
W = [[random.choice([2, 3, 4]) for _ in range(2)] for _ in range(H)]
qm = torch.tensor([[2.0 ** w - 1 for w in h] for h in W])
c0 = cache(); c = c0.clone(); run_mix(c, qm, 1, 700, 700)                # groups 0..3 coded ((g + 2) 128 <= 699)
K0, V0 = views(c0); K, Vv = views(c)
pos = torch.arange(0, 1536); blk = bt[0, pos // BS].long(); off = pos % BS
bad = 0; untouched = True; wrongw = 0
# interpreter bf16 casts are not round-to-nearest (it emulates bf16), so a group is accepted when it is within 1 bf16 ulp (2^-7 relative)
# of fq_reference at its PLANNED width and NOT within that of the other two widths (the width selection is what this checks)
near = lambda r, x: bool(((r.float() - x.float()).abs() <= r.float().abs() * 2 ** -7 + 1e-6).all())
for h in range(H):
    k0 = K0[blk, off, h]; v0 = V0[blk, off, h]; k = K[blk, off, h]; v = Vv[blk, off, h]
    for g in range(4):
        sl_ = slice(g * G, (g + 1) * G)
        for x0, x, w, dt in ((k0, k, W[h][0], True), (v0, v, W[h][1], False)):
            bad += int(not near(V.fq_reference(x0[sl_], w, dt), x[sl_]))
            wrongw += sum(int(near(V.fq_reference(x0[sl_], w2, dt), x[sl_])) for w2 in (2, 3, 4) if w2 != w)
    untouched &= torch.equal(k0[4 * G:], k[4 * G:]) and torch.equal(v0[4 * G:], v[4 * G:])
res['mixed'] = dict(W=W, groups_off_planned_width=bad, groups_matching_another_width=wrongw, groups_checked=H * 4 * 2, uncoded_untouched=bool(untouched))
print(res)
assert all(all(v.values()) for k, v in res.items() if k != 'mixed') and bad == 0 and wrongw == 0 and untouched
print('KERNEL KNOWN-ANSWER PASS')
