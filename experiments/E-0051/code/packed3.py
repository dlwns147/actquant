"""E-0051 (D-038): 3-bit KIVI packing after HQQ's pack_3bit_32 / unpack_3bit_32 (hqq/core/bitpack.py: 10 3-bit codes per
int32 at shifts 27, 24, ..., 0; 2 spare bits) and the wrappers of csrc/packed3.cu (packed-decode kernels, fp32 logits).

Packing is along the head dim D for both K and V (see csrc/packed3.cu): codes (..., D) -> words (..., W), W = ceil(D / 10),
channel d = k * W + r in word r at shift 27 - 3 k == hqq pack_3bit_32 applied to the codes with D as dim 0.
KIVI's quantisation groups are unchanged (K: gk tokens per channel; V: gv channels per token).
"""
import os

import torch

_EXT = None


def nwords(D):
    return (D + 9) // 10


def pack3(codes: torch.Tensor) -> torch.Tensor:
    """codes (..., D) int (0..7) -> int32 (..., W): word r = sum_k codes[..., k W + r] << (27 - 3 k)."""
    D = codes.shape[-1]
    W = nwords(D)
    c = codes.to(torch.int32)
    if 10 * W != D:
        c = torch.nn.functional.pad(c, (0, 10 * W - D))
    c = c.view(*c.shape[:-1], 10, W)
    sh = (27 - 3 * torch.arange(10, device=c.device, dtype=torch.int32)).view(10, 1)
    return (c << sh).sum(-2, dtype=torch.int32)  # disjoint bit fields: sum == bitwise or


def unpack3(words: torch.Tensor, D: int) -> torch.Tensor:
    """int32 (..., W) -> int32 codes (..., D)."""
    W = words.shape[-1]
    assert W == nwords(D)
    sh = (27 - 3 * torch.arange(10, device=words.device, dtype=torch.int32)).view(10, 1)
    c = (words.unsqueeze(-2) >> sh) & 7  # (..., 10, W)
    return c.reshape(*words.shape[:-1], 10 * W)[..., :D]


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        maj, mi = torch.cuda.get_device_capability()
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', f'{maj}.{mi}')
        tag = os.environ['TORCH_CUDA_ARCH_LIST'].replace(' ', '_').replace(';', '_').replace('.', '')
        root = os.environ.get('E51_PACKED3_BUILD', os.path.join(os.path.expanduser('~'), '.cache', 'e51_packed3'))
        bdir = os.path.join(root, f'sm{tag}_torch{torch.__version__.split("+")[0]}')
        os.makedirs(bdir, exist_ok=True)
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csrc', 'packed3.cu')
        _EXT = load(name='e51_packed3', sources=[src], build_directory=bdir, verbose=False,
                    extra_cuda_cflags=['-O3', '-std=c++17', '--expt-relaxed-constexpr'], extra_cflags=['-O3'])
    return _EXT


_NSM = {}


def _num_sms(dev):
    if dev not in _NSM:
        _NSM[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    return _NSM[dev]


def qk_logits(q, kq, ks, km, group_size, scale):
    """q (B, nh, D); kq (B, nkv, T, W) int32; ks / km (B, nkv, D, T/gk) -> fp32 (B, nh, T) = scale * q.K"""
    B, nh, D = q.shape
    nkv, T, W = kq.shape[1], kq.shape[2], kq.shape[3]
    out = ext().qk3(q.float().reshape(B * nh, D).contiguous(), kq.reshape(B * nkv, T, W).contiguous(),
                    ks.reshape(B * nkv, D, ks.shape[-1]).contiguous(), km.reshape(B * nkv, D, km.shape[-1]).contiguous(),
                    int(group_size), float(scale))
    return out.view(B, nh, T)


def pv_out(p, vq, vs, vm, group_size):
    """p (B, nh, T) fp32 (a last-dim slice is fine); vq (B, nkv, T, W) int32; vs / vm (B, nkv, T, D/gv) -> fp32 (B, nh, D)"""
    B, nh, T = p.shape
    nkv, W = vq.shape[1], vq.shape[-1]
    p2 = p.reshape(B * nh, T) if p.stride(-1) == 1 else p.contiguous().reshape(B * nh, T)
    if p2.stride(-1) != 1:
        p2 = p2.contiguous()
    tl = 256 // W
    blocks_per_kv = max(1, (4 * _num_sms(p.device)) // max(1, B * nkv))
    nsplit = max(1, min(blocks_per_kv, (T + 4 * tl - 1) // (4 * tl)))
    part = ext().pv3(p2, vq.reshape(B * nkv, T, W).contiguous(), vs.reshape(B * nkv, T, vs.shape[-1]).contiguous(),
                     vm.reshape(B * nkv, T, vm.shape[-1]).contiguous(), int(group_size), int(nsplit))
    return (part[0] if part.shape[0] == 1 else part.sum(0)).view(B, nh, -1)


# torch references of the two kernels (CPU unit test; same dequantised values, fp32 products)
def qk_ref(q, kq, ks, km, group_size, scale):
    B, nh, D = q.shape
    nkv = kq.shape[1]
    c = unpack3(kq, D).transpose(2, 3)  # (B, nkv, D, T)
    Tt = c.shape[-1]
    k = deq(c, ks, km, group_size)  # (B, nkv, D, T)
    return (torch.matmul(q.float().view(B, nkv, nh // nkv, D), k.float()) * scale).view(B, nh, Tt)


def pv_ref(p, vq, vs, vm, group_size):
    B, nh, T = p.shape
    nkv = vq.shape[1]
    D = vs.shape[-1] * group_size
    v = deq(unpack3(vq, D), vs, vm, group_size)  # (B, nkv, T, D)
    return torch.matmul(p.reshape(B, nkv, nh // nkv, T), v.float()).view(B, nh, D)


def deq(codes, scale, mn, group_size):
    """codes (..., N) int, groups of group_size along the last dim; scale / mn (..., N / group_size) -> mn.dtype, with the
    kernels' (and fake_quant's) arithmetic rnd(rnd(code * scale) + mn)."""
    sh = codes.shape
    ng = sh[-1] // group_size
    c = codes.to(mn.dtype).view(*sh[:-1], ng, group_size)
    return (c * scale.unsqueeze(-1) + mn.unsqueeze(-1)).view(sh)
