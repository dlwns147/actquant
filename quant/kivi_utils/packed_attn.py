"""E-0048 (D-031): Python wrappers of csrc/packed_attn.cu (packed KIVI decode, fp32 logits, native cache layouts).

The extension is JIT-built on first use (torch.utils.cpp_extension.load) into $KIVI_PACKED_BUILD (default
~/.cache/kivi_packed_attn/<arch>); set TORCH_CUDA_ARCH_LIST (e.g. '8.9' for L40S, '12.0' for RTX PRO 6000) to choose
the target. Nothing here touches the old kivi_gemv extension (gemv.py / matmul.py keep working as before).
"""
import os

import torch

_EXT = None


def _arch_tag():
    if os.environ.get('TORCH_CUDA_ARCH_LIST'):
        return os.environ['TORCH_CUDA_ARCH_LIST'].replace(' ', '_').replace(';', '_').replace('.', '')
    maj, mi = torch.cuda.get_device_capability()
    os.environ['TORCH_CUDA_ARCH_LIST'] = f'{maj}.{mi}'
    return f'{maj}{mi}'


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        tag = _arch_tag()
        root = os.environ.get('KIVI_PACKED_BUILD', os.path.join(os.path.expanduser('~'), '.cache', 'kivi_packed_attn'))
        bdir = os.path.join(root, f'sm{tag}_torch{torch.__version__.split("+")[0]}')
        os.makedirs(bdir, exist_ok=True)
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csrc', 'packed_attn.cu')
        _EXT = load(name='kivi_packed_attn', sources=[src], build_directory=bdir, verbose=False,
                    extra_cuda_cflags=['-O3', '-std=c++17', '--expt-relaxed-constexpr'], extra_cflags=['-O3'])
    return _EXT


_NSM = {}


def _num_sms(dev):
    if dev not in _NSM:
        _NSM[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    return _NSM[dev]


def qk_logits(q, kq, ks, km, bits, group_size, scale):
    """q (B, nh, D) any float dtype; kq (B, nkv, D, T/pf) int32; ks / km (B, nkv, D, T/G) -> fp32 (B, nh, T) = scale * q.K"""
    B, nh, D = q.shape
    nkv = kq.shape[1]
    qf = q.float().reshape(B * nh, D).contiguous()
    out = ext().qk_packed(qf, kq.reshape(B * nkv, D, kq.shape[-1]).contiguous(),
                          ks.reshape(B * nkv, D, ks.shape[-1]).contiguous(),
                          km.reshape(B * nkv, D, km.shape[-1]).contiguous(), int(bits), int(group_size), float(scale))
    return out.view(B, nh, -1)


def pv_out(p, vq, vs, vm, bits, group_size):
    """p (B, nh, T) fp32 (a last-dim slice is fine); vq (B, nkv, T, D/pf) int32; vs / vm (B, nkv, T, D/G)
    -> fp32 (B, nh, D) = p @ dequant(V)"""
    B, nh, T = p.shape
    nkv, Dp = vq.shape[1], vq.shape[-1]
    p2 = p.reshape(B * nh, T) if p.stride(-1) == 1 else p.contiguous().reshape(B * nh, T)
    if p2.stride(-1) != 1:
        p2 = p2.contiguous()
    tl = 256 // Dp
    blocks_per_kv = max(1, (4 * _num_sms(p.device)) // max(1, B * nkv))
    nsplit = max(1, min(blocks_per_kv, (T + 4 * tl - 1) // (4 * tl)))
    part = ext().pv_packed(p2, vq.reshape(B * nkv, T, Dp).contiguous(), vs.reshape(B * nkv, T, vs.shape[-1]).contiguous(),
                           vm.reshape(B * nkv, T, vm.shape[-1]).contiguous(), int(bits), int(group_size), int(nsplit))
    return (part[0] if part.shape[0] == 1 else part.sum(0)).view(B, nh, -1)
