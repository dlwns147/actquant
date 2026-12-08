# 11-30 unit check of model/head_bits.py v2 (CPU): broadcast per-head bits == per-head slices == int path for equal bits; with and without KV rotation
import sys, torch; sys.path.insert(0, ".")
from model.kv_rotation import enable_kv_rotation
from quant.kivi_utils import new_pack as np_
from model.head_bits import fake_quant_heads, _orig
torch.manual_seed(0)
for rot in (False, True):
    if rot: enable_kv_rotation(parts='kv')
    for along, x in (('channel', torch.randn(1, 8, 256, 128, dtype=torch.bfloat16)), ('token', torch.randn(1, 8, 256, 128, dtype=torch.bfloat16))):
        b = [2, 4, 2, 4, 4, 2, 4, 2]
        a = fake_quant_heads(x, 128, b, along); s = torch.cat([_orig(x[:, h:h + 1].contiguous(), 128, b[h], along) for h in range(8)], 1)
        bt = torch.tensor([3.] * 8, dtype=x.dtype).view(1, -1, 1, 1, 1); e1 = _orig(x, 128, bt, along); e2 = _orig(x, 128, 3, along)
        print(f'rot {rot} {along}: mixed broadcast vs slices max |d| {float((a - s).abs().max()):.2e} | equal-bits tensor vs int max |d| {float((e1 - e2).abs().max()):.2e} | 2-bit heads coarser: {float((a[:, 0] - x[:, 0]).abs().mean()):.4f} vs 4-bit {float((a[:, 1] - x[:, 1]).abs().mean()):.4f}')
