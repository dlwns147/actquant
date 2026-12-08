"""11-30 HEAD-GRANULAR KV PRECISION (a 4th search axis; PROJECT.md 11-30). KIVI fake quantisation is independent per KV head (K: groups
along tokens per head and channel; V: groups along channels per head and token), so giving each KV head its own bit width is exact:
quantise each head slice with its bits. enable() rebinds `fake_quant` in model.kivi_utils and model.KIVICache (both import it by name,
the one hook every KV quantisation path goes through, CLAUDE.md) to a wrapper that accepts bits as an int (unchanged) or a per-head
list. A layer whose kivi_config.k_bits[l] / v_bits[l] is a list of n_kv_heads ints then runs head-granular; ints run as before.
Packed (real-kernel) paths are not covered: fake-cache / quant_kv_output only, as every search measurement uses."""
import torch
from quant.kivi_utils import new_pack as _np

_orig = lambda *a_, **k_: _np.fake_quant(*a_, **k_)   # resolved at CALL time: the KV Hadamard rotation (model/kv_rotation.py) rebinds new_pack.fake_quant


def fake_quant_heads(inp, group_size, bits, along='channel', attention_mask=None):
    if isinstance(bits, (list, tuple)):
        # 11-30 v2: ONE call on the whole tensor with a per-head bits tensor broadcast over the 5-D group view (B, nh, ., ., .), so an
        # all-equal list runs the same kernels as the int path (v1 sliced heads: 9 / 650 RULER predictions moved in the identity control)
        assert inp.shape[1] == len(bits), f'per-head bits {len(bits)} vs {inp.shape[1]} KV heads'
        if len(set(int(b) for b in bits)) == 1: return _orig(inp, group_size, int(bits[0]), along, attention_mask=attention_mask)
        bt = torch.tensor([float(b) for b in bits], dtype=inp.dtype, device=inp.device).view(1, -1, 1, 1, 1)
        return _orig(inp, group_size, bt, along, attention_mask=attention_mask)
    return _orig(inp, group_size, bits, along, attention_mask=attention_mask)


def enable():
    import model.kivi_utils as ku, model.KIVICache as kc
    if ku.fake_quant is fake_quant_heads: return
    ku.fake_quant = fake_quant_heads; kc.fake_quant = fake_quant_heads


def self_test():
    x = torch.randn(1, 4, 256, 128)
    a = fake_quant_heads(x, 128, [3, 3, 3, 3], 'channel'); b = _orig(x, 128, 3, 'channel'); assert torch.allclose(a, b, atol=1e-6)
    a = fake_quant_heads(x, 128, [2, 4, 2, 4], 'token'); assert torch.allclose(a[:, 1:2], _orig(x[:, 1:2].contiguous(), 128, 4, 'token'), atol=1e-6)
    return True
