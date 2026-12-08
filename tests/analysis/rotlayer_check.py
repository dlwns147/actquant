# 11-30 unit check of model/kv_rotation.set_layer_rotation: per-layer plain / rotated dispatch inside each attention module's forward
import sys, torch
sys.path.insert(0, '.')
import model.kv_rotation as KR
KR.enable_kv_rotation(parts='kv'); import model.kivi_utils as KU
class Att(torch.nn.Module):
    def __init__(s, i): super().__init__(); s.layer_idx = i; s.o_proj = torch.nn.Linear(2, 2)
    def forward(s, x, along): return KU.fake_quant(x, 128, 2, along)
class M(torch.nn.Module):
    def __init__(s): super().__init__(); s.layers = torch.nn.ModuleList([Att(i) for i in range(3)])
m = M(); x = torch.randn(1, 2, 256, 128); P = KR._STATE['orig']; R = KR._rotated_fake_quant
KR.set_layer_rotation(m, {'k': [1, 0, 1], 'v': [0, 1, 1]})
for i, att in enumerate(m.layers):
    for along, t, flags in (('channel', 'k', [1, 0, 1]), ('token', 'v', [0, 1, 1])):
        y = att(x, along); ref = (R if flags[i] else P)(x, 128, 2, along); other = (P if flags[i] else R)(x, 128, 2, along)
        assert torch.equal(y, ref) and not torch.equal(y, other), (i, t)
assert KR._STATE['layer'] is None; assert torch.equal(KU.fake_quant(x, 128, 2, 'channel'), R(x, 128, 2, 'channel'))   # outside a layer: rotated
KR.set_layer_rotation(m, None)
for att in m.layers: assert torch.equal(att(x, 'channel'), R(x, 128, 2, 'channel'))
print('rotlayer_check ok: per-layer flags dispatch exactly; absent flags = all rotated')
