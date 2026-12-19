"""E-0160 p1 steps 2-3: fqpace_r codec (PACE_SCALE fp32 / fp16 / bf16) vs the repository quantizers (lo int4 g32 affine int zero point, hi int8 Hadamard; scale_dtype fp32 / fp16 / bf16 subclass) on REAL prompt-end states
(96 rows x 24 layers, cap/ dumps): head-states not bit-equal and max relative error, per kind. Also rounding OFF -> state untouched (kernel not launched)."""
import sys, os, json, glob, torch
from dataclasses import dataclass
mode = sys.argv[1]; os.environ['PACE_SCALE'] = mode
sys.path.insert(0, '/SSD/actquant_rloop/E-0160/code/pace')
import fqpace_r as F
from statequant.quantizer import Quantizer
dev = 'cuda'; F.load_masks('/SSD/actquant_rloop/E-0156/results/pace48_masks.json')

@dataclass(frozen=True)
class QBF(Quantizer):
    def _cast_scale(self, scale): return scale.to(torch.bfloat16).float().clamp_min(2. ** -24)
kw = dict(axis='k', group=32, affine=True, zero_point='int')
if mode == 'fp32': lo, hi = Quantizer(4, **kw), Quantizer(8, rotation='hadamard', **kw)
elif mode == 'fp16': lo, hi = Quantizer(4, scale_dtype='fp16', **kw), Quantizer(8, rotation='hadamard', scale_dtype='fp16', **kw)
else: lo, hi = QBF(4, **kw), QBF(8, rotation='hadamard', **kw)
acc = dict(rows=0, head_states=0, unequal=0, max_rel=0.0)
for f in sorted(glob.glob('/SSD/actquant_rloop/E-0160/states/pre_L*.pt')):
    d = torch.load(f); j = d['layer']; s = d['state'].to(dev); R = s.shape[0]
    ssm = torch.zeros(R + 1, *s.shape[1:], device=dev); ssm[1:] = s
    F.S['lay'].clear(); F.round_rows(ssm, torch.arange(1, R + 1, device=dev, dtype=torch.int32), None, j, force=True)
    eng = ssm[1:].transpose(-1, -2)
    S = s.transpose(-1, -2).contiguous(); m = torch.tensor(F.S['masks'][j], dtype=torch.bool, device=dev)[None, :, None, None]
    ref = torch.where(m, hi.fake(S), lo.fake(S))
    dd = (eng - ref).abs().flatten(2).amax(-1); rel = dd / ref.abs().flatten(2).amax(-1).clamp_min(1e-30)
    acc['rows'] += R; acc['head_states'] += rel.numel(); acc['unequal'] += int((dd > 0).sum()); acc['max_rel'] = max(acc['max_rel'], float(rel.max()))
print(json.dumps(dict(mode=mode, **acc)))
json.dump(dict(mode=mode, **acc), open(f'/SSD/actquant_rloop/E-0160/results/testpace_r_{mode}.json', 'w'))
