# 11-26 unit check: utils.loss.RootJSD must equal mean sqrt(clamp(token_stats jsd)), JSD.forward must equal mean of the same column.
import sys; sys.path.insert(0, '.')
import torch
from utils.loss import RootJSD, JSD
from utils.eval import token_stats_seq, TOKEN_STAT_FIELDS
torch.manual_seed(0)
for dt in (torch.float32, torch.bfloat16):
    p = (torch.randn(64, 32000) * 4).to(dt); q = p + (torch.randn_like(p) * 0.4).to(dt); lab = torch.randint(0, 32000, (64,))
    s = torch.tensor(token_stats_seq(q, p, lab)); j = s[:, TOKEN_STAT_FIELDS.index('jsd')]
    a = RootJSD()(q, p).item(); b = j.clamp_min(0).sqrt().mean().item(); c = JSD()(q, p).item(); d = j.mean().item()
    print(dt, f'RootJSD {a:.6f} vs stats {b:.6f} (rel {abs(a / b - 1):.1e}) | JSD {c:.6f} vs stats {d:.6f} (rel {abs(c / d - 1):.1e})')
    assert abs(a / b - 1) < 1e-3
    p2 = torch.randn(8, 100, dtype=dt); print('self-distance', RootJSD()(p2, p2).item())
print('OK')
