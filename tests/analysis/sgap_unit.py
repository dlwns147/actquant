# 11-27 unit check: utils.loss.SurprisalGap == mean(kl_qp + dH) as multi_metric.py stores them (q = compressed, p = teacher)
import sys; sys.path.insert(0, "."); import torch; from utils.loss import SurprisalGap
torch.manual_seed(0); q, p = torch.randn(64, 1000) * 2, torch.randn(64, 1000) * 2
lq, lp = q.log_softmax(-1), p.log_softmax(-1); kl = (lq.exp() * (lq - lp)).sum(-1); dH = -(lq.exp() * lq).sum(-1) + (lp.exp() * lp).sum(-1)
a, b = float(SurprisalGap()(q, p)), float((kl + dH).mean()); print(f'SurprisalGap {a:.6f} vs kl_qp + dH {b:.6f} -> {"OK" if abs(a - b) < 1e-4 else "MISMATCH"}')
