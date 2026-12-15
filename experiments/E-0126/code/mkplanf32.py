"""plan_F32.pt = plan_S20.pt with every head width 32 (fp32 state arm for the p10 oracle). usage: python mkplanf32.py <plan_S20.pt> <out>"""
import sys, torch
p = torch.load(sys.argv[1], map_location='cpu')
p['plan'] = {l: (torch.full_like(b, 32), w) for l, (b, w) in p['plan'].items()}
torch.save(p, sys.argv[2]); print('ok', len(p['plan']))
