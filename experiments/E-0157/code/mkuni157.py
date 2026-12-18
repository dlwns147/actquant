"""container: uniform-width plan files from the DB7 plan (weights kept, every head width w). usage: mkuni157.py <out dir>"""
import torch, sys, copy, os
d = torch.load('/SSD/actquant_rloop/E-0128/p52/conv/plan_DB7.pt', map_location='cpu')
for w in (2, 3, 4, 6, 8):
    e = copy.deepcopy(d)
    for k in e['plan']: e['plan'][k] = (torch.full_like(e['plan'][k][0], w), e['plan'][k][1])
    torch.save(e, f'{sys.argv[1]}/plan_U{w}.pt')
print('ok', sorted(os.listdir(sys.argv[1])))
