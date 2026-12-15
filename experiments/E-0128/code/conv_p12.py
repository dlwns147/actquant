"""p12: bits_*.npy -> GGA-format plan_*.pt (as mkplans136p2.save). run in aqrl_main: python3 conv_p12.py <dir with bits_*.npy> """
import sys, glob, numpy as np, torch, os
C = torch.load('/SSD/actquant_rloop/E-0118/calib118.pt', map_location='cpu', weights_only=False); names = C['names']
for f in sorted(glob.glob(sys.argv[1] + '/bits_*.npy')):
    bits = np.load(f); plan = {}; off = 0
    for nm, H in zip(names, C['H']): plan[nm] = (torch.tensor(bits[off:off + H]), C['w'][nm]); off += H
    assert off == len(bits)
    o = f.replace('bits_', 'plan_').replace('.npy', '.pt')
    torch.save({'class': 'GGA', 'bits': 4, 'group': C['group'], 'pivots': int((bits == 16).sum()), 'candidates': [int(x) for x in C['widths']], 'plan': plan}, o); print(o)
