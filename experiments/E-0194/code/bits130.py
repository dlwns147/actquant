"""bits130.py (container): widths of step 130's plans -> E-0194/bits130.npz (the host has no torch)"""
import numpy as np,torch
A='/SSD/actquant_rloop/';P=dict(HX='E-0183/plans/HX1017.pt',DB7='E-0189/plans/DB7.pt',**{k:f'E-0194/{k}.pt' for k in('A2','E32','W32','W16b','P32','V32','I7','G7','V7','O7','C7','D32')})
b=lambda f:(lambda y:np.stack([np.asarray(y[j][0]) for j in sorted(y)]).astype(int).ravel())(torch.load(A+f,map_location='cpu',weights_only=False)['plan'])
np.savez(A+'E-0194/bits130.npz',**{k:b(f) for k,f in P.items()});print('ok')
