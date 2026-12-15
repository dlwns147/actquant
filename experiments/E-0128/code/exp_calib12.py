import torch, numpy as np
C = torch.load('/SSD/actquant_rloop/E-0118/calib118.pt', map_location='cpu', weights_only=False)
np.savez('/tmp/calib118_cost.npz', cost=C['cost'].numpy(), widths=np.array(C['widths']), H=np.array(C['H']), names=np.array(C['names']))
print(C['group'], list(C['w'].items())[:2] if hasattr(C['w'],'items') else type(C['w']))
