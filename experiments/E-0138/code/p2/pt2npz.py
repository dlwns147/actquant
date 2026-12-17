"""run in gs15 container: python pt2npz.py <in.pt> <out.npz>  (same fields p1 ana138.py reads from the .pt)"""
import sys, torch, numpy as np
o = torch.load(sys.argv[1]); np.savez(sys.argv[2], cost=o['cost'].numpy(), cost_a=o['cost_a'].numpy(), cost_b=o['cost_b'].numpy(), cost64=o['cost64'].numpy(), tau=o['tau'].numpy(), n_items=np.array(o['n_items']), widths=np.array(o['widths']))
