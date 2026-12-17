"""pt -> npz (container): python topt138.py <in.pt> <out.npz>"""
import sys, torch, numpy as np
o = torch.load(sys.argv[1], weights_only=False)
np.savez(sys.argv[2], cost=o['cost'].double().numpy(), cost_a=o['cost_a'].double().numpy(), cost_b=o['cost_b'].double().numpy(), cost64=o['cost64'].double().numpy(),
         tau=o['tau'].double().numpy(), mean_logdecay=o['mean_logdecay'].double().numpy(), widths=np.array(o['widths']), n_items=np.array(o['n_items']),
         seq_loss=np.array([s['loss'] for s in o['seq_stats']]), n_tok=np.array(o['n_tok']), wall_s=o['wall_s'], peak=o['peak_mem_GiB'])
print(sys.argv[1], o['cost'].shape, o['wall_s'])
