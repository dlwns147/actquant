"""q9_calib.py (step 155 C; inside the container): E-0128 calib152.py (not edited) on the ORIGINAL Qwen3.5-9B, as for the 4B (p52calib.sh): 32 x 2048 WikiText-2 train, seed 0, writeback adjoints, widths {2,3,4,6,8,16,32}.
load_dataset is answered from the arrow file of the same split (the cache is mounted read-only). Then: E-0194/q9/calib/{calib.pt, calib.npz} (w and cost as for the 4B) and uniform-width plan files plans/U{2,3,4,6,8,32}.pt (32 = fp32 state, the exact-state check)
= HX1017.pt with the widths replaced and the 9B's column weights w. A finished calib.pt is not computed again."""
import glob, os, runpy, sys
import numpy as np, torch
A = '/SSD/actquant_rloop'; Q = A + '/E-0194/q9'; C = A + '/work/rloop/experiments'
os.makedirs(Q + '/calib', exist_ok=True); os.makedirs(Q + '/plans', exist_ok=True)
out = Q + '/calib/calib.pt'
if not os.path.exists(out):
    import datasets
    F = sorted(glob.glob('/SSD/huggingface/datasets/wikitext/wikitext-2-raw-v1/0.0.0/*/wikitext-train*.arrow')); assert len(F) == 1, F

    def load_dataset(name, cfg=None, split=None, **k):
        assert (name, cfg, split) == ('wikitext', 'wikitext-2-raw-v1', 'train'); return datasets.Dataset.from_file(F[0])
    datasets.load_dataset = load_dataset
    sys.argv = ['calib152.py', '--model', '/SSD/huggingface/Qwen/Qwen3.5-9B', '--out', out + '.part']
    runpy.run_path(C + '/E-0128/code/calib152.py', run_name='__main__')
    os.replace(out + '.part', out)
o = torch.load(out, map_location='cpu', weights_only=False)
np.savez(Q + '/calib/calib.npz', cost=o['cost'].double().numpy(), widths=np.array(o['widths']), H=np.array(o['H']), names=np.array(o['names']))
P = torch.load(A + '/E-0183/plans/HX1017.pt', map_location='cpu', weights_only=False)
assert sorted(o['w']) == sorted(P['plan']) == list(range(24)) and P['group'] == o['group'], (sorted(o['w'])[:3], P['group'], o['group'])
for b in (2, 3, 4, 6, 8, 32):
    plan = {k: (torch.full_like(P['plan'][k][0], b), o['w'][k].to(P['plan'][k][1].dtype)) for k in P['plan']}
    assert all(plan[k][1].shape == P['plan'][k][1].shape for k in plan)
    torch.save(dict(P, plan=plan), f'{Q}/plans/U{b}.pt')
print('[q9calib] plans U2 U3 U4 U6 U8 U32;  w median', float(torch.stack([o['w'][k] for k in range(24)]).median()), ' mean cost by width', {b: float(o['cost'][:, i].mean()) for i, b in enumerate(o['widths'])})
