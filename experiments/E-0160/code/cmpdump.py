"""E-0160 p1 step 2: prompt-end fp32 state of the same prompt, run whole vs cut every 256 tokens (rounding off): per GDN layer, max over heads of max|d| / max|ref|. Layers 0-2 precede the first
attention layer, so a difference there is the cut itself; later layers also see the attention path (K3 cache read in pieces vs in-flight keys)."""
import torch, glob, json, os, sys
A_, B_, OUTN = sys.argv[1], sys.argv[2], sys.argv[3]; LENS = sys.argv[4].split(',')
out = []
for f in sorted(glob.glob(f'/SSD/actquant_rloop/E-0160/{A_}/st_L*_n*.pt'), key=lambda x: (int(os.path.basename(x).split('_L')[1].split('_')[0]), x)):
    g = f.replace(A_, B_)
    if not os.path.exists(g) or not any(f.endswith(f'_n{l}.pt') for l in LENS): continue
    a = torch.load(f); b = torch.load(g)
    d = (a - b).abs().flatten(1).amax(-1) / a.abs().flatten(1).amax(-1).clamp_min(1e-30)
    out.append(dict(file=os.path.basename(f), max_rel_head=float(d.max()), mean_rel_head=float(d.mean()), heads_bit_equal=int((d == 0).sum()), heads=d.numel()))
    print(json.dumps(out[-1]))
json.dump(out, open(f'/SSD/actquant_rloop/E-0160/results/cmpdump_{OUTN}.json', 'w'), indent=1)
