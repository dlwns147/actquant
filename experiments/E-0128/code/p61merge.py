"""E-0128 p61: merge the 4 per-batch teacher dumps (stride 1, 32 windows each) into p61/teacher_D<D>.pt (128 windows, id order wt2|0..127). usage: python p61merge.py <D>"""
import sys, torch
D = int(sys.argv[1]); parts = [torch.load(f'p61/teacher_D{D}_b{h}.pt', weights_only=False) for h in range(4)]
rows = {}
for P in parts:
    for k, i in enumerate(P['ids']): rows[i] = (P['top_ids'][P['base'][k]:P['base'][k + 1]], P['top_lp'][P['base'][k]:P['base'][k + 1]])
ids = [f'wt2|{k}' for k in range(128)]; assert set(ids) == set(rows), len(rows); base = [0]
for i in ids: assert len(rows[i][0]) == D, (i, len(rows[i][0])); base.append(base[-1] + D)
torch.save(dict(ids=ids, base=base, top_ids=torch.cat([rows[i][0] for i in ids]), top_lp=torch.cat([rows[i][1] for i in ids]), K=parts[0]['K'], src=parts[0]['src'], note=f'p61 merged stride-1 A0 teacher D={D}'), f'p61/teacher_D{D}.pt')
print('merged', D, len(ids))
