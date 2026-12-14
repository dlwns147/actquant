"""E-0125 p1: first n traces of the E-0118 p6 A0 teacher + traces (flat layout in trace order, so a prefix slice is exact).  python slice125.py <teacher.pt> <traces.json> <n> <out_teacher.pt> <out_traces.json>"""
import json, sys, torch
t = torch.load(sys.argv[1], map_location='cpu', weights_only=False); tr = json.load(open(sys.argv[2])); n = int(sys.argv[3])
L = t['lens'][:n]; N = t['base'][n]; assert sum(L) == N and t['ids'][:n] == [x['id'] for x in tr[:n]]
o = dict(ids=t['ids'][:n], lens=L, base=t['base'][:n + 1], N=N, info=dict(t['info'], sliced_from=sys.argv[1], n=n), top_ids=t['top_ids'][:N].clone(), top_lp=t['top_lp'][:N].clone(), tok_lp=t['tok_lp'][:N].clone())
torch.save(o, sys.argv[4]); json.dump(tr[:n], open(sys.argv[5], 'w')); print('sliced', n, 'traces', N, 'positions')
