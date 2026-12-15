"""E-0126 p10 oracle compare of two kvt126 'eng' outputs: per item, the first step where gen / top-32 values differ (None = equal over the common length).
usage: lscmp.py a.pt b.pt [label]"""
import sys, json, torch
a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2]); r = {}
for k in a['sig']:
    x, y = a['sig'][k], b['sig'][k]; n = min(len(x['gen']), len(y['gen']))
    eq = [(x['gen'][i] == y['gen'][i]) and bool(torch.equal(x['tv'][i], y['tv'][i])) and bool(torch.equal(x['ti'][i], y['ti'][i])) for i in range(n)]
    r[k] = dict(n=n, first_diff=(eq.index(False) if False in eq else None), n_len=(len(x['gen']), len(y['gen'])))
print(json.dumps(dict(label=(sys.argv[3] if len(sys.argv) > 3 else ''), a=sys.argv[1], b=sys.argv[2], all_equal=all(v['first_diff'] is None for v in r.values()), items=r)))
