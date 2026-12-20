"""E-0180 comparability: per item, are the generated token sequences (gen_ids) of two raw row files identical?  usage: tokcmp180.py A.jsonl[,A2] B.jsonl[,B2] (restricts to common ids)"""
import json, sys
L = lambda fs: {json.loads(l)['id']: json.loads(l) for f in fs.split(',') for l in open(f) if l.strip()}
a, b = L(sys.argv[1]), L(sys.argv[2]); ids = sorted(set(a) & set(b)); same = sum(a[i]['gen_ids'] == b[i]['gen_ids'] for i in ids)
pre = []
for i in ids:
    x, y = a[i]['gen_ids'], b[i]['gen_ids']; n = 0
    while n < min(len(x), len(y)) and x[n] == y[n]: n += 1
    pre.append(n)
import statistics
print(f'common {len(ids)}  identical gen_ids {same}  first-divergence token median {statistics.median(pre) if pre else None}  min {min(pre) if pre else None}')
