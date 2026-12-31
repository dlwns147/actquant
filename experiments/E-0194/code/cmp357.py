"""cmp357.py A B: every field of the output rows of two specs but rid and times, row by row"""
import json,sys
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/'
a,b=([json.loads(l) for l in open(P+f'q179{x}.jsonl')] for x in sys.argv[1:3]);k=lambda r:r['group'] if 'group' in r else r['rid'][:7]
a,b=({k(r):r for r in x} for x in (a,b));assert a.keys()==b.keys() and a
bad=0
for g in a:
    d=[q for q in a[g] if a[g][q]!=b[g].get(q)];i=[q for q in a[g] if 'ids' in q or 'tok' in q];print(g,'differ in',d,'| token fields',i,[len(a[g][q]) for q in i if hasattr(a[g][q],'__len__')]);bad+=any(q in i for q in d)
print('cmp357 same tokens' if not bad else 'cmp357 DIFFERENT')
