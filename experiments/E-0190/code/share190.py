"""share190.py: of the items exact answers right and arm X answers wrong, how many are X at the cap? Post hoc, read-only, pu_* files. host CPU"""
import json, os
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop'; R=B+'/E-0190/results'
def L(f): return {u['idx']:(float(u['value'])>0,bool(u['hit_cap'])) for u in map(json.loads,open(f))}
import glob
for t in ('math','zebra'):
    ee=L(f'{B}/E-0187/results/pu_EE_{t}.jsonl')
    for f in sorted(glob.glob(f'{R}/s*/pu_*_{t}.jsonl')):
        x=L(f); I=[i for i in ee if i in x]
        if len(I)<80: continue
        lost=[i for i in I if ee[i][0] and not x[i][0]]; w=[i for i in I if not x[i][0]]; fin=[i for i in I if not x[i][1]]
        print(t,os.path.relpath(f,R),'n',len(I),'acc %.1f'%(100*sum(x[i][0] for i in I)/len(I)),'wrong',len(w),'of which cap',sum(x[i][1] for i in w),'| lost vs exact',len(lost),'cap',sum(x[i][1] for i in lost),'| acc|finished %.1f'%(100*sum(x[i][0] for i in fin)/max(1,len(fin))))
    w=[i for i in ee if not ee[i][0]]; print(t,'EXACT wrong',len(w),'cap',sum(ee[i][1] for i in w))
