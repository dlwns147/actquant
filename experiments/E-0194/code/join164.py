"""join164.py QUEUE0 QUEUE1 OUT (container): two finished queues of the same arm whose parts lie across both (queue of all parts, longest first) -> one spec and one output OUT, which mk162c.py split then cuts into the parts.
Row arrays are put one after the other; constants must be equal; the read sample 'smp' must be empty (its first column is a row number)."""
import json,os,sys
import numpy as np
S,E='/SSD/actquant_rloop/E-0191/specs/','/SSD/actquant_rloop/E-0194/b/'
a,b,o=sys.argv[1:];D=[json.load(open(S+x+'.json')) for x in(a,b)];h=[{k:v for k,v in d.items() if k!='rows'} for d in D];assert h[0]==h[1],'other heads'
assert not os.path.exists(E+o+'.jsonl'),'exists';n=len(D[0]['rows']);m=len(D[1]['rows']);L=[open(E+x+'.jsonl').read().splitlines() for x in(a,b)];assert [len(x) for x in L]==[n,m]
for d,l in zip(D,L): assert [x['rid'] for x in d['rows']]==[json.loads(y)['rid'] for y in l],'order'
for e in('.j107.npz','.s158.npz','.loss.npz','.u164.npz'):
    x,y=[dict(np.load(E+q+'.jsonl'+e)) for q in(a,b)];assert set(x)==set(y);w={}
    for k in x:
        u,v=x[k],y[k]
        if k=='smp': assert len(u)==len(v)==0;w[k]=u
        elif e=='.loss.npz' and k in('want','acc'): w[k]=np.concatenate([u,v],1)
        elif k in('xb','ksha','cvt','bits','units') or u.ndim==0 or len(u)==0: assert np.array_equal(u,v),k;w[k]=u
        else: assert u.shape[0]==n and v.shape[0]==m and u.shape[1:]==v.shape[1:],(k,u.shape,v.shape);w[k]=np.concatenate([u,v])
    np.savez_compressed(E+o+'.jsonl'+e,**w)
json.dump(dict(h[0],rows=D[0]['rows']+D[1]['rows']),open(S+o+'.json','w'));I=[json.load(open(E+q+'.jsonl.info.json')) for q in(a,b)]
json.dump(dict(I[0],rows=n+m,joined=[a,b],gpus=[i['gpu'] for i in I]),open(E+o+'.jsonl.info.json','w'));open(E+o+'.jsonl','w').write('\n'.join(L[0]+L[1])+'\n');print('joined',o,n+m)
