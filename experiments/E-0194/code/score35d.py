"""score35d.py ARM...: step 35 on the development prompts: texts that ended inside the thinking replaced by their continuation (e35f_ARM_cN), then val() of score194.py; arms without such a file are taken as they are; prompt bootstrap, against the first arm"""
import os,sys,glob;AR=sys.argv[1:];os.environ['ARMS']='none'
s=open('/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/score194.py').read();exec(s[:s.index('def one(x)')]);B='/SSD/actquant_rloop/'
def rd(f):
    for l in open(f): i,e=l.index('"st": ['),l.rindex('"stopped"');yield json.loads(l[:i]+l[e:])
M={}
for a in AR:
    C={}
    for f in sorted(glob.glob(B+f'E-0194/b/e35f_{a}_c*.jsonl')): assert os.path.exists(f+'.info.json'),f;C.update({(r['group'],int(r['rid'][-1])):r for r in rd(f)})
    U={};used=0
    for k in(0,1):
        for f in parts(a,k):
            for r in rd(f):
                q=C.get((r['group'],k))
                if q: n=len(r['gen']);assert q['gen'][:n-1]==r['gen'][:-1] and q['gen'][n-1]==248069;used+=1;r=dict(q,meta=r['meta'],group=r['group'])
                U.setdefault(r['group'],{})[k]=val(r)
    assert used==len(C),(a,used,len(C));M[a]=U;print(a,'continued',used)
P=sorted(set.intersection(*[{g for g,u in U.items() if len(u)==2} for U in M.values()]));Z={a:np.array([np.mean([M[a][p][0][:4],M[a][p][1][:4]],0) for p in P]) for a in M};J=np.random.default_rng(0).integers(0,len(P),(4000,len(P)));N=('closed','right','wrong finished','tokens')
for a,m in Z.items():
    d=m-Z[AR[0]];print(a,dict(zip(N,np.nanmean(m,0).round(1).tolist())),'| minus',AR[0],{n:[round(float(v),1) for v in(np.nanmean(d[:,i]),*np.percentile(np.nanmean(d[J][:,:,i],1),[2.5,97.5]))] for i,n in enumerate(N)} if a!=AR[0] else '')
