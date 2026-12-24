"""score63.py ARM OTHER...: step 63. An arm of score29.py / score35.py (end rule: _e35 files replace) against other arms, 634 items, paired by item, per task: right / cut / finished wrong; bootstrap 10,000"""
import json,os,sys,numpy as np
A=sys.argv[1];O=sys.argv[2:];B='/SSD/actquant_rloop';od=f'{B}/E-0194/b/results';J=lambda f:map(json.loads,open(f))
def get(a):
    d={'RSR':f'{B}/E-0190/results/s2'}.get(a,od);U={}
    for s in('','_e35'):
        for t in('math','zebra'):
            f=f'{od if s else d}/pu_{a}_{t}{s}.jsonl'
            if a in('SW','S2','S2H','S3') and s: continue
            if os.path.exists(f): U.update({u['id']:(100.*(u['value']>0),100.*bool(u['hit_cap']),100.*(u['value']<=0 and not u['hit_cap']),t) for u in J(f)})
    return U
V={a:get(a) for a in(A,*O,'RSR','RSR2','HC','HC2')};rg=np.random.default_rng(0);assert all(len(v)==634 for v in V.values()),{a:len(v) for a,v in V.items()}
for nm,c in(('all 634',lambda k:1),('math',lambda k:V[A][k][3]=='math'),('zebra',lambda k:V[A][k][3]=='zebra')):
    K=[k for k in sorted(V[A]) if c(k)];M={a:np.array([V[a][k][:3] for k in K]) for a in V};M['HX two seeds']=(M['RSR']+M['RSR2'])/2;M['HC two seeds']=(M['HC']+M['HC2'])/2;j=rg.integers(0,len(K),(10000,len(K)));print('##',nm,len(K))
    for a in(A,*O,'HX two seeds','HC two seeds'): print('   %-12s right %.1f cut %.1f finished wrong %.1f'%(a,*M[a].mean(0)))
    for b in(*O,'HX two seeds','HC two seeds'):
        d=M[A]-M[b];print('   ',A,'-',b,'right %+.1f [%.1f, %.1f]'%(d[:,0].mean(),*np.percentile(d[j,0].mean(1),(2.5,97.5))),'cut %+.1f [%.1f, %.1f]'%(d[:,1].mean(),*np.percentile(d[j,1].mean(1),(2.5,97.5))))
