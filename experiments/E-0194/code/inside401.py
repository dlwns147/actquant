"""inside401.py (host; p196; post hoc for the 4K cell, promised beside in mk401.py and left out of read401.py): main cells of step 401 split at each fixed arm's own length limit: a text of the method counts only if it ended within the tokens the arm's memory holds for that prompt (walk of the arm's own table, verify179.py). Items resampled, 98.75 %; also texts both ended"""
import json,numpy as np,verify179 as V
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';R=lambda c,a:json.load(open(B+f'E-0194/b/results/side_q179{c}50{a}.json'))['rows'];g=np.random.default_rng(0);pool={}
for c,n in(('u','8K'),('r','4K')):
    for a in('O4','O5','O6','O8'):
        f='Oc' if (c,a)==('u','O5') else a;P=R(c,f)
        L={}
        for i,x in P.items():
            if x['full']: L.setdefault(x['p'],set()).add(x['n'])
        assert all(len(v)==1 for v in L.values()),'two limits for one prompt length';L={p:min(v) for p,v in L.items()};ps=np.array(sorted(L));full=np.array([L[p] for p in ps]);lm=lambda p:L[p] if p in L else float(full[np.abs(ps-p).argmin()])
        mi=sum(x['p'] not in L for x in P.values());J=sorted({i[:-2] for i in P});O=[R(c,o) for o in(('Og','Ov') if c=='u' else ('Og',))]
        sd=lambda w,fn:np.array([np.mean([fn(X[j+'#'+k],P[j+'#'+k]) for X in w for k in '12']) for j in J])*100
        ins=lambda x,y:x['right']*(x['n']<=lm(y['p']))-y['right'];al=sd(O,lambda x,y:x['right']-y['right']);d=sd(O,ins);e=sd(O,lambda x,y:x['stopped']*(x['n']<=lm(y['p']))-y['stopped']*1.)
        b=[(x['right'],y['right']) for X in O for i in P for x,y in((X[i],P[i]),) if x['stopped'] and y['stopped']];I=g.integers(len(J),size=(20000,len(J)));t=lambda v:'%+.2f [%.2f, %.2f]'%(v.mean(),*np.percentile(v[I].mean(1),(.625,99.375)))
        k=[i for i,j in enumerate(J) if P[j+'#1']['task']=='math'];z=[i for i in range(len(J)) if i not in k];pool.setdefault(a,[]).append(d);print(n,'Og -',a,'all',t(al),'| inside its limit',t(d),'(maths %+.1f, puzzles %+.1f)'%(d[k].mean(),d[z].mean()),'ended inside %+.2f'%e.mean(),'| both ended',len(b),'right %.1f / %.1f'%tuple(100*np.mean(b,0)),'| limit',int(np.median([lm(x['p']) for x in P.values()])),'rows with a neighbour\'s limit',mi)
for a,(u,r) in pool.items(): h=[(u[g.integers(len(u),size=len(u))].mean()+r[g.integers(len(r),size=len(r))].mean())/2 for _ in range(20000)];print('POOLED inside the limit of',a,'%+.2f [%.2f, %.2f]'%((u.mean()+r.mean())/2,*np.percentile(h,(.625,99.375))))
